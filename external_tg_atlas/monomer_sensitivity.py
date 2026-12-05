"""Monomer-SMILES sensitivity, never used as polymer chain or pooled with the primary Atlas inputs."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from threadpoolctl import threadpool_limits
from prepare_features import HERE, readmod, load_json, digest, CK_SHA, dump
from spectral_baseline import SEEDS, ridge, group_boot

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for z in ('bath-package','stage1','checkpoint'):p.add_argument('--'+z,type=Path,required=True)
    p.add_argument('--features',type=Path,default=HERE/'.local')
    p.add_argument('--out',type=Path,default=HERE/'results'/'monomer_sensitivity.json')
    a=p.parse_args()
    if digest(a.checkpoint)!=CK_SHA:raise ValueError('wrong pretrained checkpoint')
    sys.path.insert(0,str(a.bath_package.resolve()/'_atlas_core'))
    import benchmark as b
    z=np.load(a.features/'features.npz',allow_pickle=False)
    df=pd.read_csv(a.features/'cohort.csv',keep_default_na=False)
    assert np.array_equal(z['ids'],df.polymer_id)
    info=load_json(HERE/'monomer_proxies.json')
    aux=load_json(HERE/'structure_overrides.json')
    for k,v in aux.items():info[k]=dict(smiles=v['monomer_smiles'],source=v['evidence'])
    stage=readmod(a.stage1,'stage1_ms')
    index=[]
    # Include both freshly verified repeats and a smaller, explicitly documented monomer-only extension.
    for pos,row in df.iterrows():
        if not(row.strict and row.public_spectrum and row.full_points>400 and row.fine_features>=30):continue
        if row.exact_struct_encoded or row.polymer_id in info:index.append(pos)
    ix=np.array(index);ids=z['ids'][ix];y=z['y_K'][ix];g=z['study'][ix]
    R=z['rdkit'][ix].copy();P=z['polymer'][ix].copy()
    rt=np.isfinite(P).all(1)
    memb=[];flat=[]
    for j,k in enumerate(ids):
        if rt[j]:continue
        val=info[k]['smiles']
        for s in val:
            m=Chem.MolFromSmiles(s)
            if m is None or min(a.GetAtomicNum() for a in m.GetAtoms())==0:raise ValueError(s)
            flat.append(Chem.MolToSmiles(m));memb.append(j)
    J=np.arange(1,len(flat)+1)
    M=pd.DataFrame(dict(Item=J,Polymer=['monomer']*len(J),SMILES=flat))
    stage_rd,_=stage._rdkit_helpers().chem_features(stage._raw_helpers(),M,J.astype(str),True)
    T=np.column_stack(list(stage_rd.values()))
    torch.set_num_threads(1)
    Z,enc=stage._encoder_helpers().tensor_embeddings(HERE,M,a.checkpoint,'cpu',64,'indexed')
    assert np.isfinite(Z).all()
    enc.pop('checkpoint_path',None)
    for j in sorted(set(memb)):
        R[j]=T[np.array(memb)==j].mean(0);P[j]=Z[np.array(memb)==j].mean(0)
    X={'full':z['full_common'][ix],'fine':z['fine'][ix],'rdkit':R,'polymer':P}
    def pred(t,v):
        kernel={k:b.kernel(*b.transform(A,t,v,mincov=.55 if k=='fine' else .75)[:2],'linear') for k,A in X.items()}
        out={}
        for n,parts in {'FTIR':('full',),'FTIR+Fine':('full','fine'),'structure_proxy':('rdkit','polymer'),'FTIR+Fine+structure_proxy':tuple(X)}.items():
            K,Q=[np.mean([kernel[k][i] for k in parts],axis=0) for i in (0,1)]
            out[n]=ridge(K,Q,y[t])
        return out
    PP={}
    with threadpool_limits(1):
        for seed in SEEDS:
            data={'train_mean':np.full(len(y),np.nan)}
            for j,(t,v) in enumerate(b.split(g,5,seed)):
                losses={}
                for l,h in b.split(g[t],3,seed+37*j+1009):
                    for k,z in pred(t[l],t[h]).items():
                        losses[k]=losses.get(k,0)+np.square(z-y[t[h]]).sum(1)
                for k,z in pred(t,v).items():
                    data.setdefault(k,np.full(len(y),np.nan))[v]=z[np.argmin(losses[k])]
                data['train_mean'][v]=y[t].mean()
            assert all(np.isfinite(x).all() for x in data.values())
            for k,x in data.items():PP.setdefault(k,[]).append(x)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    dump(a.out,dict(n=len(ids),n_studies=len(set(g)),repeat_unit_rows=int(rt.sum()),named_monomer_proxy_rows=int((~rt).sum()),
        materials=[dict(key=k,representation='exact_repeat' if rt[i] else 'simple_mean_of_monomers') for i,k in enumerate(ids)],
        encoder_audit=enc,metrics=group_boot(y,{k:np.stack(v) for k,v in PP.items()},g),
        caution='Only sensitivity. Equal monomer means do not encode measured composition, reaction, branches or topology. No Chain included. Grouped by source; all comparisons on same rows.'))
if __name__=='__main__':main()
