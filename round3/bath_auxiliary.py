"""Unmatched same-study CO2 observations as training-only structure priors."""
import argparse,sys,json
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'round2')]
import numpy as np
import pandas as pd
from rdkit import DataStructs,rdBase
from rdkit.Chem import rdFingerprintGenerator
from threadpoolctl import threadpool_limits
from data import load,FILES,neighborhood
from audits import old_modules,dump
from prepare_external import molecule,capped,key,name_aliases
import transfer_prior as tp
import confirm_transfer as ct
def aux(source):
    d=json.loads((source/FILES[0]).read_text(encoding='utf-8-sig'))
    allids=set(map(str,d['cohort']['item_ids']))
    cols=d['source']['chain']['Item_audit']
    f=pd.read_csv(source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv',dtype={'Item':str})
    mf=f[f.Item.isin(allids)]
    exclude_names=set().union(*(name_aliases(x) for x in mf.Polymer))
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);groups=[]
    with rdBase.BlockLogs():
        for v in [*mf.SMILES,*[z['canonical_psmiles'] for z in cols]]:
            m=molecule(v)
            if m is not None:groups.append(m)
    caps=[v for a in groups if (v:=capped(a)) is not None]
    Q=[gen.GetFingerprint(v) for v in groups];C=[gen.GetFingerprint(v) for v in caps]
    j=f[~f.Item.isin(allids)];counts={};hold={}
    for r in j.itertuples(index=False):
        with rdBase.BlockLogs():
            m=molecule(r.SMILES);c=capped(m) if m is not None else None
        why=None
        if m is None or c is None:why='unparseable'
        elif name_aliases(r.Polymer)&exclude_names:why='same_name'
        elif max(max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m),Q)),max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(c),C)))>=.70:why='similarity_or_equal'
        elif not np.isfinite(float(r.CO2)) or float(r.CO2)<=0:why='invalid_label'
        if why:counts[why]=counts.get(why,0)+1;continue
        hold.setdefault(key(m),[]).append(np.log10(float(r.CO2)))
    return (list(hold),np.array([np.median(x) for x in hold.values()])),{'main_original_ftir_cohort_excluded':len(allids),'otherwise_eligible_row_n':len(j),'excluded':counts,'auxiliary_unique_n':len(hold)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--external',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('round3'));a=p.parse_args()
    X,y,g,ids,w,names,_=load(a.source);mods=old_modules(a.source);cg,_=neighborhood(g)
    n,audit=aux(a.source);ext=ct.get_ext(a.external);b0=dict(zip(*ext));n0=dict(zip(*n))
    rows=sorted(set(b0)|set(n0));e=(rows,np.array([np.median([z[k] for z in (b0,n0) if k in z]) for k in rows]))
    out={'audit':audit,'scope':'All 129 full-spectral Bath labels are out of this source, and its labels are never used as held-out targets. Auxiliary same-study records do not establish independent validation.'}
    with threadpool_limits(1):
        pp={}
        for k,s in [('Yang',ext),('Bath_auxiliary_alone',n),('Yang_and_Bath_auxiliary',e)]:
            v,q=tp.train_prior(s,g);out[k]={'prior_audit':q}
            for l,h in [('canonical',g),('chemical',cg)]:
                out[k][l],_=ct.run(X,y,h,w,mods,v,with_fine=True)
            print(k,[(l,round(out[k][l]['metrics']['select_prior_fine']['mean_R2'],5)) for l in ('canonical','chemical')],flush=True)
    dump(a.out/'bath_auxiliary_results.json',out)
if __name__=='__main__':main()
