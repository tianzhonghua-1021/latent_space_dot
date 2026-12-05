"""Rebuild external DSC Tg features with the original Bath feature operators."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, multiprocessing, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

HERE=Path(__file__).resolve().parent
CK_SHA='ef43577f2c26c47ea7a795319696b402e3430ff882a65c5fd3415f316e4b3b05'
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readmod(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def load_json(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def molecule(s):
    m=Chem.MolFromSmiles(s)
    if m is None or len(Chem.GetMolFrags(m))!=1 or any(a.GetFormalCharge() for a in m.GetAtoms()):
        raise ValueError(f'Not an unambiguous neutral single chain fragment: {s}')
    ends=[a for a in m.GetAtoms() if not a.GetAtomicNum()]
    if len(ends)!=2 or any(a.GetDegree()!=1 for a in ends):
        raise ValueError(f'Expected two one-bond attachment sites: {s}')
    return m
def init_chain(stage):
    global _m,_helpers
    _m=readmod(stage,'stage1_original')
    _helpers=(_m._chain_generation_helpers(),_m._chain_geometry_helpers(),_m._chain_topology_helpers(),_m._chain_recovery_helpers())
def one_chain(task):
    from types import SimpleNamespace
    uid,s=task
    a=SimpleNamespace(seed=40,threads=1,n_conformers=10,max_iters=2000,embed_attempts=100,embed_timeout=20,max_atoms=600,retry_rounds=2,coord_step=.01)
    g,t,info=_m.fresh_chain(a,HERE,np.array([uid]),[s],_helpers)
    return uid,np.r_[g[0],t[0]],info
def arrays(args):
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    bath_grid=np.asarray(load_json(args.bath_reference)['FTIR_grid_cm1'],float)
    assert bath_grid.shape==(714,) and np.all(np.diff(bath_grid)>0)
    ext=args.catalog.resolve()
    sys.path.insert(0,str(ext))
    catalog=readmod(ext/'build_dataset.py','ext_catalog_snapshot')
    fine=readmod(ext/'fine_ftir.py','ext_fine_operator')
    stage=readmod(args.stage1,'stage1_original')
    if digest(args.checkpoint)!=CK_SHA:raise ValueError('Checkpoint must match the one used by Bath Stage 1a')
    cohorts=pd.read_csv(ext/'data/tg_structure_cohort.csv',keep_default_na=False).set_index('polymer_id')
    mat=pd.read_csv(ext/'data/materials.csv',keep_default_na=False).set_index('polymer_id')
    approved=load_json(HERE/'structure_overrides.json')
    seen=set(); items=[]; XY=[]; frows=[]
    for study,url,paper,method in catalog.C:
        q=ext/'sources'/study
        for r in load_json(q/'records.json'):
            uid=study+':'+r['key']
            if uid not in cohorts.index or not cohorts.loc[uid,'tg_dsc_K']:continue
            if uid in seen:raise ValueError(uid)
            seen.add(uid); c=cohorts.loc[uid]
            o=approved.get(uid,{})
            raw_smiles=str(c.repeat_psmiles) or o.get('repeat_psmiles','')
            try: smi=Chem.MolToSmiles(molecule(raw_smiles)) if raw_smiles else ''
            except ValueError as error: raise ValueError(f'{uid}: {error}') from error
            strict=bool(smi or c['identity_tier']!='not_resolved' and str(c['named_polymeric_precursor_only']).lower()!='true')
            allow_public=not r.get('local_derivatives_only')
            w=None; intensity=None
            if allow_public:
                native,unit=catalog.spectrum(q/r['file'],r)
                w=native[:,0]
                intensity=native[:,1].astype(float)
                if r.get('ftir_format')=='zip_fraction_t_raw':
                    with np.errstate(divide='ignore',invalid='ignore'): intensity=np.where(intensity>0,-np.log10(intensity),np.nan)
                f=np.array([fine.extract(w,intensity,lo,hi,'endpoint')[0]
                            if np.all(np.isfinite(intensity[(w>=lo)&(w<=hi)]))
                            else np.full(len(fine.FEATURES),np.nan) for lo,hi in fine.BANDS])
                f=f[:,[fine.FEATURES.index(v) for v in fine.FULL]].ravel()
            else:
                unit='not redistributed';f=np.full(90,np.nan)
            XY.append((w,intensity));frows.append(f)
            items.append(dict(polymer_id=uid,study=study,name=c['name'],tg_K=float(c.tg_dsc_K),strict=strict,
                repeat_psmiles=smi,original_repeat_psmiles=raw_smiles,source_unit=unit,public_spectrum=allow_public,
                architecture=o.get('architecture','linear_two_ended' if smi else 'no_verified_unique_repeat_unit'),
                monomer_names=c.monomer_or_precursor_names,identity_evidence=o.get('evidence',c.identity_source),
                monomer_smiles=';'.join(o.get('monomer_smiles',[])),spectrum_archive=c.spectrum_archive,
                spectrum_locator=c.spectrum_locator,dsc_locator=c.dsc_locator,condition_evidence=mat.loc[uid,'pairing']))
    df=pd.DataFrame(items)
    assert len(df)==len(set(df.polymer_id)) and len(df)>0 and df.tg_K.between(80,800).all()
    # Primary: exact historical wavenumber coordinates. Alternative: all 714 positions in
    # 650–3850 cm-1, specified before looking at Tg scores. Never extrapolate measured spectra.
    middle=np.linspace(650,3850,714)
    project=lambda g:np.stack([np.interp(g,w,v,left=np.nan,right=np.nan) if w is not None else np.full(714,np.nan) for w,v in XY])
    full,common,fineA=project(bath_grid),project(middle),np.stack(frows)
    n=len(df); R=np.full((n,10),np.nan);P=np.full((n,128),np.nan);C=np.full((n,291),np.nan)
    J=np.flatnonzero((df.repeat_psmiles!='')&df.public_spectrum)
    M=pd.DataFrame({'Item':J+1,'Polymer':df.name.iloc[J].to_numpy(),'SMILES':df.repeat_psmiles.iloc[J].to_numpy()})
    rd,rdlog=stage._rdkit_helpers().chem_features(stage._raw_helpers(),M,np.asarray(J+1,str),True)
    R[J]=np.column_stack(list(rd.values()))
    import torch
    torch.set_num_threads(1)
    P[J],enc=stage._encoder_helpers().tensor_embeddings(HERE,M,args.checkpoint,'cpu',64,'indexed')
    enc.pop('checkpoint_path',None)
    # OOV is recorded rather than changing the pretrained vocabulary.
    from types import SimpleNamespace
    init_chain(args.stage1)
    _,geom,top,_=_helpers
    names=[f'N{n}_{v}' for n in (1,3,5) for v in geom.NAMES]+[f'N{n}_{v}' for n in (1,3,5) for v in top.NAMES]
    tasks=list(zip(df.polymer_id.iloc[J],df.repeat_psmiles.iloc[J]))
    cached=out/'chain_chunks';cached.mkdir(exist_ok=True)
    cache_fingerprint=digest(args.stage1)[:14]+'_'+rdBase.rdkitVersion+'_'+str(args.jobs!=0)
    pick=lambda uid,s:cached/(hashlib.sha256((cache_fingerprint+'|'+uid+'|'+s).encode()).hexdigest()+'.npz')
    position={v:i for i,v in enumerate(df.polymer_id)}
    chain_audit={}
    def collect(uid,x,result):
        C[position[uid]]=x
        chain_audit[uid]=result
    missing=[]
    for uid,s in tasks:
        f=pick(uid,s)
        if f.is_file():
            z=np.load(f,allow_pickle=False);collect(uid,z['features'],json.loads(str(z['audit'].item())))
        else: missing.append((uid,s))
    d=dict(tasks)
    if args.jobs and missing:
        with ProcessPoolExecutor(max_workers=args.jobs,initializer=init_chain,initargs=(args.stage1,),
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            for uid,x,r in pool.map(one_chain,missing):
                np.savez_compressed(pick(uid,d[uid]),features=x,audit=json.dumps(r,allow_nan=False))
                collect(uid,x,r)
    # Monomer-only objects remain explicitly out of exact five-view analyses.
    df['exact_struct_encoded']=np.isfinite(P).all(1)
    df['chain_rows']=np.sum(np.isfinite(C),axis=1)
    df['full_points']=np.sum(np.isfinite(full),axis=1)
    df['fine_features']=np.sum(np.isfinite(fineA),axis=1)
    df['full_common_points']=np.sum(np.isfinite(common),axis=1)
    df.to_csv(out/'cohort.csv',index=False)
    np.savez_compressed(out/'features.npz',ids=df.polymer_id.to_numpy(dtype='U'),y_K=df.tg_K.to_numpy(float),
        groups=df.repeat_psmiles.to_numpy(dtype='U'),study=df.study.to_numpy(dtype='U'),grid=bath_grid,grid_common=middle,
        full=full,full_common=common,fine=fineA,rdkit=R,polymer=P,chain=C,
        rdkit_names=np.array(list(rd)),chain_names=np.array(names),fine_names=np.array([f'{lo}-{hi} {v}' for lo,hi in fine.BANDS for v in fine.FULL]))
    dump(out/'feature_audit.json',dict(dsc=int(len(df)),strict=int(df.strict.sum()),public=int(df.public_spectrum.sum()),
        exact_public=int(len(J)),complete_chain=int(np.isfinite(C).all(1).sum()),chain_attempted=len(chain_audit),
        grid_native=[float(bath_grid[0]),float(bath_grid[-1]),714],grid_sensitivity=[650,3850,714],
        stages=dict(stage1_sha256=digest(args.stage1),bath_reference_sha256=digest(args.bath_reference),
        catalog_cohort_sha256=digest(ext/'data/tg_structure_cohort.csv'),checkpoint_sha256=CK_SHA,rdkit=rdBase.rdkitVersion),
        RDKit=rdlog,encoder=enc,chain=chain_audit))
def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for z in ('catalog','bath-reference','stage1','checkpoint'):p.add_argument('--'+z,type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'.local')
    p.add_argument('--jobs',type=int,default=4,help='Conformer worker processes; 0 for chemistry/spectral dry run only')
    return p.parse_args()
if __name__=='__main__':arrays(cli())
