"""Run the original Bath Atlas analysis functions on an external measured DSC Tg cohort."""
from __future__ import annotations
import argparse, importlib.util, inspect, json, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
VIEWS=('full','fine','rdkit','polymer','chain')
STAGES={1:'01_joint_vs_separate',2:'02_component_recovery',3:'03_feature_backmapping',
        4:'04_bottleneck_diagnosis',8:'08_joint_direction_audit',9:'09_r11_whole_path'}
PRIMARY=(1,2,3,4,8,9)
def module(path,tag):
    s=importlib.util.spec_from_file_location(tag,path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def support_unequal_spectral_ranges(fixed):
    # The Bath inputs had no unobserved FTIR columns. Its legacy amide-II
    # control forgot to apply the feature-selection mask to the physical axis.
    # Apply that one indexing change in memory; never impute unmeasured edges.
    raw=inspect.getsource(fixed.restore)
    old="T,V,_=d.b.transform(X['full'],t,v)\n        A,L=d.b.kernel(T,V,'linear')"
    assert raw.count(old)==1
    corrected=raw.replace(old,"T,V,keep=d.b.transform(X['full'],t,v)\n        w=w[keep]\n        A,L=d.b.kernel(T,V,'linear')")
    ns=dict(fixed.__dict__)
    exec(compile(corrected,'<Bath fixed_directions.restore with wavenumber mask>','exec'),ns)
    fixed.restore=ns['restore']

def adapt_atlas01(m):
    # Different training coverage thresholds were identical on complete Bath
    # spectra but differ here. Match each representation to its own kernel.
    raw=inspect.getsource(m.paired_spectrum)
    a="spec,L,r=b.transform(X['full'],t,v);w0=w[r]"
    b="u,j=d.fit_held_training_groups(*b.kernel(spec,L,'linear'),(y-prior)[t],.50,g[t])"
    assert raw.count(a)==raw.count(b)==1
    raw=raw.replace(a,"spec,L,r=b.transform(X['full'],t,v,mincov=.75);w0=w[r]")
    raw=raw.replace(b,"sup,sv,_=b.transform(X['full'],t,v);u,j=d.fit_held_training_groups(*b.kernel(sup,sv,'linear'),(y-prior)[t],.50,g[t])")
    # Predefine a budget supported by the smallest nested training folds.
    old=m.BUDGETS;m.BUDGETS=(1,3,5)
    remove={f'{p}{n}' for p in ('joint','separate','pca','jointR','separateR') for n in old if n not in m.BUDGETS}
    m.METHODS=tuple(k for k in m.METHODS if k not in remove)
    exec(compile(raw,'<Atlas01 equal kernel transformations>','exec'),m.__dict__)

def adapt_atlas04(m):
    # The external file is polymer-deduplicated. Unlike Bath, there may be
    # no repeat-identity groups; mark the duplicate-label oracle unavailable.
    raw=inspect.getsource(m.aggregate)
    start=raw.index('    rr=np.concatenate(repeated)')
    end=raw.index('    gap=np.sum',start)
    block=raw[start:end]
    fresh="    if not repeated:\n        contradiction={'repeat_groups':0,'items_in_repeat_groups':0,'available':False,'reason':'No repeated canonical structures in this deduplicated cohort'}\n    else:\n"+''.join('    '+line for line in block.splitlines(keepends=True))
    exec(compile(raw[:start]+fresh+raw[end:],'<Atlas04 no duplicate oracles on unique dataset>','exec'),m.__dict__)

def data(p,grid):
    df=pd.read_csv(p/'cohort.csv',keep_default_na=False)
    z=np.load(p/'features.npz',allow_pickle=False)
    assert np.array_equal(z['ids'],df['polymer_id'].astype(str))
    XX={v:z[v] for v in VIEWS}
    if grid=='common714':XX['full']=z['full_common']
    assert set(XX)==set(VIEWS) and [XX[k].shape[1] for k in VIEWS]==[714,90,10,128,291]
    eligible=df.strict & df.public_spectrum & (df.full_points>400) & (df.fine_features>=30)
    enough_chain=df.chain_rows>0
    exact=eligible & df.exact_struct_encoded & enough_chain & np.isfinite(XX['rdkit']).all(1)
    if sum(exact)<15:raise RuntimeError(f'Only {sum(exact)} five-view rows. Need at least 15 before attempting the original nested group CV.')
    N={k:z[k+'_names'].tolist() for k in ('fine','chain','rdkit')}
    g=z['groups'][exact]
    assert all(g)
    return {k:v[exact] for k,v in XX.items()},z['y_K'][exact],g,z['ids'][exact],z['study'][exact],z['grid_common' if grid=='common714' else 'grid'],N,df

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bath-package',type=Path,required=True)
    p.add_argument('--features',type=Path,default=HERE/'.local')
    p.add_argument('--out',type=Path,default=HERE/'results')
    p.add_argument('--stage',nargs='+',type=int,choices=PRIMARY,default=PRIMARY)
    p.add_argument('--split',choices=['chemistry','source','chemistry_alt'],default='chemistry')
    p.add_argument('--grid',choices=['bath714','common714'],default='bath714')
    p.add_argument('--smoke',action='store_true',help='Only first seed, not a substantive result.')
    a=p.parse_args()
    bath=a.bath_package.resolve();core=bath/'_atlas_core';sys.path.insert(0,str(bath))
    root=core/'polymer_direction_atlas'
    m1=module(root/STAGES[1]/'experiment.py','atlas_external_01')
    d,b=m1.d,m1.b
    support_unequal_spectral_ranges(m1.f)
    adapt_atlas01(m1)
    RDLogger.DisableLog('rdApp.*')
    XX,y,g,ids,studies,w,names,df=data(a.features,a.grid)
    chemical,unknown=d.neighborhood(g)
    if unknown:raise RuntimeError('Unparsed molecular group')
    G=studies if a.split=='source' else chemical
    if len(set(G))<6:raise RuntimeError(f'Only {len(set(G))} groups; five-fold nested analysis is not interpretable.')
    F=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp=[F.GetFingerprint(Chem.MolFromSmiles(s)) for s in g]
    D=1-np.array([DataStructs.BulkTanimotoSimilarity(f,fp) for f in fp])
    np.fill_diagonal(D,0.)
    r='alternate.json' if a.split=='chemistry_alt' else 'fixed_final.json'
    seeds=json.loads((core/'round11_latent_directions'/r).read_text())['seed_order']
    if a.smoke:seeds=seeds[:1]
    a.out.mkdir(exist_ok=True,parents=True)
    P=np.zeros(len(y))
    mods=d.old_modules(bath/'Bath')
    for n in a.stage:
        path=a.out/f'atlas{n:02d}_{a.split}_{a.grid}.json'
        report=dict(stage=n,split=a.split,grid=a.grid,target='measured DSC Tg (K; MAE in K)',
                    n=len(y),chemical_groups=len(set(chemical)),study_count=len(set(studies)),groups=len(set(G)),
                    item_ids=ids.tolist(),seed_order=seeds,smoke=a.smoke,
                    no_bath_data_in_fit=True,no_bath_target_prior=True,
                    external_grid_compatibility='Apply training-selected column mask to wavenumber vector in legacy amide-II control, before spectral weights. This is identity on Bath complete spectra.',
                    methodology='Original Bath Atlas core functions. Fixed reference R11 configuration kept as an anchor; all directions, cutoffs, scalings and coefficients are refit on Tg training folds.',
                    fold_groups={str(s):[dict(train=ids[t].tolist(),test=ids[v].tolist()) for t,v in b.split(G,5,s)] for s in seeds})
        try:
            m=m1 if n==1 else module(root/STAGES[n]/'experiment.py',f'atlas_external_{n}')
            with threadpool_limits(1):
                if n==1:
                    report['axis_budgets']=list(m.BUDGETS)
                    probe=m.probe_inputs(XX,w,names,g)
                    Z,M,W,A=m.experiment(XX,y,G,w,names,mods,P,seeds,probe,D)
                    S,C,E=m.summarize(Z,y,G)
                    result=dict(metrics=S,contrasts=C,decomposition=m.diag_result(M,W,probe),AD=m.ad_rows(Z,y,G,A,E))
                elif n==2:
                    probe=m.a.probe_inputs(XX,w,names,g)
                    Z,M,A=m.run(XX,y,G,w,names,g,mods,P,seeds,probe,D)
                    result=m.summary(Z,y,G,M,A)
                elif n==3:
                    z,ad,ct,diag,gaps=m.run(XX,y,g,w,names,G,P,{'seeds':seeds},D)
                    result=m.aggregate(z,y,G,ad,ct,diag,gaps)
                elif n==4:
                    adapt_atlas04(m)
                    result=m.aggregate(m.run(XX,y,G,w,names,P,mods,{'seeds':seeds},D),y,G,g)
                elif n==8:
                    result=m.summary(*m.run(XX,y,G,w,names,P,seeds,D),y,G)
                else:
                    Z=m.replay(XX,y,G,w,names,mods,P,seeds,m.make_views(XX,names))
                    result=m.summarize(Z,y,G)
                    if 1 in a.stage and path.with_name(f'atlas01_{a.split}_{a.grid}.json').exists():
                        A=json.loads(path.with_name(f'atlas01_{a.split}_{a.grid}.json').read_text())
                        if 'metrics' in A and A['smoke']==a.smoke:
                            np.testing.assert_allclose(result['metrics']['R11']['r2_seed'],A['metrics']['r11']['seed_R2'],atol=1e-6,rtol=0)
                report |= result
        except Exception as e:
            report |= dict(status='not_run_to_completion',cause=f'{type(e).__name__}: {e}')
            traceback.print_exc()
        else:report['status']='complete'
        path.write_text(json.dumps(m1.plain(report),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
        assert path.stat().st_size<=10_000_000
        print(path,report['status'],flush=True)
if __name__=='__main__':main()
