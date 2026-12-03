"""Sensitivity above the prespecified 90% threshold for the fixed external axis."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import numpy as np
from threadpoolctl import threadpool_limits
from data import load,neighborhood
from audits import old_modules,dump
import transfer_prior as tp
import confirm_transfer as cf
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--external',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('round2'));a=p.parse_args()
    X,y,g,_,w,_,_=load(a.source);cg,_=neighborhood(g);m=old_modules(a.source)
    names=('canonical','chemical_blocks')
    with threadpool_limits(1):
        q,_=tp.train_prior(cf.get_ext(a.external),g)
        P={n:cf.run(X,y,h,w,m,q)[1] for n,h in zip(names,[g,cg])}
    E=np.array([np.mean([np.square(z['legacy_A']-y)-np.square(z['select_prior']-y) for z in P[n].values()],axis=0) for n in names])
    d=E.mean(1)/y.var();groups=[np.flatnonzero(cg==k) for k in np.unique(cg)]
    rng=np.random.default_rng(233001);B=np.empty((6000,2))
    for t in range(len(B)):
        ix=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]); B[t]=E[:,ix].mean(1)/max(y[ix].var(),1e-12)
    D=np.max(d-B,axis=1)
    data={'level_sensitivity':{l:dict(zip(names,d-np.quantile(D,l))) for l in [.90,.925,.95,.975]},
          'interpretation':'One-sided simultaneous group-bootstrap lower bounds for two designs on the same fixed set of predictions. Above-90 levels are diagnostic sensitivity, not a new primary threshold or independent confirmation.'}
    print(data,flush=True);dump(a.out/'confidence_sensitivity_results.json',data)
if __name__=='__main__':main()
