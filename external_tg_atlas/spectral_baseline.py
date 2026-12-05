"""Check whether measured FTIR transfers across studies without selecting linear-chain polymers."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
SEEDS=(40,42,123,2025,2026)
AL=np.logspace(-3,2,13)

def ridge(K,J,y):
    e,U=np.linalg.eigh((K+K.T)/2)
    return ((J@U)@((U.T@(y-y.mean()))[:,None]/(np.maximum(e,0)[:,None]+AL[None,:]))).T+y.mean()

def group_boot(y,pp,g,n=2000):
    _,i=np.unique(g,return_inverse=True)
    k=i.max()+1; W=np.random.default_rng(45364).multinomial(k,np.full(k,1/k),n)
    c=lambda x:np.bincount(i,weights=x,minlength=k)
    den=W@c(y*y)-(W@c(y))**2/(W@c(np.ones(len(y))))
    err={key:np.square(z-y).mean(0) for key,z in pp.items()}
    valid=den>1e-6
    B={key:1-(W@c(e))[valid]/den[valid] for key,e in err.items()}
    ci=lambda x:np.quantile(x,[.025,.975]).tolist()
    return {key:dict(R2=float(1-e.mean()/y.var()),MAE_K=float(np.abs(pp[key]-y).mean()),
        CI95_R2=ci(B[key]),seed_R2=(1-np.square(pp[key]-y).mean(1)/y.var()).tolist(),
        delta_R2_vs_fold_mean=float((err['train_mean']-e).mean()/y.var()),
        CI95_delta_R2_vs_fold_mean=ci(B[key]-B['train_mean'])) for key,e in err.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',type=Path,default=HERE/'.local')
    p.add_argument('--bath-package',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'results'/'spectral_baseline.json')
    a=p.parse_args()
    sys.path.insert(0,str(a.bath_package.resolve()/'_atlas_core'))
    import benchmark as b
    df=pd.read_csv(a.features/'cohort.csv')
    z=np.load(a.features/'features.npz',allow_pickle=False)
    assert np.array_equal(z['ids'],df.polymer_id.to_numpy())
    select=(df.strict & df.public_spectrum & (df.full_points>400) & (df.fine_features>=30)).to_numpy()
    ids=z['ids'][select]; g=z['study'][select]; y=z['y_K'][select]
    arrays={key:z[key][select] for key in ('full','full_common','fine')}
    for key in ['full','full_common']:
        A=arrays[key]
        mu=np.nanmean(A,axis=1,keepdims=True);sc=np.nanstd(A,axis=1,keepdims=True)
        arrays[key+'_shape']=(A-mu)/np.maximum(sc,1e-8)
    def fit(t,v):
        def pair(k):
            return b.transform(arrays[k],t,v,mincov=.55 if k=='fine' else .75)[:2]
        K={}; names=list(arrays)
        for key in names:
            T,V=pair(key)
            for kind,label in [('linear','linear'),(1,'rbf')]:
                K[key+'|'+label]=b.kernel(T,V,kind)
        for base in ('full','full_common','full_shape','full_common_shape'):
            for kind in ('linear','rbf'):
                x, u=K[base+'|'+kind],K['fine|'+kind]
                K[base+'+fine|'+kind]=tuple((q+r)*.5 for q,r in zip(x,u))
        return {k:ridge(U,V,y[t]) for k,(U,V) in K.items()},pair('full_shape')
    data={}; distances=[]; folds=[]
    with threadpool_limits(1):
        for seed in SEEDS:
            P={'train_mean':np.full(len(y),np.nan)};ad=np.full(len(y),np.nan)
            for j,(t,v) in enumerate(b.split(g,5,seed)):
                I={}
                for l,h in b.split(g[t],3,seed+1009+37*j):
                    ev,_=fit(t[l],t[h])
                    for k,Q in ev.items(): I.setdefault(k,np.empty((len(AL),len(t))))[:,h]=Q
                pred,(T,V)=fit(t,v)
                P['train_mean'][v]=y[t].mean()
                ad[v]=cdist(V,T).min(1)/np.sqrt(T.shape[1])
                folds.append(dict(seed=seed,fold=j,train=ids[t].tolist(),test=ids[v].tolist(),training_studies=sorted(set(g[t])),test_studies=sorted(set(g[v]))))
                for k in pred:
                    pick=np.argmin(np.square(I[k]-y[t]).mean(1));P.setdefault(k,np.full(len(y),np.nan))[v]=pred[k][pick]
            assert all(np.isfinite(P[k]).all() for k in P)
            for k,v in P.items(): data.setdefault(k,[]).append(v)
            distances.append(ad)
    preds={k:np.stack(v) for k,v in data.items()}
    D=np.stack(distances);use='full_shape+fine|linear'
    E=preds[use]-y
    ad=[]
    for f in [.5,.6,.7,.8,.9,1.]:
        U=np.argsort(D,axis=1)[:,:int(np.ceil(f*len(y)))]
        ey=np.take_along_axis(np.tile(y,(len(D),1)),U,axis=1)
        err=np.take_along_axis(E,U,axis=1)
        ad.append(dict(coverage=f,n=U.shape[1],MAE_K=float(np.abs(err).mean()),
            R2=float(1-np.square(err).mean()/(np.var(ey,axis=1).mean()))))
    report=dict(target='measured DSC Tg, K',n=len(ids),n_studies=len(set(g)),
                subset='strict chemical identity including named exact molecular feeds; reusable spectra only',
                split='five-fold groups by study, five seeds; inner three-fold grouped tuning',
                seeds=list(SEEDS),schedules=folds,metrics=group_boot(y,preds,g),AD_model=use,AD=ad,
                material=[dict(id=i,study=k,Tg_K=float(t),dist=float(D[:,j].mean()),prediction_K=float(preds[use][:,j].mean()),
                               mean_abs_error_K=float(abs(E[:,j]).mean()),mean_sq_error_K2=float(np.square(E[:,j]).mean()))
                          for j,(i,k,t) in enumerate(zip(ids,g,y))])
    a.out.parent.mkdir(exist_ok=True,parents=True);a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(report['n'],report['n_studies'],report['metrics'])
if __name__=='__main__':main()
