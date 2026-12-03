"""Non-kernel readout and robust loss checks, keeping inputs and group folds matched."""
from collections import Counter,defaultdict
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from experiment import HERE,a,b,q,d,geometry,kernels,predict,WS

REPS=('axes5','axes40','full')
METHODS=('linear','ExtraTrees','HistGB','Huber')
S=[.0,.75,1.]

def robust(T,V,y,alpha,cut=.75):
    # Huber IRLS, weighted dual eigen solve; intercept unpenalized.
    n=len(y); w=np.ones(n);pred=np.full(n,y.mean())
    for j in range(35):
        s=w/w.sum();mu=s@T;me=s@y
        A=(T-mu)*np.sqrt(w[:,None])
        dual=solve(A@A.T+alpha*np.eye(n),np.sqrt(w)*(y-me),assume_a='pos',check_finite=False)
        coef=A.T@dual
        yp=me+(T-mu)@coef
        w=np.minimum(1.,cut/np.maximum(abs(y-yp),1e-12))
        if np.max(abs(yp-pred))<1e-7:break
        pred=yp
    return me+(V-mu)@coef

def paths(X,y,G,w,names,t,v,p,seed):
    Z=geometry(X,y,G,w,names,t,v,p,desc=False)
    R={}
    for k in REPS:
        T,V=a.join(Z[k]);T/=np.sqrt(WS);V/=np.sqrt(WS)
        K,J=next(kernels(Z[k],('linear',)))[1]
        R[k+'|linear']=predict(K,J,y[t],p[t],p[v])
        for cls,hypers,opt in ([] if k=='full' else [
          (ExtraTreesRegressor, [{'min_samples_leaf':2},{'min_samples_leaf':5}],dict(n_estimators=48,max_features=.8,n_jobs=1,random_state=seed % (2**32))),
          (HistGradientBoostingRegressor,[{'max_leaf_nodes':7,'min_samples_leaf':8},{'max_leaf_nodes':15,'min_samples_leaf':5}],
            dict(max_iter=44,max_bins=16,l2_regularization=.2,learning_rate=.06,early_stopping=False,random_state=seed % (2**32)))]):
            name='ExtraTrees' if cls is ExtraTreesRegressor else 'HistGB';out=[]
            # fixed fold's prior and grouped inner tuning like the kernel comparators
            for hp in hypers:
                for s in S:
                    m=cls(**hp,**opt).fit(T,y[t]-s*p[t])
                    out.append(m.predict(V)+s*p[v])
            R[k+'|'+name]=np.array(out)
        R[k+'|Huber']=np.array([robust(T,V,y[t]-s*p[t],al)+s*p[v] for al in (.012,.12,.4) for s in S])
    return R

def run(X,y,G,w,names,p,ref):
    P=defaultdict(list);count=Counter()
    for si,seed in enumerate(ref['seeds']):
        H=defaultdict(lambda:np.full(len(y),np.nan))
        for j,(t,v) in enumerate(b.split(G,5,seed)):
            I={};s=seed+37*(j+1)
            for i,k in b.split(G[t],3,s+1009):
                J=paths(X,y,G,w,names,t[i],t[k],p,s)
                for nm,M in J.items():I.setdefault(nm,np.empty((len(M),len(t))))[:,k]=M
            loss={k:np.mean(np.square(v-y[t]),1) for k,v in I.items()}
            J=paths(X,y,G,w,names,t,v,p,s)
            for k,M in J.items():H[k][v]=M[np.argmin(loss[k])]
            k=min(loss,key=lambda k:loss[k].min());count[k]+=1
            H['selected'][v]=H[k][v]
        for key,z in H.items():
            assert np.isfinite(z).all(),key
            P[key].append(z)
        print(seed,{n:round(b.r2(y,H[n]),4) for n in ['axes40|linear','axes40|ExtraTrees','axes40|HistGB','full|Huber']},flush=True)
    return P,count

def aggregate(P,decisions,y,G):
    _,ix=np.unique(G,return_inverse=True);ng=len(set(ix))
    W=np.random.default_rng(351316).multinomial(ng,np.full(ng,1/ng),size=2000)
    c=lambda x:np.bincount(ix,weights=x,minlength=ng)
    den=np.maximum(W@c(y*y)-(W@c(y))**2/np.maximum(1,W@c(np.ones(len(y)))),1e-12)
    E={k:np.square(np.array(v)-y).mean(0) for k,v in P.items()}
    R={k:1-e.mean()/y.var() for k,e in E.items()}
    B={k:1-W@c(e)/den for k,e in E.items()}
    comp={};all_dev=[]
    for k in R:
        if k=='selected' or k.endswith('|linear'):continue
        a=k.split('|')[0]+'|linear';z=R[k]-R[a];v=B[k]-B[a];all_dev.append(v-z)
        comp[k]={'delta':z,'CI95':np.quantile(v,[.025,.975]),'reference':a}
    q=np.quantile(np.max(np.abs(all_dev),axis=0),.95)
    for r in comp.values():r['sim95']=[r['delta']-q,r['delta']+q]
    return dict(metrics={k:{'R2':R[k],'CI95':np.quantile(B[k],[.025,.975]),
                            'MAE':np.mean(abs(np.array(p)-y)),'seed_R2':[b.r2(y,x) for x in p]}
                         for k,p in P.items()},matched_contrasts=comp,inner_choices=dict(decisions))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','external','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--mode',choices=['strict','strict_alt'])
    arg=p.parse_args()
    X,y,g,_,w,names,_=d.load(arg.source);G,_=d.neighborhood(g)
    d.RDLogger.DisableLog('rdApp.*')
    assert len(y)==124 and len(set(G))==88 and d.pe.sha(Path(arg.external))==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    ref=json.loads((HERE.parent/'02_component_recovery'/'panel_data.json').read_text())['tests']
    out={}
    with d.threadpool_limits(1):
        prior,_=d.tp.train_prior(d.ct.get_ext(Path(arg.external)),g)
        for mode in ('strict','strict_alt'):
            if arg.mode and mode!=arg.mode:continue
            P,C=run(X,y,G,w,names,prior,ref[mode])
            out[mode]=aggregate(P,C,y,G)
            d.dump(Path(arg.out),out)
if __name__=='__main__':main()
