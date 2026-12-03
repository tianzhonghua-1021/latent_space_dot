"""Hold the PCA/Ridge base fixed outside the three windows and ask what restores lost prediction."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from fine_features import data,d,BANDS,FEATURES,FAMILIES,PRIMARY
from cat_case import arrays,blocks
from replicate_kernels import normalized
from scipy.linalg import eigh

LANES=['all','strength','shape','position_width','baseline','only_1120','only_1740','only_3200','mask',
       'shared','private','shared_private','three_interaction','parent']
INDIV=['single_'+k+'|'+j for k in PRIMARY for j in FEATURES]
KEEP=[.02,.07,.25,.8,2.5]; WT=[.12,.40,1.]

def blend(p):
    return np.column_stack(p)

def setup(X,y,G,f,F,w,t,v,buffer):
    M=np.ones(len(w),bool)
    for k in (list(BANDS) if buffer else PRIMARY):
        a,b=BANDS[k]; M&=((w<a-buffer)|(w>b+buffer))
    # Same outside PCA and fixed known-family indicators for each CatBoost arm.
    A,B=arrays(X['full'][:,M],t,v,'PCA')
    labels=np.unique(f[t]);C=(f[t,None]==labels).astype(float);D=(f[v,None]==labels).astype(float)
    cat=(blend([A,C]),blend([B,D]))
    z={}
    raw=blocks(F,'all')
    def std(R):return d.b.transform(R,t,v,mincov=.5)[:2]
    for k in ['all',*FAMILIES]:z[k]=std(blocks(F,k))
    for k in PRIMARY:z['only_'+k]=std(F[k])
    z['mask']=std(np.isfinite(raw).astype(float))
    z['parent']=std(F['parent_CO'])
    z.update({'single_'+k+'|'+j:std(F[k][:,[FEATURES.index(j)]]) for k in PRIMARY for j in FEATURES})
    T,V=std(raw)
    D0=d.cached_views(X,t,v); U,W=D0['structure'];K,J=d.b.kernel(U,W,1)
    H,S=d.fit_held_training_groups(K,J,T,.55,G[t])
    z['shared']=(H,S)
    z['private']=(T-H,V-S)
    z['shared_private']=(blend([H,T-H]),blend([S,V-S]))
    # Lower compute RBF/linear Ridge perturbation, fixed structure prior and
    # train-only normalized kernels for the full individual-feature ranking.
    outs=d.b.transform(X['full'][:,M],t,v)[:2]
    cc=d.b.kernel(*D0['chain'],1)
    f0=d.b.kernel(C,D,'linear')
    wx=d.b.kernel(*outs,'linear')
    base=tuple((a+.15*b+.15*c)/1.3 for a,b,c in zip(wx,cc,f0))
    ex={k:d.b.kernel(*R,'linear') for k,R in z.items()}
    r=[d.b.kernel(*z['only_'+k],1) for k in PRIMARY]
    ex['three_interaction']=normalized(*[np.prod(np.stack([q[i] for q in r]),axis=0) for i in range(2)])
    return cat,z,base,ex

def ridge_paths(K,J,y,t,v,prior):
    E,U=eigh(K,check_finite=False)
    R=1/(np.maximum(E,0)[:,None]+np.array(KEEP))
    H=J@U
    def smooth(x):return ((H*(U.T@(x-x.mean()))[None,:])@R).T+x.mean()
    return smooth((y-prior)[t])+prior[v]

def paths(X,y,G,f,F,w,t,v,buffer,prior):
    _,_,base,extra=setup(X,y,G,f,F,w,t,v,buffer)
    P={'locked_out':ridge_paths(*base,y,t,v,prior)}
    for k,X in extra.items():
        P[k]=np.vstack([ridge_paths(*tuple((a+r*b)/(1+r) for a,b in zip(base,X)),y,t,v,prior) for r in WT])
    return P

def run_ridge(X,y,G,f,F,w,prior,buffer):
    keys=['locked_out',*LANES,*INDIV,'adaptive_single']
    R={k:[] for k in keys}; choice={}
    for seed in d.ct.FRESH:
        P={k:np.full(len(y),np.nan) for k in keys}
        for i,(t,v) in enumerate(d.b.split(G,5,seed)):
            T={}
            for a,b in d.b.split(G[t],3,seed+37*(i+1)+1009):
                Q=paths(X,y,G,f,F,w,t[a],t[b],buffer,prior)
                for k,Y in Q.items():T.setdefault(k,np.zeros((len(Y),len(t))))[:,b]=Y
            Q=paths(X,y,G,f,F,w,t,v,buffer,prior)
            losses={k:np.square(z-y[t]).mean(1) for k,z in T.items()}
            best=min(INDIV,key=lambda k:losses[k].min());choice[best]=choice.get(best,0)+1
            for k in P:
                use=best if k=='adaptive_single' else k
                P[k][v]=Q[use][losses[use].argmin()]
        for k,z in P.items():
            assert np.isfinite(z).all();R[k].append(z)
        print('ridge',buffer,seed,d.b.r2(y,P['all']),flush=True)
    return {k:np.stack(V) for k,V in R.items()},choice

def run_cat(X,y,G,f,F,w,buffer):
    keys=['locked_out']+[k for k in LANES if k!='three_interaction'];pred={k:[] for k in keys}
    for seed in d.ct.FRESH:
        R={k:np.full(len(y),np.nan) for k in keys}
        for t,v in d.b.split(G,5,seed):
            (A,B),C,_,_=setup(X,y,G,f,F,w,t,v,buffer)
            for k in keys:
                U,V=(A,B) if k=='locked_out' else (blend([A,C[k][0]]),blend([B,C[k][1]]))
                c=CatBoostRegressor(iterations=160,depth=4,learning_rate=.055,l2_leaf_reg=5,border_count=32,
                    loss_function='RMSE',random_seed=42,thread_count=1,verbose=False,allow_writing_files=False)
                R[k][v]=c.fit(U,y[t]).predict(V)
        for k,a in R.items():
            assert np.isfinite(a).all();pred[k].append(a)
        print('cat',buffer,seed,d.b.r2(y,R['all']),flush=True)
    return {k:np.stack(V) for k,V in pred.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','external','out']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--method',choices=['CatBoost','Ridge'],required=True)
    a=p.parse_args();d.RDLogger.DisableLog('rdApp.*')
    assert d.pe.sha(a.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    with d.threadpool_limits(1):
        X,y,g,ids,w,names,F,S,_=data(a.source);C,_=d.neighborhood(g)
        path=a.source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv'
        assert d.pe.sha(path)==d.pe.EXPECTED['bath']
        f=pd.read_csv(path,dtype={'Item':str}).set_index('Item',verify_integrity=True).loc[ids,'Chemical Family'].fillna('Unknown').str.strip().to_numpy()
        prior,_=d.tp.train_prior(d.ct.get_ext(a.external),g)
        result={'method':a.method,'seeds':d.ct.FRESH}
        for k,G in [('canonical',g),('chemical',C)]:
            result[k]={}
            for buf in ([0,28] if a.method=='CatBoost' else [28]):
                if a.method=='CatBoost':Q=run_cat(X,y,G,f,F,w,buf);P={}
                else:Q,P=run_ridge(X,y,G,f,F,w,prior,buf)
                result[k][str(buf)]={'anchor':'Only outside spectral points; add fine features with same folds and either fixed CatBoost or nested Ridge parameter grid.',
                                      'vs_outside':d.compare(Q,y,G),'adaptive_choices':P,
                                      'private_vs_shared':d.compare({a:Q[a] for a in ['shared','private','all','shared_private']},y,G)}
                d.dump(a.out,result)
if __name__=='__main__':main()
