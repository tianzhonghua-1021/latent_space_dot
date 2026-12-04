"""Does a train-only residual latent direction improve an intact legacy model?"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json
import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
import benchmark as b
from audits import old_modules, dump
from data import load,neighborhood
SEEDS=[40,42,123,2025,2026]
WEIGHTS=[0.25,0.5,1.0]
def axes(X,w,names):
    out={k:X[k] for k in ['fine','rdkit','polymer','chain']}
    for j,k in enumerate(['1120','1740','3200']):
        width=[80,60,200][j];lo=int(k)
        out['band_'+k]=X['full'][:,(w>=lo)&(w<=lo+width)]
    f=np.array(names['fine'])
    out['fine_OH_area_height']=X['fine'][:,np.isin(f,['3100-3600 Area','3100-3600 Height'])]
    c=np.array(names['chain'])
    indices=np.array(['contact_fraction' in v for v in c])
    out['chain_contacts']=X['chain'][:,indices]
    return out
def kfit(a,f,c,h,X,y,w,t,v):
    ks,*_=h.build(a,f,c,{'FTIR':X['full'],'Chain':X['chain']},w,t,v)
    pred,train,df,op=h.fit(ks['Model A'],y[t],h.MODELS['Model A'][1])
    return pred,ks['Model A']
def unit(x):
    z=np.linalg.norm(x);return x/z if z>1e-12 else np.zeros_like(x)
def candidate_paths(X,Y,y,g,w,t,v,mods,seed):
    a,f,c,h=mods
    base,(K,Q)=kfit(*mods,X,y,w,t,v)
    p=np.zeros(len(t))
    for i,j in b.split(g[t],3,seed):
        p[j],_=kfit(*mods,X,y,w,t[i],t[j])
    r=y[t]-p
    scale=max(np.trace(K)/len(K),1e-7)
    eta=scale*.20
    ops=solve(K+eta*np.eye(len(K)), np.eye(len(K)),assume_a='pos')
    pred={}; dirs={}
    for key,A in Y.items():
        T,V,ii=b.transform(A,t,v,mincov=.5)
        # Median-scale squared norm floors and z caps are train fitted (benchmark.transform).
        if not T.shape[1]:
            pred[key]=np.zeros((len(v),len(WEIGHTS)));dirs[key]=np.zeros(A.shape[1]);continue
        Z=ops@T
        Rt=T-K@Z;Rv=V-Q@Z
        # Predict cross-fitted baseline residuals using one supervised direction.
        P=Rt@Rt.T; shrink=max(np.trace(P)/len(P)*.25,1e-7)
        beta=Rt.T@solve(P+shrink*np.eye(len(P)),r,assume_a='pos')
        pred[key]=((Rv@beta)[:,None])*np.array(WEIGHTS)[None,:]
        coeff=np.zeros(A.shape[1]);coeff[ii]=unit(beta)
        dirs[key]=coeff
        # Target-blind PC1 on the same conditional features, fit scalar to residual.
        u=np.linalg.svd(Rt,full_matrices=False)[2][0]
        s=Rt@u; pc=(s@r)/max(s@s+shrink,1e-7)
        pred[key+'_PC1_control']=(pc*(Rv@u)[:,None])*np.array(WEIGHTS)[None,:]
    return base,pred,dirs
def run(X,Y,y,g,w,mods):
    P={}; meta={}; cos={}
    for seed in SEEDS:
        rec=[]; cur={'locked_legacy_A':np.zeros(len(y)),'inner_selected':np.zeros(len(y))}; direction=[]
        for f,(t,v) in enumerate(b.split(g,5,seed)):
            choices={}
            for i,j in b.split(g[t],3,seed+1009*(f+1)):
                base,p,_=candidate_paths(X,Y,y,g,w,t[i],t[j],mods,seed+f)
                for key,z in p.items():
                    if key not in choices:choices[key]=np.zeros((len(t),len(WEIGHTS)))
                    choices[key][j]=np.square(base[:,None]+z-y[t[j],None])
            bp,p,dirs=candidate_paths(X,Y,y,g,w,t,v,mods,seed+f); direction.append(dirs)
            pos={k:int(np.argmin(z.mean(0))) for k,z in choices.items()}
            for key,i in pos.items():
                cur.setdefault(key,np.zeros(len(y)))[v]=bp+p[key][:,i]
            k=min(Y,key=lambda m:choices[m][:,pos[m]].mean())
            cur['inner_selected'][v]=cur[k][v]
            cur['locked_legacy_A'][v]=bp;rec.append({'selected':k,'scale':WEIGHTS[pos[k]],'test_n':len(v)})
        P[seed]=cur;meta[seed]=rec
        cos[seed]={k:np.median([a[k]@b0[k] for i,a in enumerate(direction) for b0 in direction[:i]]) for k in Y}
    return P,meta,cos
def pair(Y,y,g,modal):
    keys=list(next(iter(Y.values())));D=np.array([[np.square(h[k]-y) for k in keys] for h in Y.values()])
    p=1-D.mean(2)/np.var(y); m=p.mean(0); rng=np.random.default_rng(159)
    groups=[np.flatnonzero(g==u) for u in np.unique(g)]
    cohort=groups
    B=np.empty((4000,len(keys)))
    for t in range(len(B)):
        j=np.concatenate([cohort[i] for i in rng.integers(len(groups),size=len(groups))])
        B[t]=(D[:,0,j].mean()-D[:,:,j].mean((0,2)))/max(y[j].var(),1e-12)
    d=m-m[0]; ii=[keys.index(k) for k in modal]
    z=np.quantile(np.max(d[ii]-B[:,ii],axis=1),.90)
    return {k:{'R2_mean':m[i],'seed_R2':p[:,i], 'delta_R2':d[i],
               'CI90_delta':np.quantile(B[:,i],[.05,.95]),
               'simultaneous_lower_90':d[i]-z if i in ii else None}
            for i,k in enumerate(keys)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('round2'))
    a=p.parse_args();a.out.mkdir(exist_ok=True)
    X,y,g,ids,w,names,_=load(a.source);m=old_modules(a.source);Y=axes(X,w,names);cg,_=neighborhood(g)
    out={'scope':'Adaptive round-2 follow-up on same cohort. Model A comparator uses intact FTIR+Chain without refitting selected parameters.',
         'axes':list(Y),'methods':'Cross-fit Model A training residuals, residualize modal covariates via intact FTIR+Chain kernel, train one Ridge direction, tune shrinkage in separate grouped inner validation. Compare equally nested residual PC1 and full baseline. Simultaneous bounds are conditional on held-out predictions.',
         'axis_cosine_scale':'Signed cosine on fold-standardized axes; cohorts do not align physical units, do not infer identical native directions.'}
    with threadpool_limits(1):
        for key,grouping in [('canonical',g),('chemical',cg)]:
            preds,sel,st=run(X,Y,y,grouping,w,m)
            out[key]={'metrics':pair(preds,y,grouping,list(Y)),'selection':sel,'axis_cosines':st}
            print(key,[(k,round(v['R2_mean'],4),round(v['delta_R2'],4)) for k,v in out[key]['metrics'].items() if 'control' not in k],flush=True)
    dump(a.out/'residual_axes_results.json',out)
if __name__=='__main__':main()
