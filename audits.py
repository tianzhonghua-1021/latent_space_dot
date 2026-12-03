"""Predeclared robustness checks plus post-screen controls, separate from primary."""
from pathlib import Path
import argparse,csv,sys
import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import benchmark as b
from data import load, neighborhood
import json
def dump(path,d):path.write_text(json.dumps(b.plain(d),indent=1,allow_nan=False)+'\n')
def old_modules(p):
    scripts=[next(p.glob('4_latent_'+k+'_*.py')) for k in ('19a','19b','19g','19h')]
    import importlib.util
    modules=[]
    for p0 in scripts:
        s=importlib.util.spec_from_file_location('frozen_'+p0.stem,p0)
        m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);modules.append(m)
    return modules
def legacy(X,y,groups,w,source,seeds=b.SEEDS, return_oof=False):
    a,f,c,h=old_modules(source);X={'FTIR':X['full'],'Chain':X['chain']}
    out={}; cache={}
    for seed in seeds:
        P={str(k):np.zeros(len(y)) for k in h.MODELS};train=[];test=[]
        for t,v in b.split(groups,5,seed):
            ks,*_=h.build(a,f,c,X,w,t,v)
            for k,(_,alpha,_) in h.MODELS.items():
                pred,ptr,df,_=h.fit(ks[k],y[t],alpha);P[k][v]=pred
                if k=='Model B':
                    train.append(float(np.mean((ptr-y[t])**2)**.5));test.append(float(np.mean((pred-y[v])**2)**.5))
        out[seed]={'R2':{k:b.r2(y,v) for k,v in P.items()},'B_train_RMSE':train,'B_test_RMSE':test}
        cache[seed]=P
    return (out,cache) if return_oof else out
def foldfit(X,y,g,t,v,w,names,seed,mask):
    losses=np.empty((len(b.LABELS),len(b.ALPHA),len(t)))
    for ta,va in b.split(g[t],3,seed):
        u,z=t[ta],t[va]
        losses[:,:,va]=np.square(b.paths(b.batch(X,y,u,z,w,names),y[u])-y[z])
    i,j=np.unravel_index(np.argmin(np.where(mask[:,None],losses.mean(2),np.inf)),losses.shape[:2])
    A=b.paths(b.batch(X,y,t,v,w,names),y[t])[i,j]
    return A,b.LABELS[i],float(b.ALPHA[j])
def conformal(X,y,g,w,names):
    import reliability
    parts=b.split(g,5,42);pred=np.full(len(y),np.nan); audit=[]; cals=[]
    for j,(tr,te) in enumerate(parts):
        # Partition at group level, independently of targets. Tune only in proper training.
        proper,cal=b.split(g[tr],4,610+j)[0];ti,ca=tr[proper],tr[cal]
        z,mo,al=foldfit(X,y,g,ti,np.r_[ca,te],w,names,880+j,b.MULTI)
        cals.append((ca,z[:len(ca)]));pred[te]=z[len(ca):]
        audit.append({'train_groups':len(set(g[ti])),'cal_groups':len(set(g[ca])),'model':mo,'alpha':al})
    # Distances here use all outer-train covariates only; conformal residuals use the disjoint calibration labels.
    return {'fold_fit_audit':audit,'score':reliability.run(X,y,g,parts,pred,split_calibration=cals)}
def permute(y,g,rng):
    sets=[np.flatnonzero(g==u) for u in np.unique(g)]
    o=y.copy()
    for n in set(map(len,sets)):
        s=[ix for ix in sets if len(ix)==n]
        for i,j in enumerate(rng.permutation(len(s))):o[s[i]]=y[s[j]]
    return o
def control(X,y,g,ids,w,names):
    Out={}
    # Imputation-mask-only controls retain no numeric chemical or spectral features.
    for k in ('fine','chain'):
        xp={j:np.full_like(v,np.nan) for j,v in X.items()};xp['full']=X['full'];xp[k]=np.isfinite(X[k]).astype(float)
        for seed in b.SEEDS:
            z=np.zeros((2,len(y)))
            for fold,(tr,te) in enumerate(b.split(g,5,seed)):
                L={}
                for key,part,weight in [('full','single_fullW',0),('mask','mask_only',1),('plus','full_with_mask',.25)]:
                    if key=='full':
                        K,J=b.batch(X,y,tr,te,w,names)['fullW']
                    else:
                        t,v,_=b.transform(xp[k],tr,te,'center')
                        K,J=b.kernel(t,v,'linear')
                        if key=='plus':
                            a,c=b.batch(X,y,tr,te,w,names)['fullW']
                            K,J=(a+weight*K)/(1+weight),(c+weight*J)/(1+weight)
                    if key!='full':
                        z[key=='plus' and 1 or 0,te]=y[tr].mean()+J@np.linalg.solve(K+.08*np.eye(len(K)),y[tr]-y[tr].mean())
            Out.setdefault(k,[]).append([b.r2(y,x) for x in z])
    return Out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--permutations',type=int,default=39); a=ap.parse_args();a.out.mkdir(exist_ok=True)
    X,y,g,ids,w,names,da=load(a.source)
    i=int(np.argmin(y));j=g!=g[i]
    with threadpool_limits(1):
        m,old=legacy(X,y,g,w,a.source,return_oof=True)
        output={'legacy_same_cohort':m,'legacy_without_extreme_group':legacy({k:v[j] for k,v in X.items()},y[j],g[j],w,a.source),
          'extreme_group':{'item_id':ids[i],'y_log10_barrer':y[i],'SST_item_share':(y[i]-y.mean())**2/np.square(y-y.mean()).sum()},
          'masks_only_and_full_plus_mask_by_seed':control(X,y,g,ids,w,names)}
        prim=json.loads((a.out/'reproduction_oof.json').read_text())['prediction_log10_barrer']
        from extension import evaluate
        output['paired_comparison_to_legacy_A']=evaluate({s:{'legacyA':o['Model A'],'fusion':prim[str(s)]['fusion']} for s,o in old.items()},y,g)['fusion']
        output['paired_comparison_to_legacy_B']=evaluate({s:{'legacyB':o['Model B'],'fusion':prim[str(s)]['fusion']} for s,o in old.items()},y,g)['fusion']
        dump(a.out/'controls.json',output)
        o,*_=b.run({k:v[j] for k,v in X.items()},y[j],g[j],w,names)
        dump(a.out/'refit_without_extreme_group.json',b.scores(o,y[j],g[j],2000))
        dump(a.out/'calibration.json',conformal(X,y,g,w,names))
        # Null reruns include inner model selection. Preserve group sizes and within-group label vectors.
        rng=np.random.default_rng(41058); target=42
        yt,*_=b.run(X,y,g,w,names,[target]);stat=b.r2(y,yt[target]['fusion']); res=[]
        for _ in range(a.permutations):
            yp=permute(y,g,rng); f,*_=b.run(X,yp,g,w,names,[target]);res.append(b.r2(yp,f[target]['fusion']))
        dump(a.out/'permutation.json',{'seed':target,'null':res,'observed_R2':stat,
            'p_Monte_Carlo':(1+sum(v>=stat for v in res))/(1+len(res)),
            'interpretation':'Selection-aware single partition target permutation; finite Monte Carlo resolution, assumes exchangeability of same-size proxy groups.'})
if __name__=='__main__':main()
