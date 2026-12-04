"""Nested grouped kernel benchmark. Run only on the frozen source revision."""
import argparse,json,time
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from data import load,neighborhood
KEYS=['full','fine','rdkit','polymer','chain']
SEEDS=[40,42,123,2025,2026]
ALPHA=np.array([.002,.008,.025,.08,.25,.8,2.5])
def split(g,k,seed):
    u,inv,c=np.unique(g,return_inverse=True,return_counts=True)
    if len(u)<k: raise ValueError('too few groups')
    rng=np.random.default_rng(seed); order=rng.permutation(len(u));order=order[np.argsort(-c[order],kind='stable')]
    dest=np.empty(len(u),int); n=np.zeros(k,int)
    for i in order:
        candidates=np.flatnonzero(n==n.min()); q=rng.choice(candidates); dest[i]=q;n[q]+=c[i]
    f=dest[inv]
    out=[(np.flatnonzero(f!=i),np.flatnonzero(f==i)) for i in range(k)]
    assert all(set(g[t]).isdisjoint(g[v]) for t,v in out)
    return out
def transform(A,t,v, mode='z', mincov=.6):
    keep=np.isfinite(A[t]).mean(0)>=mincov
    T=A[t][:,keep]; V=A[v][:,keep]
    if not T.shape[1]: return T,V,keep
    med=np.nanmedian(T,axis=0);T=np.where(np.isfinite(T),T,med);V=np.where(np.isfinite(V),V,med)
    mu=T.mean(0)
    if mode=='z':
        floor=np.maximum(.001*np.max(np.abs(T),axis=0),1e-8)
        sc=np.maximum(T.std(0),floor)
        T=np.clip((T-mu)/sc,-6,6);V=np.clip((V-mu)/sc,-6,6)
        mu=T.mean(0)
    elif mode=='row':
        T=T-T.mean(1,keepdims=True);V=V-V.mean(1,keepdims=True)
        T/=np.maximum(np.linalg.norm(T,axis=1,keepdims=True),1e-10)
        V/=np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-10)
        mu=T.mean(0)
    return T-mu,V-mu,keep
def kernel(T,V,kind):
    if not T.shape[1]: return np.zeros((len(T),len(T))),np.zeros((len(V),len(T)))
    if kind=='linear':
        K=T@T.T;Q=V@T.T
    else:
        D=cdist(T,T,'sqeuclidean');d=D[np.triu_indices(len(T),1)]; good=d[d>1e-10]
        if not len(good): return np.zeros_like(D),np.zeros((len(V),len(T)))
        scale=np.median(good)/float(kind)
        K=np.exp(-D/scale);Q=np.exp(-cdist(V,T,'sqeuclidean')/scale)
    m=K.mean(0);z=m.mean()
    K=K-K.mean(1)[:,None]-m[None,:]+z
    Q=Q-Q.mean(1)[:,None]-m[None,:]+z
    norm=max(np.trace(K)/len(K),1e-10)
    return K/norm,Q/norm
def batch(X,y,t,v,w,names):
    B={}
    gs={}
    for key in KEYS:
        T,V,j=transform(X[key],t,v,mincov=.5 if key=='fine' else .75)
        B[key+'L']=kernel(T,V,'linear')
        B[key+'R']=kernel(T,V,1)
        B[key+'S']=kernel(T,V,.3)
        if T.shape[1]:
            z=np.linalg.solve(T@T.T+np.eye(len(T))*(.25*np.square(T).sum()/len(T)+1e-6),y[t]-y[t].mean())
            direction=T.T@z
            B[key+'axis']=kernel(T@direction[:,None],V@direction[:,None],'linear')
        else: B[key+'axis']=B[key+'L']
        if key=='full':
            g=w[j]
            # Historical spectral boosts are for 1120-1200 and 3200-3400, not the carbonyl region.
            wt=np.ones(len(g))
            wt[(g>=1120)&(g<=1200)]=np.sqrt(8);wt[(g>=3200)&(g<=3400)]=2
            B['fullW']=kernel(T*wt,V*wt,'linear')
            for band,lo,hi in [('1120',1120,1200),('1740',1740,1800),('3200',3200,3400)]:
                q=(g>=lo)&(g<=hi)
                B['band'+band]=kernel(T[:,q],V[:,q],'linear')
                B['omit'+band]=kernel((T*wt)[:,~q],(V*wt)[:,~q],'linear')
                M=T[:,q]; N=V[:,q]
                if M.shape[1]:
                    z=np.linalg.solve(M@M.T+np.eye(len(T))*(.25*np.square(M).sum()/len(T)+1e-6),y[t]-y[t].mean())
                    qdir=M.T@z
                    B['axis'+band]=kernel(M@qdir[:,None],N@qdir[:,None],'linear')
                else: B['axis'+band]=kernel(M,N,'linear')
            for mode,label in [('center','fullC'),('row','fullN')]:
                Tg,Vg,_=transform(X[key],t,v,mode)
                B[label]=kernel(Tg,Vg,'linear')
            if len(w)>2:
                D=np.gradient(X[key],w,axis=1)
                Tg,Vg,_=transform(D,t,v)
                B['fullD']=kernel(Tg,Vg,'linear')
        if key=='chain':
            sel=np.array([k.startswith(('N3_','N5_')) for k in names['chain']])[j]
            B['chain35']=kernel(T[:,sel],V[:,sel],1)
            ni=np.array(names['chain'])[j]
            for label,low,high in [('chainG',0,81),('chainT',81,291)]:
                p=j.nonzero()[0];sel=(p>=low)&(p<high)
                B[label]=kernel(T[:,sel],V[:,sel],1)
    return B
def presets(keys):
    models={}
    def add(name,parts):models[name]=parts
    for k in KEYS:
        for end in ['L','R','S']:
            add('single_'+k+end,[(k+end,1)])
    for k in ['fullW','fullC','fullN','fullD']:
        add('single_'+k,[(k,1)])
    add('anchor',[('fullW',1),('chain35',.1)])
    for f in ['fullW','fullC','fullN','fullD','fullR']:
        for c in ['chainR','chain35','chainG','chainT']:
            for wt in [.1,.35,1]:
                add(f'{f}_{c}_{wt}',[(f,1),(c,wt)])
    for f in ['fullW','fullC']:
        for k in ['fine','rdkit','polymer']:
            for typ in ['L','R','axis']:
                add(f'{f}_{k}{typ}',[(f,1),('chain35',.2),(k+typ,.25)])
        add(f'{f}_all',[(f,1),('chain35',.2),('fineR',.15),('rdkitR',.15),('polymerR',.15)])
    add('equal_all',[(k+'R',1) for k in KEYS])
    add('spectral_plus_structure',[('fullW',1),('fullD',.3),('fineR',.2),('chain35',.3),('rdkitR',.2),('polymerR',.2)])
    for b in ['1120','1740','3200']:
        add('omit_'+b,[('omit'+b,1),('chain35',.1)])
        add('restore_'+b,[('omit'+b,1),('chain35',.1),('axis'+b,.2)])
    for k in ['fine','rdkit','polymer','chain']:
        add('axis_'+k,[('fullW',1),('chain35',.1),(k+'axis',.2)])
    return models
MODELS=presets(KEYS)
LABELS=list(MODELS)
SINGLE=np.array([n.startswith('single_') for n in LABELS])
MULTI=np.array([not n.startswith(('single_','omit_','restore_','axis_')) for n in LABELS])
def paths(B,y):
    P=np.empty((len(LABELS),len(ALPHA),len(next(iter(B.values()))[1])))
    mean=y.mean();cy=y-mean
    for i,key in enumerate(LABELS):
        parts=MODELS[key]; total=sum(w for _,w in parts)
        K=sum(B[k][0]*w for k,w in parts)/total;J=sum(B[k][1]*w for k,w in parts)/total
        values,U=eigh(K,check_finite=False)
        P[i]=(((J@U)*((U.T@cy)[None,:])) @ (1/(np.maximum(values,0)[:,None]+ALPHA[None,:]))).T+mean
    return P
def run(X,y,g,w,names,seeds=SEEDS,k=5, inner=3, save_audit=False):
    curves={};records={}; designs={}; audits={}
    for seed in seeds:
        outer=split(g,k,seed); designs[seed]=outer
        preds={s:np.full(len(y),np.nan) for s in ['null','single','anchor','fusion','axis_fine','axis_rdkit','axis_polymer','axis_chain']+[f'{x}_{b}' for x in ('omit','restore') for b in ('1120','1740','3200')]}
        rows=[]; calib=[]
        for fi,(tr,te) in enumerate(outer):
            inner_paths=np.empty((len(LABELS),len(ALPHA),len(tr)))
            for a,b in split(g[tr],inner,seed+1009*(fi+1)):
                t,v=tr[a],tr[b]
                inner_paths[:,:,b]=paths(batch(X,y,t,v,w,names),y[t])
            losses=np.square(inner_paths-y[tr]).mean(2)
            P=paths(batch(X,y,tr,te,w,names),y[tr])
            picks={}
            for label,mask in [('single',SINGLE),('fusion',MULTI)]+[(z,np.array([z==n for n in LABELS])) for z in preds if z not in ('null','single','fusion')]:
                i,j=np.unravel_index(np.argmin(np.where(mask[:,None],losses,np.inf)),losses.shape)
                preds[label][te]=P[i,j];picks[label]={'model':LABELS[i],'alpha':float(ALPHA[j]),'inner_rmse':float(np.sqrt(losses[i,j]))}
                if label=='fusion':calib.append(inner_paths[i,j].copy())
            preds['null'][te]=y[tr].mean()
            rows.append({'fold':fi,'test':te.tolist(),'selected':picks})
        assert all(np.isfinite(v).all() for v in preds.values())
        curves[seed]=preds; records[seed]=rows;audits[seed]=calib
        print('seed',seed,'scores', {k:round(r2(y,preds[k]),4) for k in ('single','anchor','fusion')},flush=True)
    return curves,records,designs,audits
def r2(y,p):
    q=np.square(y-y.mean()).sum()
    return float(1-np.square(y-p).sum()/q) if q>1e-12 else float('nan')
def scores(curves,y,g,B=5000):
    keys=list(next(iter(curves.values())))
    ar=np.array([[m[k] for k in keys] for m in curves.values()]);se=np.square(ar-y)
    bs=1-se.mean(2)/np.var(y); mu=bs.mean(0)
    pairs={'fusion_minus_anchor':('fusion','anchor'),'fusion_minus_single':('fusion','single')}
    pairs.update({k+'_minus_anchor':(k,'anchor') for k in keys if k.startswith('axis_')})
    pairs.update({f'axis_restore_{b}':('restore_'+b,'omit_'+b) for b in ['1120','1740','3200']})
    ii=np.array([(keys.index(a),keys.index(b)) for a,b in pairs.values()])
    u=np.unique(g); ids=[np.flatnonzero(g==a) for a in u]; rng=np.random.default_rng(688)
    boots=np.empty((B,len(keys)))
    for t in range(B):
        s=np.concatenate([ids[i] for i in rng.integers(len(u),size=len(u))])
        boots[t]=1-se[:,:,s].mean((0,2))/max(np.var(y[s]),1e-12)
    D=boots[:,ii[:,0]]-boots[:,ii[:,1]];point=mu[ii[:,0]]-mu[ii[:,1]]
    # Simultaneous centered lower bound over the seven direction candidates.
    offset=max(0,np.quantile(np.max(point[2:]-D[:,2:],axis=1),.90))
    return {'metrics':{k:{'mean_R2':float(mu[i]),'R2_by_seed':bs[:,i].tolist(),'R2_conditional_CI90':np.quantile(boots[:,i],[.05,.95]).tolist(),
                  'MAE':float(np.abs(ar[:,i]-y).mean()),'mean_Spearman':float(np.mean([spearmanr(y,p).statistic for p in ar[:,i]]))}
               for i,k in enumerate(keys)},
            'contrasts':{k:{'delta_R2':float(point[i]),'CI90':np.quantile(D[:,i],[.05,.95]).tolist(),
              'one_sided_90_lower':float(np.quantile(D[:,i],.10)),
              'simultaneous_90_lower_directions':float(point[i]-offset) if i>=2 else None} for i,k in enumerate(pairs)}}
def plain(o):
    if isinstance(o,dict): return {str(k):plain(v) for k,v in o.items()}
    if isinstance(o,(tuple,list,np.ndarray)):return [plain(v) for v in o]
    if isinstance(o,np.generic):return plain(o.item())
    if isinstance(o,float) and not np.isfinite(o):return None
    return o
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--skip-chem',action='store_true');ap.add_argument('--quick',action='store_true')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    X,y,g,ids,w,names,audit=load(a.source)
    def save(n,d): (a.out/n).write_text(json.dumps(plain(d),indent=1,allow_nan=False)+'\n')
    save('data_audit.json',audit)
    with threadpool_limits(1):
        curves,record,designs,inner=run(X,y,g,w,names,[42] if a.quick else SEEDS)
        res=scores(curves,y,g,500 if a.quick else 5000)
        save('primary.json',{'mode':'quick' if a.quick else 'primary','summary':res,'fold_counts':{s:[len(t) for _,t in d] for s,d in designs.items()},
                             'selection':{str(s):[{k:v for k,v in f.items() if k!='test'} for f in folds] for s,folds in record.items()}})
        save('reproduction_oof.json',{'cohort_order':'Rows are in source Stage 3a Item order',
             'seed_fold_ids':{s:[next(j for j,(_,t) in enumerate(d) if i in t) for i in range(len(y))] for s,d in designs.items()},
             'prediction_log10_barrer':curves})
        if not a.skip_chem:
            cg,n_missing=neighborhood(g); print('chemical clusters',len(set(cg)),flush=True)
            c,_r,_d,_i=run(X,y,cg,w,names,[42] if a.quick else SEEDS)
            save('chemical_blocking.json',{'cluster_threshold_Morgan2_Tanimoto':.7,'n_clusters':len(set(cg)),
                                          'n_missing_molecular_graphs':n_missing,'largest_cluster':int(np.bincount(cg).max()),'summary':scores(c,y,cg,1000)})
        seed=42
        for stage in ('latent_analysis','reliability'):
            try:
                mod=__import__(stage)
            except ImportError as e:
                if e.name!=stage: raise
                continue
            val=mod.run(X,y,g,designs[seed],seed=seed,wavenumbers=w,feature_names=names) if stage=='latent_analysis' else mod.run(X,y,g,designs[seed],curves[seed]['fusion'],inner[seed],seed=seed)
            save(stage+'.json',val)
if __name__=='__main__':main()
