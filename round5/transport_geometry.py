"""Learn a multi-task external transport embedding and test a kernel, not a scalar offset."""
from pathlib import Path
import argparse,json,sys,hashlib
from collections import defaultdict
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/x) for x in ('','round2','round3')]
import numpy as np,pandas as pd
from scipy.linalg import eigh
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from rdkit import rdBase
from prepare_external import Bath,molecule,capped,key
from data import load,neighborhood
from audits import old_modules,dump
import benchmark as b
import transfer_prior as tp
import confirm_transfer as ct
import weighted_fusion as wf
GASES=['He','H2','O2','N2','CH4','CO2']
def external(table,source,cutoff):
    with rdBase.BlockLogs():
        f=Bath(source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv',source/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json')
    props={f'p_exp_{g}':j for j,g in enumerate(GASES)}
    d=pd.read_csv(table);D={};cache={}
    for r in d[d.property.isin(props)].itertuples(index=False):
        if not np.isfinite(r.value) or not np.isfinite(r.unscaled_value) or r.unscaled_value<=0:continue
        if abs(r.value-np.log10(r.unscaled_value))>1e-6:raise ValueError('log validation failed')
        smi=str(r.p_csmiles)
        if smi not in cache:
            with rdBase.BlockLogs():
                m=molecule(smi)
                if m is None:m=molecule(r.smiles_string)
                cap=capped(m) if m is not None else None
            cache[smi]=None if m is None or cap is None or f.screen(m,'',cutoff) or f.screen(cap,'',cutoff,cap=True) else key(m)
        if (s:=cache[smi]) is None:continue
        D.setdefault(s,[[] for _ in GASES])[props[r.property]].append(r.value+10.)
    ss=sorted(D); y=np.array([[np.median(z) if len(z) else np.nan for z in D[x]] for x in ss])
    assert np.isfinite(y).any(1).all()
    return np.array(ss),y
def model(K,F,t,v,y):
    if len(t)<10: raise ValueError('Not enough external gas labels')
    A,B=tp.kern(K,F,t,v,.70)
    return tp.forecast(A,B,y[t],.025)
def geometry(source,table,target,cut=.7,permuted=False):
    s,Y=external(table,source,cut);G,_=neighborhood(s,.70); n=len(s)
    K,F=tp.feats([*s,*target]);near=K[n:,:n].max(1)
    assert near.max()<cut
    oof=np.empty_like(Y); target_heads=[]
    for j,g in enumerate(GASES):
        r=Y[:,j].copy(); keep=np.isfinite(r)
        if permuted:
            rng=np.random.default_rng(24030+j);r[keep]=rng.permutation(r[keep])
        for t,v in b.split(G,5,411):
            tt=t[keep[t]];oof[v,j]=model(K,F,tt,v,r)
        target_heads.append(model(K,F,np.flatnonzero(keep),np.arange(n,len(K)),r))
    Z=np.column_stack(target_heads)
    # Scaling and PCA fitted on external chemical-group-out predictions only.
    mu=oof.mean(0); sd=np.maximum(oof.std(0),.1);T=np.clip((oof-mu)/sd,-6,6);V=np.clip((Z-mu)/sd,-6,6)
    u,q,wt=np.linalg.svd(T,full_matrices=False); weights=np.maximum(q/np.sqrt(n),.35)**.5
    rot=V@wt.T/weights
    # Also report a gas-subspace metric with the first common permeability axis removed.
    return {'raw':F[n:],'pc3':rot[:,:3],'contrast':rot[:,1:4],'multigas':V,'fp':K[n:,n:]},{
        'external_structures':n,'external_groups':len(set(G)), 'gas_observed':dict(zip(GASES,np.isfinite(Y).sum(0))),
        'external_group_oof_R2_original_labels':{g:b.r2(Y[mask,j],oof[mask,j]) for j,g in enumerate(GASES) if (mask:=np.isfinite(Y[:,j])).sum()>1},
        'normalized_PC_variance':q*q/(q*q).sum(),'PC1_loadings':dict(zip(GASES,wt[0].tolist())),
        'nearest_external_Tanimoto':[near.min(),np.median(near),near.max()], 'cutoff':cut,'external_training_label_permutation':permuted}
W=np.array([0.,.25,.5,.75,1.])
AL=np.array([.012,.04,.12,.4])
GW=[.15,.45]
def gramg(B,t,v,k):
    if k=='fingerprint': return tp.kern(B['fp'],B['raw'],t,v,0.)
    T,V,_=b.transform(B[k],t,v)
    return b.kernel(T,V,'linear' if k=='multigas' else 1.)
def addpaths(B,X,y,w,t,v,mods,prior,views=('pc3','contrast','multigas','raw','fingerprint'),gram_builder=gramg):
    F=mods[-1].build(*mods[:3],{'FTIR':X['full'],'Chain':X['chain']},w,t,v)[0]
    K,J=F['Model B']; norm=max(K.trace()/len(K),1e-12);K=K/norm;J=J/norm
    D={}
    for view in views:
        A,C=gram_builder(B,t,v,view); q=[]
        for a in GW:
            vv,U=eigh((K+a*A)/(1+a),check_finite=False);r=((J+a*C)/(1+a))@U
            step=1/(np.maximum(vv,0)[:,None]+AL[None,:])
            def f(z):return ((r*(U.T@(z-z.mean())))@step).T+z.mean()
            bp=f(y[t]);dx=prior[v][None,:]-f(prior[t])
            q.append((bp[:,None,:]+W[None,:,None]*dx[:,None,:]).reshape(-1,len(v)))
        D[view]=np.vstack(q)
    return D
def blend(tra,V,y):
    # Stack selected submodels using only their inner OOF estimates, matching R3 penalty.
    keys=list(tra); A=np.column_stack([tra[x] for x in keys]);B=np.column_stack([V[x] for x in keys])
    c=np.array([float(x=='ref') for x in keys]);L=len(c)
    f=lambda w:np.mean((A@w-y)**2)+.30*np.square(w-c).sum()
    arg=minimize(f,c,bounds=[(0,1)]*L,constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],method='SLSQP',options={'maxiter':100,'ftol':1e-9})
    w=arg.x if arg.success else c
    return B@w,float(w[-1])
def run(B,X,y,g,w,names,mods,prior,seeds,branches=None,gram_builder=gramg):
    P={};choices={}
    branches=branches or [('supervised',['pc3','contrast','multigas']),('raw_geometry',['raw','fingerprint'])]
    views=[v for _,lis in branches for v in lis]
    for seed in seeds:
        O={};choices[seed]=[]
        for fold,(t,v) in enumerate(b.split(g,5,seed)):
            T={};A={};fs=seed+37*(fold+1)
            for a,i in b.split(g[t],3,fs+1009):
                pp=wf.paths(X,y,g,w,names,t[a],t[i],mods,prior,fs)
                gg=addpaths(B,X,y,w,t[a],t[i],mods,prior,views,gram_builder)
                for dest,Q in [(T,pp),(A,gg)]:
                    for k,p in Q.items():dest.setdefault(k,np.zeros((len(p),len(t))))[:,i]=p
            J=wf.paths(X,y,g,w,names,t,v,mods,prior,fs); H=addpaths(B,X,y,w,t,v,mods,prior,views,gram_builder)
            ref,_=wf.select(T,J,y[t],fold); fin={'r2_prior_fine':ref['r2_prior_fine'],'r3_locked':ref['blend_0.3']}
            def best(U):return {k:int(np.argmin(np.square(s-y[t]).mean(1))) for k,s in U.items()}
            bi=best(T);bi2=best(A)
            base={k:T[k][q] for k,q in bi.items()};bt={k:J[k][q] for k,q in bi.items()}
            choice={}
            for label,vs in branches:
                k=min(vs,key=lambda z:np.square(A[z][bi2[z]]-y[t]).mean());i=bi2[k]
                fin[label+'_alone']=H[k][i]
                fin[label+'_stack'],wt=blend({**base,'extra':A[k][i]},{**bt,'extra':H[k][i]},y[t])
                choice[label]={'view':k,'grid_index':i,'stack_weight':wt}
            choices[seed].append(choice)
            for k,p in fin.items():O.setdefault(k,np.zeros(len(y)))[v]=p
        assert all(np.isfinite(z).all() for z in O.values())
        P[seed]=O
    return P,choices
def stats(P,y,g):
    names=list(next(iter(P.values())));E=np.array([[np.square(d[k]-y) for k in names] for d in P.values()]);i=names.index('r3_locked')
    r=1-E.mean(2)/y.var();q=r.mean(0);group=[np.flatnonzero(g==k) for k in np.unique(g)];rng=np.random.default_rng(5151)
    e=E[:,i,:][:,None,:]-E
    d=[]
    for k in range(5000):
        ix=np.concatenate([group[j] for j in rng.integers(len(group),size=len(group))])
        d.append(e[:,:,ix].mean((0,2))/max(y[ix].var(),1e-12))
    bs=np.array(d);delta=q-q[i]
    return {k:{'R2_mean':q[j],'seed_R2':r[:,j],'delta_vs_R3':delta[j],
              'paired_CI90':np.quantile(bs[:,j],[.05,.95])} for j,k in enumerate(names)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--external',type=Path,required=True);p.add_argument('--polyverse',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('round5'));a=p.parse_args()
    X,y,g,ids,w,names,_=load(a.source);mods=old_modules(a.source);cg,_=neighborhood(g)
    y3=json.loads((Path(__file__).resolve().parents[1]/'round3/weighted_fusion_results.json').read_text())
    out={'PolyVERSE_sha256':hashlib.sha256(a.polyverse.read_bytes()).hexdigest(),'scope':'Grouped internal evaluation on an already studied Bath dataset; no test gas measurements. The calibration of geometry is external-only; Bath inner folds alone decide the candidate and committee weights.'}
    with threadpool_limits(1):
        B,audit=geometry(a.source,a.polyverse,g); prior,_=tp.train_prior(ct.get_ext(a.external),g);out['geometry']=audit
        for n,h in [('canonical',g),('chemical',cg)]:
            P,S=run(B,X,y,h,w,names,mods,prior,ct.FRESH)
            R=stats(P,y,h)
            assert np.allclose(R['r3_locked']['seed_R2'],y3[n]['metrics']['blend_0.3']['by_seed'],atol=1e-9,rtol=0)
            out[n]={'metrics':R,'choices':S}
            print(n,{m:round(v['R2_mean'],5) for m,v in R.items()},flush=True)
    dump(a.out/'transport_geometry_results.json',out)
if __name__=='__main__':main()
