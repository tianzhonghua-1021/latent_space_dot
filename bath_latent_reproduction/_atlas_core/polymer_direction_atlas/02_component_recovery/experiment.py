"""Exact frozen use, nested refit, and score recoverability for the five-to-one atlas branch."""
from pathlib import Path
from _atlas_core.runner import reference_path
import argparse,importlib.util,itertools,json,sys
from collections import defaultdict
from math import factorial
import numpy as np
from scipy.stats import rankdata
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator

HERE=Path(__file__).resolve().parent
pa=HERE.parent/'01_joint_vs_separate'/'experiment.py'
spec=importlib.util.spec_from_file_location('atlas01',pa);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
d=a.d;b=a.b;wf=a.wf;f=a.f;ROOT=a.ROOT
F=a.FEAT;FULL=31;MS=list(range(32));EPS=1e-12
USE=[FULL,*[FULL^(1<<i) for i in range(5)],FULL^3,FULL^12,FULL^20]
LAM=.12
AL=np.array(wf.A);S=np.array(wf.S)
def blocks(X,y,G,w,names,t,v,prior,B):
    fT,fV,ix=b.transform(X['full'],t,v);g=w[ix]
    s=np.sqrt(np.where((g>=1120)&(g<=1200),8.,np.where((g>=3200)&(g<=3400),4.,1.)))
    A,C=a.normalize(fT*s,fV*s)
    u,j=d.fit_held_training_groups(*b.kernel(fT,fV,'linear'),(y-prior)[t],.50,G[t])
    q=a.join([(A,C),a.scale(*a.normalize(u[:,None],j[:,None]),.14)])
    Fi,V,_=b.transform(X['fine'],t,v,mincov=.55)
    tail=a.scale(*a.normalize(*d.top_pcs(Fi,V,8,tail=True)),.14)
    out=[q,tail]
    for name in ('rdkit','polymer'):
        x,z,_=b.transform(X[name],t,v,mincov=.75)
        out.append(a.scale(*a.normalize(x,z),.10))
    out.append(a.scale(*a.coordinates(*B['chain35']),.15))
    R=(y-prior)[t];T=[];V=[]
    for p,z in out:
        vec=a.pls_axes(p,R,1,shrink=LAM)[:,0]
        T.append(p@vec);V.append(z@vec)
    T=np.stack(T,axis=1); V=np.stack(V,axis=1)
    assert np.max(np.abs(T.mean(0)))<1e-9
    return T,V

def maskmat(z):
    return np.array([i for i in range(len(F)) if z&(1<<i)],int)

def scalar_axis(T,V,r,ids):
    w=np.zeros(T.shape[1])
    if len(ids):
        q=T[:,ids];g=q.T@q
        w[ids]=np.linalg.solve(g+LAM*np.eye(len(g)),q.T@(r-r.mean()))
        norm=np.linalg.norm(w)
        if norm>EPS:w/=norm
    return (T*w)/np.sqrt(sum(a.WGT)),(V*w)/np.sqrt(sum(a.WGT)),w

def regress(T,V,y,pt,pv):
    """Rank-one equivalent of the R11 smoother, including residual-scale grid."""
    T=T.sum(1);V=V.sum(1);mu=T.mean();T=T-mu;V=V-mu
    m=y.mean(); p=pt.mean();base=m+(V[:,None]*(T@(y-m)))/(T@T+AL)[None,:]
    py=p+(V[:,None]*(T@(pt-p)))/(T@T+AL)[None,:]
    return (base.T[:,None,:]+S[None,:,None]*(pv-py.T)[:,None,:]).reshape(-1,len(pv))

def mix_decomp(T,V,y,pt,pv,sel):
    z=T.sum(1);m=T.mean(0);q=AL[sel//len(S)];s=S[sel%len(S)]
    yy=y-s*pt;ym=yy.mean()
    slope=(z-z.mean())@(yy-ym)/(np.square(z-z.mean()).sum()+q)
    return ym+s*pv,(V-m)*slope,slope

def predict_scores(T,V,j,src):
    x=T[:,src];z=V[:,src];m=x.mean(0);s=x.std(0).clip(min=1e-10)
    x=(x-m)/s;z=(z-m)/s;u=T[:,j].mean()
    c=x.T@x
    return u+z@np.linalg.solve(c+.05*len(x)*np.eye(len(c)),x.T@(T[:,j]-u))

def paths(X,y,G,w,names,t,v,mods,prior,seed):
    old=b.batch;save=wf.PRESETS;holder=[]
    restore=f.restore(old,prior,G)
    def fn(X,y,t,v,w,names):
        D=restore(X,y,t,v,w,names)
        holder.append(blocks(X,y,G,w,names,t,v,prior,D))
        return D
    try:
        b.batch=fn;wf.PRESETS=d.OLD|{'axis_plus_tail':f.SET['axis_plus_tail']}
        Z=wf.paths(X,y,G,w,names,t,v,mods,prior,seed)
    finally:b.batch=old;wf.PRESETS=save
    T,V=holder[0];r=y[t]-prior[t];C=None
    for mask in MS:
        u,q,h=scalar_axis(T,V,r,maskmat(mask))
        Z['mask_'+str(mask)]=regress(u,q,y[t],prior[t],prior[v])
        if mask==FULL:C=(u,q,h)
    return Z,(T,V,C)

def stacking(I,Q,y,k,j):
    old=wf.PRESETS;wf.PRESETS=d.OLD|{k:f.SET['axis_plus_tail'] if k=='axis_plus_tail' else [(k,1)]}
    keys=['ref',*wf.PRESETS]
    try:
        p,info=wf.select({n:I[n] for n in keys},{n:Q[n] for n in keys},y,j)
    finally:wf.PRESETS=old
    return p['blend_0.3'],info['blend_0.3'][k]

def aggregate_rho(x,y):
    if len(x)<6 or np.ptp(x)<EPS or np.ptp(y)<EPS:return np.nan
    return np.corrcoef(rankdata(x),rankdata(y))[0,1]
def run(X,y,G,w,names,g,mods,prior,seeds,probe,D):
    P=defaultdict(list);stats=[];AD=[]
    for seed in seeds:
        H=defaultdict(lambda:np.full(len(y),np.nan));ad=np.full(len(y),np.nan)
        for j,(t,v) in enumerate(b.split(G,5,seed)):
            assert not set(G[t])&set(G[v])
            s=seed+37*(j+1);I={};ad[v]=D[np.ix_(v,t)].min(1)
            for aa,bb in b.split(G[t],3,s+1009):
                Z,_=paths(X,y,G,w,names,t[aa],t[bb],mods,prior,s)
                for k,V in Z.items():I.setdefault(k,np.zeros((len(V),len(t))))[:,bb]=V
            Z,state=paths(X,y,G,w,names,t,v,mods,prior,s)
            T,V,(u,q,vec)=state
            for k in MS:
                sel=np.argmin(np.square(I['mask_'+str(k)]-y[t]).mean(1))
                H['refit_'+str(k)][v]=Z['mask_'+str(k)][sel]
                if k==FULL:fc=int(sel)
            h,comp,slope=mix_decomp(u,q,y[t],prior[t],prior[v],fc)
            assert np.max(abs(h+comp.sum(1)-H['refit_31'][v]))<2e-8
            for k in MS:H['frozen_'+str(k)][v]=h+comp[:,maskmat(k)].sum(1)
            for k in USE:
                key='mask_'+str(k)
                keep=np.arange(fc%len(S),len(AL)*len(S),len(S))
                pick=keep[np.argmin(np.square(I[key][keep]-y[t]).mean(1))]
                H['fixed_prior_'+str(k)][v]=Z[key][pick]
                H['fixed_both_'+str(k)][v]=Z[key][fc]
            H['r11'][v],_=stacking(I,Z,y[t],'axis_plus_tail',j)
            for k in USE:
                pp,ww=stacking(I,Z,y[t],'mask_'+str(k),j)
                H['stack_refit_'+str(k)][v]=pp
                if k==FULL:w0=ww
            for k in USE:H['stack_frozen_'+str(k)][v]=H['stack_refit_31'][v]+w0*(H['frozen_'+str(k)][v]-H['frozen_31'][v])
            Q2=np.full((5,6,2),np.nan)
            for i in range(5):
                miss=FULL^(1<<i);zero=H['frozen_'+str(miss)][v]
                for s0 in [0,1,2,3,4,5]:
                    if s0==i:continue
                    inp=[s0] if s0<5 else [k for k in range(5) if k!=i]
                    pr=predict_scores(T,V,i,inp)
                    P_hat=zero+pr*vec[i]*slope/np.sqrt(sum(a.WGT))
                    H['proxy_'+str(i)+'_'+str(s0)][v]=P_hat
                    Q2[i,s0]=[np.square(V[:,i]-pr).sum(),np.square(V[:,i]-T[:,i].mean()).sum()]
            name=probe[1];M=probe[0][v]
            Rho={}
            for k in range(M.shape[1]):
                good=np.isfinite(M[:,k])
                if good.sum()>=6:
                    Rho[name[k]]=[aggregate_rho(M[good,k],comp[good,h0]) for h0 in range(5)]
            stats.append({'Q2_sse_sst':Q2,'signed_effect':vec*slope/np.sqrt(sum(a.WGT)),
                          'component_squares':np.square(comp).mean(0),
                          'component_variances':np.var(comp,axis=0),'component_cor':np.corrcoef(comp.T),
                          'mean_stack_weight':w0,'rank_probe':Rho,'full_prior_scale':float(S[fc%len(S)])})
        for k,z in H.items():
            assert np.isfinite(z).all(),k;P[k].append(z)
        AD.append(ad)
        print(seed,{k:round(b.r2(y,H[k]),4) for k in ('r11','refit_31','stack_refit_31','refit_30','refit_29','refit_15')},flush=True)
    return {k:np.stack(v) for k,v in P.items()},stats,np.stack(AD)

def summary(P,y,G,stats,AD):
    _,ix=np.unique(G,return_inverse=True); ng=len(set(ix))
    W=np.random.default_rng(78141).multinomial(ng,np.full(ng,1/ng),size=2000)
    c=lambda v:np.bincount(ix,weights=v,minlength=ng)
    n=W@c(np.ones(len(y)));v=np.maximum(W@c(y*y)-(W@c(y))**2/n,EPS)
    err={k:(p-y)**2 for k,p in P.items()}
    B={k:1-W@c(z.mean(0))/v for k,z in err.items()}
    R={k:1-z.mean()/y.var() for k,z in err.items()}
    M={k:{'R2':R[k],'CI95':np.quantile(B[k],[.025,.975]),'MAE':np.mean(abs(P[k]-y)),
          'seed_R2':1-z.mean(1)/y.var()} for k,z in err.items()}
    def fmt(point,boot):
        return {'delta':point,'CI95':np.quantile(boot,[.025,.975])}
    def delta(a,b):return fmt(R[a]-R[b],B[a]-B[b])
    comp={}
    for z in ('frozen','refit','stack_frozen','stack_refit'):
        base=z+'_31';L=[z+'_'+str(FULL^(1<<i)) for i in range(5)]
        rows={F[i]:delta(k,base) for i,k in enumerate(L)}
        D0=np.array([R[k]-R[base] for k in L])
        B0=np.stack([B[k]-B[base] for k in L],axis=1)
        peak=np.max(abs(B0-D0),axis=1)
        r=np.quantile(peak,.95)
        for name,(k,ci) in zip(F,zip(D0,B0.T)):
            rows[name]['simultaneous_CI95']=np.array([k-r,k+r])
        duo={}
        for i,j in [(0,1),(2,3),(2,4)]:
            m=FULL^(1<<i)^(1<<j);a=z+'_'+str(m);q0,q1=L[i],L[j]
            duo[F[i]+' + '+F[j]]={'joint_drop':delta(a,base), 'extra_loss_beyond_additive':
                               fmt(R[q0]+R[q1]-R[a]-R[base],B[q0]+B[q1]-B[a]-B[base])}
        comp[z]={'single':rows,'paired':duo}
        if not z.startswith('stack'):
            shap={}
            for i in range(5):
                a0=[];b0=[]
                for mask in MS:
                    if mask&(1<<i):continue
                    u=mask.bit_count()
                    wgt=factorial(u)*factorial(5-u-1)/factorial(5)
                    j=mask|(1<<i);p0=z+'_'+str(mask);p1=z+'_'+str(j)
                    a0.append(wgt*(R[p1]-R[p0]));b0.append(wgt*(B[p1]-B[p0]))
                shap[F[i]]=fmt(sum(a0),sum(b0))
            assert abs(sum(u['delta'] for u in shap.values())-(R[base]-R[z+'_0']))<1e-8
            comp[z].update({'shapley':shap,'entire_gain_vs_empty_subset':delta(base,z+'_0')})
    for z in ('fixed_prior','fixed_both'):
        comp[z]={}
        for i,name in enumerate(F):
            m=FULL^(1<<i)
            comp[z][name]={'drop':delta(z+'_'+str(m),z+'_31'),
                           'recovery_vs_frozen':delta(z+'_'+str(m),'frozen_'+str(m))}
    comp['refit_recovery']={name:delta('refit_'+str(FULL^(1<<i)),'frozen_'+str(FULL^(1<<i))) for i,name in enumerate(F)}
    E=np.nansum([k['Q2_sse_sst'] for k in stats],axis=0)
    probe={}
    for i in range(5):
        d0={}
        for j in range(6):
            if i==j:continue
            k='proxy_'+str(i)+'_'+str(j);miss='frozen_'+str(FULL^(1<<i))
            d0[F[j] if j<5 else 'all_other']={'Q2':1-E[i,j,0]/max(EPS,E[i,j,1]),
                            'imputed_addback':delta(k,miss),'gap_to_actual_full':delta(k,'frozen_31')}
        probe[F[i]]=d0
    Vstats={}
    for k in ('signed_effect','component_squares','component_variances','component_cor','mean_stack_weight','full_prior_scale'):
        Vstats[k]=np.nanmean([x[k] for x in stats],axis=0)
    pv={}
    for nm in sorted(set().union(*[set(z['rank_probe']) for z in stats])):
        a0=np.array([z['rank_probe'].get(nm,[np.nan]*5) for z in stats]);n=np.isfinite(a0).sum(0)
        pv[nm]=np.where(n>0,np.nansum(a0,0)/np.maximum(n,1),np.nan)
    Vstats['named_probes']=pv
    Vstats['r11_vs_full_stack']=delta('stack_refit_31','r11')
    order=np.argsort(AD.mean(0),kind='stable');ks=['r11','refit_31','refit_30','refit_15','stack_refit_31']
    cv=[]
    for frac in [.5,.6,.7,.8,.9,1]:
        j=order[:int(np.ceil(frac*len(y)))]
        cv.append({'coverage':len(j)/len(y),'R2':{k:1-err[k][:,j].mean()/y[j].var() for k in ks},
                   'MAE':{k:abs(P[k][:,j]-y[j]).mean() for k in ks}})
    e=err['refit_31'].mean(0);qe=abs(y-np.median(y))>=np.quantile(abs(y-np.median(y)),.9)
    gs=c(e);q=ix!=np.argmax(gs)
    ADout={'coverage':cv,'extreme_share_items':qe.mean(),'extreme_SSE':e[qe].sum()/e.sum(),
           'worst_group_SSE':gs.max()/gs.sum(),'refit31_posthoc_R2_without_worst_group':1-e[q].mean()/y[q].var(),
           'quartile_MAE':[abs(P['refit_31'][:,j]-y[j]).mean() for j in np.array_split(order,4)]}
    return dict(metrics=M,removal=comp,recovery=probe,components=Vstats,AD=ADout)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--mode',choices=['strict','strict_alt','canonical'])
    o=p.parse_args()
    X,y,g,ids,w,names,_=d.load(o.source); assert len(y)==124 and len(set(g))==116
    args=dict(source='41a4f0f0be81e208abc978e8ede9af6dfb2fbdb6',n=124,canonical_groups=116,chemical_groups=88,
              score_order=F,primary='refit single-view removal with simultaneous CIs',tests={})
    d.RDLogger.DisableLog('rdApp.*')
    cg,n=d.neighborhood(g);assert n==0 and len(set(cg))==88
    fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);fp=[fpgen.GetFingerprint(Chem.MolFromSmiles(k)) for k in g]
    D=1-np.array([DataStructs.BulkTanimotoSimilarity(m,fp) for m in fp])
    mods=d.old_modules(o.source);probe=a.probe_inputs(X,w,names,g)
    ref=json.loads(reference_path(1).read_text())['tests']
    with d.threadpool_limits(1):
        prior=np.zeros(len(y),dtype=float)
        for mode,G in [('strict',cg),('strict_alt',cg),('canonical',g)]:
            if o.mode and o.mode!=mode:continue
            r=ref[mode];P,M,A=run(X,y,G,w,names,g,mods,prior,r['seeds'],probe,D)
            parity={}
            for src0,here0 in [('r11','r11'),('branch_lateR5to1','refit_31'),('stack_lateR5to1','stack_refit_31')]:
                if 'metrics' not in r:continue
                saved=r['metrics'][src0]['seed_R2'];asked=[b.r2(y,z) for z in P[here0]]
                # Portable archived replay: tolerate small BLAS / optimizer rounding.
                np.testing.assert_allclose(asked,saved,atol=1e-6,rtol=0)
                parity[src0]=max(abs(np.asarray(asked)-saved))
            result=summary(P,y,G,M,A)
            result.update(seeds=r['seeds'],replay_seed_R2_max_abs=parity)
            args['tests'][mode]=result
            o.out.write_text(json.dumps(a.plain(args),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    assert o.out.stat().st_size<=10_000_000

if __name__=='__main__':main()
