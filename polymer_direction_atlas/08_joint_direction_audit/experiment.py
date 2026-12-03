"""Conditional vs marginal directions in the fixed Bath additive Ridge geometry."""
from pathlib import Path
import argparse, importlib.util, json, subprocess
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('atlas04',HERE.parent/'04_bottleneck_diagnosis'/'experiment.py')
q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
d,b=q.d,q.b
VIEWS=('FTIR','Fine','RDKit','Polymer','Chain')
MET=('no_block','marginal_rank1','pc_rank1','frozen_parallel','frozen_orthogonal')

def solve(K,a,r):
    return cho_solve(cho_factor((K+K.T)/2+a*np.eye(len(K)),check_finite=False),r,check_finite=False)

def gram(parts):
    return np.array([T@T.T for T,V in parts]),np.array([V@T.T for T,V in parts])

def data(X,y,G,w,names,t,v,p):
    Q=q.geometry(X,y,G,w,names,t,v,p,compact=False,desc=False)['full']
    # Equivalent to Atlas 04 kernel normalization.
    parts=[(T/np.sqrt(q.WS),V/np.sqrt(q.WS)) for T,V in Q]
    # Center kernel coordinates (which may have residual coordinates at 1e-16).
    # Match Atlas 04 prediction by requiring the RBF geometry already centered.
    for T,_ in parts: assert np.max(np.abs(T.mean(axis=0)))<1e-8
    return parts

def diagnose(parts,r,lam,Ks=None,Js=None):
    if Ks is None: Ks,Js=gram(parts)
    K,J=Ks.sum(0),Js.sum(0)
    c=solve(K,lam,r)
    fp=J@c
    return fp,components(parts,r,lam,Ks,Js,c,fp)

def components(parts,r,lam,Ks,Js,c,fp):
    K,J=Ks.sum(0),Js.sum(0)
    results=[]
    for m,(T,V) in enumerate(parts):
        Km,Jm=Ks[m],Js[m]
        Ko,Jo=K-Km,J-Jm
        background=Jo@solve(Ko,lam,r)
        # beta lives in the same coordinates as the marginal ridge direction.
        beta=T.T@c
        sep=T.T@solve(Km,lam,r)
        um=sep/max(np.linalg.norm(sep),1e-15)
        bp=um*float(um@beta)
        bo=beta-bp
        # Block row of the ridge normal equations: A_m β_m = X_m'(r−Σ_n X_n β_n).
        # Attribute the rotation (orthogonal component) to the other fitted
        # scores using an exact signed projection, not an additive R² share.
        shifts=np.array([-T.T@solve(Km,lam,Kn@c) if n!=m else np.zeros_like(beta) for n,Kn in enumerate(Ks)])
        np.testing.assert_allclose(sep+shifts.sum(0),beta,atol=2e-8)
        rotation_shares=shifts@bo/(bo@bo) if bo@bo>1e-14 else np.zeros(len(parts))
        np.testing.assert_allclose(rotation_shares.sum(),float(bo@bo>1e-14),atol=2e-8)
        def predict_score(bx):
            return Jo@solve(Ko,lam,T@bx)
        raw=V@beta
        rec=predict_score(beta)
        parallel=V@bp-predict_score(bp)
        orthogonal=V@bo-predict_score(bo)
        np.testing.assert_allclose(fp-background,raw-rec,atol=2e-8)
        np.testing.assert_allclose(raw-rec,parallel+orthogonal,atol=2e-8)
        np.testing.assert_allclose(float(bp@bo),0,atol=1e-10)
        # Solve the ridge partial-regression problem independently in dual form.
        # N = I - Ko @ inv(Ko+λI) = λ*inv(Ko+λI)
        # β = T' sqrt(N) (sqrt(N) Km sqrt(N)+λI)^-1 sqrt(N) r.
        z,U=np.linalg.eigh(Ko)
        N=(U*np.sqrt(lam/(np.maximum(z,0)+lam)))@U.T
        check=T.T@N@solve(N@Km@N,lam,N@r)
        np.testing.assert_allclose(check,beta,atol=2e-8)
        # Same λ and the same background kernels; only m is rank constrained.
        def constrained(u):
            t=T@u; v=V@u
            return (Jo+np.outer(v,t))@solve(Ko+np.outer(t,t),lam,r)
        _,pc=np.linalg.eigh(Km)
        w=T.T@pc[:,-1]; w/=np.linalg.norm(w)
        np.testing.assert_allclose(Ko@c+Km@c,(Ko+Km)@c,atol=1e-9)
        values={'no_block':background,'marginal_rank1':constrained(um),'pc_rank1':constrained(w),
                'frozen_parallel':background+parallel,'frozen_orthogonal':background+orthogonal}
        full_b=np.linalg.norm(beta)
        results.append(dict(values=values,raw=raw,reconstruction=rec,parallel=parallel,orthogonal=orthogonal,
                    cos=float(beta@um)/max(full_b,1e-15),energy=full_b**2,
                    check=float(np.max(np.abs(check-beta))), exact=float(np.max(np.abs(fp-background-raw+rec))),
                    rotation_shares=rotation_shares))
    return results

def inner(X,y,G,w,N,t,p,seed):
    scores=np.full((len(q.A)*len(q.S),len(t)),np.nan)
    for a,c in b.split(G[t],3,seed):
        T,V=t[a],t[c]
        Ks,Js=gram(data(X,y,G,w,N,T,V,p))
        scores[:,c]=q.predict(Ks.sum(0),Js.sum(0),y[T],p[T],p[V])
    assert np.isfinite(scores).all()
    k=np.argmin(((scores-y[t])**2).mean(1))
    return float(q.A[k//len(q.S)]),float(q.S[k%len(q.S)])

def ratio(n,d):
    return float(n/max(d,1e-14))

def fold(X,y,G,w,N,t,v,p,seed):
    lam,sc=inner(X,y,G,w,N,t,p,seed)
    parts=data(X,y,G,w,N,t,v,p)
    r=(y-sc*p)[t]; mu=r.mean()
    p_full,C=diagnose(parts,r-mu,lam)
    off=sc*p[v]+mu
    # Independent check of prediction convention against the archived grid helper.
    K,J=gram(parts)
    old=q.predict(K.sum(0),J.sum(0),y[t],p[t],p[v],al=[lam],scale=[sc])[0]
    np.testing.assert_allclose(old,p_full+off,atol=1e-8)
    stress={}
    for fac in (.5,2.):
        pred,cmp=diagnose(parts,r-mu,lam*fac,K,J)
        stress[fac]=(pred+off,cmp)
    # Remove the added supervised full-spectrum coordinate, keep the same λ
    # and calibrated scaling; sensitivity isolates weighted measured spectra.
    bare=[(parts[0][0][:,:-1],parts[0][1][:,:-1]),*parts[1:]]
    pred,cmp=diagnose(bare,r-mu,lam)
    stress['without_supervised_FTIR']=(pred+off,cmp)
    return p_full+off, C, off, (lam,sc),stress

def run(X,y,G,w,N,p,seeds,D):
    P={m:{k:[] for k in MET} for m in VIEWS}; F=[]
    S={m:{k:[] for k in ('raw','reconstruction','parallel','orthogonal')} for m in VIEWS}
    labels={m:[] for m in VIEWS};ad=[]
    stresses={fac:{'full':[],**{m:[] for m in VIEWS}} for fac in (.5,2.,'without_supervised_FTIR')}
    for s in seeds:
        pr=np.full(len(y),np.nan); nd=np.zeros(len(y))
        Z={m:{k:np.full(len(y),np.nan) for k in MET} for m in VIEWS}
        R={m:{k:np.full(len(y),np.nan) for k in S[m]} for m in VIEWS}
        stress_s={fac:{'full':np.full(len(y),np.nan),
          **{m:{'cos':[],'rotation':[],'marginal_rank1':np.full(len(y),np.nan),'no_block':np.full(len(y),np.nan)} for m in VIEWS}} for fac in stresses}
        for j,(t,v) in enumerate(b.split(G,5,s)):
            assert not set(G[t])&set(G[v])
            nd[v]=D[np.ix_(v,t)].min(1)
            pr[v],C,off,meta,sens=fold(X,y,G,w,N,t,v,p,s+37*(j+1)+1009)
            for fac,(pred,cmp) in sens.items():
                stress_s[fac]['full'][v]=pred
                for m,value in zip(VIEWS,cmp):
                    stress_s[fac][m]['cos'].append(value['cos'])
                    stress_s[fac][m]['rotation'].append(value['rotation_shares'])
                    for k in ('marginal_rank1','no_block'): stress_s[fac][m][k][v]=value['values'][k]+off
            k_energy=sum(z['energy'] for z in C)
            for m,z in zip(VIEWS,C):
                for name,value in z['values'].items(): Z[m][name][v]=value+off
                for name in S[m]: R[m][name][v]=z[name]
                labels[m].append(dict(cos=z['cos'],energy=z['energy']/k_energy,check=z['check'],exact=z['exact'],n=len(v),
                                rotation_shares=z['rotation_shares'],
                                chosen=meta))
        assert np.isfinite(pr).all()
        for m in VIEWS:
            for name in P[m]: P[m][name].append(Z[m][name])
            for name in S[m]: S[m][name].append(R[m][name])
        F.append(pr);ad.append(nd)
        for fac,ss in stress_s.items():
            for k,z in ss.items():stresses[fac][k].append(z)
        print(s,round(b.r2(y,pr),4),flush=True)
    return np.array(F),P,S,labels,np.array(ad),stresses

def summary(F,P,S,labels,ad,stresses,y,G):
    # Bootstrap clusters with replacement, retaining all repeat-schedule residuals.
    # For groups drawn more than once all members' observation weights rise together.
    _,c=np.unique(G,return_inverse=True)
    g=np.bincount(c)
    rng=np.random.default_rng(1708)
    w=rng.multinomial(len(g),np.ones(len(g))/len(g),size=2000)
    n=w@g
    sy=np.bincount(c,weights=y); syy=np.bincount(c,weights=y*y)
    tss=(w@syy)-(w@sy)**2/n
    T=((y-y.mean())**2).sum()
    def mse(P):
        return ((np.asarray(P)-y)**2).mean(0)
    def r2(P): return 1-float(mse(P).sum()/T)
    points=[]; boot=[]
    metrics={}; diag={}
    for m in VIEWS:
        z=P[m]; r=S[m]; ll=labels[m]
        metrics[m]={name:r2(Z) for name,Z in z.items()}
        # Four paired comparisons: exact value, marginal subspace constraint,
        # matched one-axis supervised advantage, orthogonal part after removal.
        contrast=((F,z['no_block']),(F,z['marginal_rank1']),
                  (z['marginal_rank1'],z['pc_rank1']),(F,z['frozen_parallel']))
        for A,B in contrast:
            gain=mse(B)-mse(A)
            points.append(gain.sum()/T)
            boot.append((w@np.bincount(c,weights=gain))/tss)
        sep=r['raw'];rec=r['reconstruction']; par=r['parallel'];orth=r['orthogonal']
        Q=1-ratio(np.sum((np.array(sep)-rec)**2),np.sum(np.array(sep)**2))
        diag[m]=dict(cosine_median=float(np.median([s['cos'] for s in ll])),
                     cosine_10_90=np.quantile([s['cos'] for s in ll],[.1,.9]).tolist(),
                     weight_median=float(np.median([s['energy'] for s in ll])),
                     recovery_q2=float(Q), raw_rms=float(np.sqrt(np.mean(np.array(sep)**2))),
                     orthogonal_rms=float(np.sqrt(np.mean(np.array(orth)**2))),
                     parallel_rms=float(np.sqrt(np.mean(np.array(par)**2))),
                     increment_rms=float(np.sqrt(np.mean((np.array(sep)-rec)**2))),
                     correction_rms=float(np.sqrt(np.mean(np.array(rec)**2))),
                     mean_signed_rotation_shares=np.mean([s['rotation_shares'] for s in ll],axis=0).tolist(),
                     dominant_positive_rotation_fold_fraction=np.bincount(
                         np.argmax([s['rotation_shares'] for s in ll],axis=1),minlength=len(VIEWS)).astype(float).tolist(),
                     exact_error=max(s['exact'] for s in ll),independent_schur_error=max(s['check'] for s in ll))
        diag[m]['dominant_positive_rotation_fold_fraction']=[x/len(ll) for x in diag[m]['dominant_positive_rotation_fold_fraction']]
    boot=np.array(boot); points=np.array(points); sd=np.std(boot,axis=1,ddof=1)
    q95=np.quantile(np.max(np.abs((boot-points[:,None])/np.maximum(1e-12,sd[:,None])),axis=0),.95)
    stat={m:{} for m in VIEWS}
    for i,(m,test) in enumerate((m,n) for m in VIEWS for n in ('increment','gain_over_marginal','marginal_over_pc','gain_from_orthogonal')):
        stat[m][test]=dict(delta_r2=float(points[i]),ci95=np.quantile(boot[i],[.025,.975]).tolist(),
                           simultaneous95=(points[i]+np.array([-1,1])*q95*sd[i]).tolist())
    DA=ad.mean(0)
    bins=np.array_split(np.argsort(DA),4)
    ad_summary={'morgan_distance_median':[float(np.median(DA[ix])) for ix in bins],
                'overall_mae':[float(np.mean(np.abs(F[:,ix]-y[ix]))) for ix in bins],
                'coverage':(np.arange(1,5)/4).tolist()}
    loss=mse(F); ext=np.argsort(abs(y-np.median(y)))[-13:]
    ad_summary.update(extreme_count=13,extreme_sse_fraction=float(loss[ext].sum()/loss.sum()))
    ad_summary['increment_mae_by_distance_quartile']={m:
          [float(np.mean(np.abs(np.array(P[m]['no_block'])[:,ix]-y[ix])-np.abs(F[:,ix]-y[ix]))) for ix in bins] for m in VIEWS}
    stress={}
    for fac,ss in stresses.items():
        rr=r2(ss['full'])
        stress[str(fac)]={'full_r2':rr,'geometry':{m:{
          'cosine_median':float(np.median([z['cos'] for z in ss[m]])),
          'mean_signed_rotation_shares':np.mean([z['rotation'] for z in ss[m]],axis=(0,1)).tolist(),
          'gain_over_marginal':rr-r2([z['marginal_rank1'] for z in ss[m]]),
          'increment':rr-r2([z['no_block'] for z in ss[m]])} for m in VIEWS}}
    return dict(full_r2=r2(F), metrics=metrics,contrast=stat,geometry=diag,AD=ad_summary,lambda_sensitivity=stress)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--external',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'panel_data.json')
    p.add_argument('--smoke',action='store_true')
    arg=p.parse_args()
    X,y,g,ids,w,names,audit=d.load(arg.source)
    assert audit['commit']=='41a4f0f0be81e208abc978e8ede9af6dfb2fbdb6'
    assert len(y)==124 and len(set(g))==116 and d.pe.sha(arg.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    d.RDLogger.DisableLog('rdApp.*')
    G,missing=d.neighborhood(g); assert len(set(G))==88 and missing==0
    fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp=[fpgen.GetFingerprint(Chem.MolFromSmiles(z)) for z in g]
    D=1-np.array([DataStructs.BulkTanimotoSimilarity(z,fp) for z in fp])
    ref=json.loads((HERE.parent/'02_component_recovery'/'panel_data.json').read_text())['tests']
    result=dict(source_commit=audit['commit'],target='log10 CO2 Barrer',
          n=len(y),groups=len(set(G)),view_order=VIEWS,tests={})
    with d.threadpool_limits(1):
        prior,_=d.tp.train_prior(d.ct.get_ext(arg.external),g)
        for mode in ('strict','strict_alt'):
            seeds=ref[mode]['seeds']
            if arg.smoke:seeds=seeds[:1]
            result['tests'][mode]={'seeds':seeds,**summary(*run(X,y,G,w,names,prior,seeds,D),y,G)}
            d.dump(arg.out,result)
if __name__=='__main__': main()
