"""Round-3 nested band-weighted kernels, residual transfer and regularized blending."""
from pathlib import Path
import sys,argparse
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'round2')]
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import benchmark as b
from data import load,neighborhood
from audits import old_modules,dump
import transfer_prior as tp
import confirm_transfer as ct
import residual_axes as ra
A=np.array([.003,.012,.04,.12,.4,1.2])
S=np.array([0.,.25,.5,.75,1.])
PRESETS={
 'weighted_legacyA':[('oldA',1)], 'weighted_legacyB':[('oldB',1)],
 'full_base':[('fullW',1),('chain35',.10)],
 'full_fine':[('fullW',1),('chain35',.10),('fineL',.16)],
 'deriv_fine':[('fullW',1),('chain35',.22),('fineL',.16),('fullD',.16)],
 'spectral_local':[('fullW',1),('chain35',.22),('fineR',.12),('fullR',.25)],
 'all_5':[('fullW',1),('chain35',.22),('fineL',.12),('rdkitR',.12),('polymerR',.12)],
 'chem_band_area':[('fullW',1),('chain35',.15),('band3200',.15),('band1740',.08),('band1120',.08)],
 'chain_topo':[('fullW',1),('chainT',.36),('fineL',.15)],
 'ftir_baseline':[('fullC',1),('chain35',.2),('fullW',.4)],
}
def paths(X,y,g,w,names,t,v,mods,prior,seed):
    P={}; m,f,c,h=mods
    legacy=h.build(m,f,c,{'FTIR':X['full'],'Chain':X['chain']},w,t,v)[0]
    B=b.batch(X,y,t,v,w,names)
    for k,a in zip(('oldA','oldB'),('Model A','Model B')):
        K,J=legacy[a]; scale=max(np.trace(K)/len(K),1e-12);B[k]=(K/scale,J/scale)
    p,fine,_=ra.candidate_paths(X,{'fine':X['fine']},y,g,w,t,v,mods,seed)
    Q=tp.base_components(mods,X,y,w,t,v,prior)[1]
    W=list(ct.FINE_S)
    P['ref']=(p[None,None,:]+np.array(tp.SCALES)[:,None,None]*Q[None,None,:]+np.array(W)[None,:,None]*fine['fine'][:,2][None,None,:]).reshape(-1,len(v))
    for name,blocks in PRESETS.items():
        wt=sum(a for k,a in blocks)
        K=sum(a*B[k][0] for k,a in blocks)/wt;J=sum(a*B[k][1] for k,a in blocks)/wt
        eig,U=eigh(K,check_finite=False); inv=1/(np.maximum(eig,0)[:,None]+A)
        factors=(J@U)
        smooth=lambda z: ((factors*((U.T@(z-z.mean()))[None,:]))@inv).T+z.mean()
        pred=smooth(y[t]); residual=prior[v][None,:]-smooth(prior[t])
        P[name]=(pred[:,None,:]+S[None,:,None]*residual[:,None,:]).reshape(-1,len(v))
    return P
def select(T,V,y,m):
    base={};out={};train={}
    for name in T:
        loss=np.mean((T[name]-y[None,:])**2,axis=1); i=int(np.argmin(loss)); train[name]=T[name][i];out[name]=V[name][i]
        base[name]=loss[i]
    # Exactly previously stated round-two complete comparator: use its original 5*3 grid.
    # The Round-3 committee may weight it, but does not change its prediction.
    out['legacy_A']=V['ref'][0]
    out['r2_prior']=V['ref'][3*np.argmin(np.square(T['ref'][::3]-y).mean(1))]
    out['r2_prior_fine']=out.pop('ref')
    train['r2_prior_fine']=train.pop('ref')
    names=list(train); Z=np.column_stack([train[k] for k in names]); X=np.column_stack([out[k] for k in names])
    center=np.array([float(n=='r2_prior_fine') for n in names]);n=len(names)
    scores={}
    for pen in [.08,.30]:
        def loss(w):z=Z@w-y;return np.mean(z**2)+pen*np.sum((w-center)**2)
        r=minimize(loss,center,bounds=[(0,1)]*n,constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],method='SLSQP',options={'maxiter':100,'ftol':1e-9})
        w=r.x if r.success else center
        k=f'blend_{pen}'
        out[k]=X@w;scores[k]=dict(zip(names,w))
    chosen=min(PRESETS,key=lambda n:base[n])
    out['select_kernel']=out[chosen]
    scores['chosen_kernel']=chosen
    return out,scores
def run(X,y,g,w,names,mods,prior,seeds):
    pred={};sel={}
    for seed in seeds:
        D={};sel[seed]=[]
        for m,(t,v) in enumerate(b.split(g,5,seed)):
            T={}
            # Same inner convention as the prospective Round-2 follow-up.
            foldseed=seed+37*(m+1)
            for a,c in b.split(g[t],3,foldseed+1009):
                p=paths(X,y,g,w,names,t[a],t[c],mods,prior,foldseed)
                for name,V in p.items():T.setdefault(name,np.zeros((len(V),len(t))))[:,c]=V
            P,r=select(T,paths(X,y,g,w,names,t,v,mods,prior,foldseed),y[t],m)
            sel[seed].append(r)
            for name,V in P.items():D.setdefault(name,np.zeros(len(y)))[v]=V
        assert all(np.isfinite(V).all() for V in D.values());pred[seed]=D
    return pred,sel
def assess(p,y,g,ids):
    cols=list(next(iter(p.values())));ar=np.array([[z[k] for k in cols] for z in p.values()])
    E=np.square(ar-y);R=1-E.mean(2)/y.var();rr=R.mean(0);base=cols.index('r2_prior_fine')
    groups=[np.flatnonzero(g==k) for k in np.unique(g)];rng=np.random.default_rng(1738);boot=[]
    for _ in range(5000):
        ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))]);boot.append(1-E[:,:,ix].mean((0,2))/max(y[ix].var(),1e-12))
    B=np.asarray(boot);paired=B-B[:,base,None];diff=rr-rr[base];off=np.quantile(np.max(diff[None,:]-paired,axis=1),.95)
    return {'metrics':{k:{'mean_R2':rr[i],'by_seed':R[:,i],'R2_CI90_fixed_oof':np.quantile(B[:,i],[.05,.95]),'delta_vs_r2_prior_fine':diff[i],
             'delta_CI90':np.quantile(paired[:,i],[.05,.95]),'simultaneous_one_sided_95_lower_vs_r2':diff[i]-off,
             'MAE':np.abs(ar[:,i]-y).mean()} for i,k in enumerate(cols)},
          'plot_inputs':{'id':ids,'y':y,'prediction_by_seed':{k:ar[:,i] for i,k in enumerate(cols) if k in ['legacy_A','r2_prior_fine','blend_0.3','blend_0.08','select_kernel']}}}
def main():
    a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--external',type=Path,required=True)
    a.add_argument('--out',type=Path,default=Path('round3'));z=a.parse_args()
    X,y,g,ids,w,names,_=load(z.source);mods=old_modules(z.source);cg,_=neighborhood(g)
    result={'interpretation':'New development arms and fixed old comparator, all Bath labels reused from earlier research. Committee weights trained from inner grouped OOF of candidate arms; meta-weight estimates may be noisy. No posthoc seed selection.'}
    with threadpool_limits(1):
        prior,v=tp.train_prior(ct.get_ext(z.external),g)
        for l,h in [('canonical',g),('chemical',cg)]:
            p,q=run(X,y,h,w,names,mods,prior,ct.FRESH);r=assess(p,y,h,ids);r['selection']=q;result[l]=r
            print(l,[(k,round(x['mean_R2'],4)) for k,x in r['metrics'].items()],flush=True)
    dump(z.out/'weighted_fusion_results.json',result)
if __name__=='__main__':main()
