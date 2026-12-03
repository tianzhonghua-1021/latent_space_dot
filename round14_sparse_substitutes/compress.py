"""If extrapolating from other bands fails, how many measured window coordinates suffice?"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,svd
from sklearn.cross_decomposition import PLSRegression
import substitutes as s
from substitutes import d,BANDS

LABELS=['drop','raw','PC1','PC2','PC4','mean_slope','PLS2']

def paths(Z,y,t,v,w,prior):
    X=Z['X']
    outside=~np.logical_or.reduce([(w>=a-28)&(w<=b+28) for a,b in BANDS.values()])
    W,J=d.b.kernel(*s.transform(X['full'][:,outside],t,v)[:2],'linear')
    C,S=d.b.transform(X['chain'],t,v,mincov=.55)[:2]; M,H=d.b.kernel(C,S,1)
    C,S=d.b.transform(X['rdkit'],t,v)[:2];N,L=d.b.kernel(C,S,'linear')
    base=(W+.15*M+.10*N,J+.15*H+.10*L)
    K={}
    for b,(lo,hi) in BANDS.items():
        true=Z['Y'][b]['raw']; U,V,_=s.transform(true,t,v)
        _,S,Q=svd(U,full_matrices=False,check_finite=False)
        z=(w[(w>=lo)&(w<=hi)]); z=z-z.mean()
        K[b]={'raw':d.b.kernel(U,V,'linear'),
              'drop':(np.zeros((len(t),len(t))),np.zeros((len(v),len(t))))}
        for i in [1,2,4]:
            B=Q[:i].T
            K[b][f'PC{i}']=d.b.kernel(U@B,V@B,'linear')
        W=np.column_stack([np.ones(len(z))/len(z),z/np.dot(z,z)*100])
        U0,V0,_=s.transform(true@W,t,v)
        K[b]['mean_slope']=d.b.kernel(U0,V0,'linear')
        p=PLSRegression(n_components=2,scale=False).fit(U,(y-prior)[t])
        K[b]['PLS2']=d.b.kernel(p.transform(U),p.transform(V),'linear')
    candidates={}
    for q in LABELS:candidates['all_'+q]={k:q for k in BANDS}
    for b in BANDS:
        for q in LABELS:
            candidates[b+'_'+q]={k:(q if k==b else 'raw') for k in BANDS}
    out={}
    for k,z in candidates.items():
        A,B=(u.copy() for u in base)
        for b,q in z.items():
            W,J=K[b][q];A+=.30*W;B+=.30*J
        nom=1.25+.3*sum(v!='drop' for v in z.values());A/=nom;B/=nom
        E,U=eigh(A,check_finite=False)
        D=1/(np.maximum(E,0)[:,None]+s.PROP_ALPHA);H=B@U
        def smooth(x):return ((H*(U.T@(x-x.mean()))[None,:])@D).T+x.mean()
        g=smooth(y[t]);r=prior[v]-smooth(prior[t])
        out[k]=(g[:,None,:]+s.PROP_RESID[None,:,None]*r[:,None,:]).reshape(-1,len(v))
    return out

def fit(Z,G,prior,seeds):
    P={}; w=Z['w'];y=Z['y']
    for seed in seeds:
        R={}
        for j,(t,v) in enumerate(d.b.split(G,5,seed)):
            si=seed+37*(j+1);I={}
            for a,b in d.b.split(G[t],3,si+1009):
                for k,Q in paths(Z,y,t[a],t[b],w,prior).items():I.setdefault(k,np.zeros((len(Q),len(t))))[:,b]=Q
            for k,U in paths(Z,y,t,v,w,prior).items():
                r=int(np.square(I[k]-y[t]).mean(1).argmin())
                R.setdefault(k,np.full(len(y),np.nan))[v]=U[r]
        for k,it in R.items():
            assert np.isfinite(it).all();P.setdefault(k,[]).append(it)
        print(seed,{k:round(d.b.r2(y,R[k]),5) for k in ['all_raw','all_PC2','all_PLS2']},flush=True)
    return {k:np.stack(z) for k,z in P.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','external','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--alternate',action='store_true')
    a=p.parse_args();d.RDLogger.DisableLog('rdApp.*')
    assert d.pe.sha(a.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    with d.threadpool_limits(1):
        Z=s.row_data(s.get_spectral(a.source));g=Z['g'];c,_=d.neighborhood(g)
        prior,_=d.tp.train_prior(d.ct.get_ext(a.external),g)
        seeds=d.ct.FRESH if not a.alternate else [int.from_bytes(hashlib.sha256(f'r11-fixed-fold-sensitivity-{i}'.encode()).digest()[:4],'big') for i in range(5)]
        result={'seeds':seeds,'method':'Measured-window compressed coordinates; not a missing-window proxy.'}
        for k,G in [('canonical',g),('chemical',c)]:
            P=fit(Z,G,prior,seeds)
            result[k]={'all_vs_measured':d.compare({'all_raw':P['all_raw'],**{k:v for k,v in P.items() if k.startswith('all_') and k!='all_raw'}},Z['y'],G),
              'isolated_vs_measured':{b:d.compare({'all_raw':P['all_raw'],**{a:v for a,v in P.items() if a.startswith(b+'_') and a!=b+'_raw'}},Z['y'],G) for b in BANDS}}
            d.dump(a.out,result)
if __name__=='__main__':main()
