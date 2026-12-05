"""Held-out spectra reconstruction, kept separate from Tg prediction."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from rdkit import Chem
from threadpoolctl import threadpool_limits
from run_atlas import data, HERE

def truemask(A,t,v):
    keep=np.isfinite(A[t]).mean(0)>=.75
    M=A[t][:,keep]; V=A[v][:,keep]
    mu=np.nanmean(M,axis=0);sd=np.maximum(np.nanstd(M,axis=0),1e-7)
    T=(M-mu)/sd;Q=(V-mu)/sd
    return np.where(np.isfinite(T),T,0),Q

def eigpaths(K,J,Y,A):
    p,U=np.linalg.eigh(K)
    return np.einsum('vi,ai,ip->avp',J@U,1/(np.maximum(p,0)[None,:]+A[:,None]),U.T@Y,optimize=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',type=Path,default=HERE/'.local')
    p.add_argument('--bath-package',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'results'/'spectral_backmapping.json')
    a=p.parse_args()
    sys.path.insert(0,str(a.bath_package.resolve()/'_atlas_core'))
    import benchmark as b
    from data import neighborhood
    X,y,g,i,s,w,N,df=data(a.features,'bath714')
    G,_=neighborhood(g)
    ks=('rdkit','polymer','chain','rdkit+polymer','rdkit+polymer+chain')
    alpha=np.array([.01,.1,1,10.])
    def fold(t,v):
        T,V=truemask(X['full'],t,v)
        Z={k:b.kernel(*b.transform(X[k],t,v)[:2],kind=1) for k in ('rdkit','polymer','chain')}
        M={}
        for key in ks:
            items=key.split('+');K,J=(np.mean([Z[k][ix] for k in items],axis=0) for ix in (0,1))
            M[key]=eigpaths(K,J,T,alpha)
        return V,M
    out={}
    with threadpool_limits(1):
        for tag,groups in [('chemistry',G),('source',s)]:
            res={k:[] for k in ks}
            for seed in (40,42,123,2025,2026):
                ls={k:np.zeros(len(y)) for k in ks};den=np.zeros(len(y))
                for idx,(t,v) in enumerate(b.split(groups,5,seed)):
                    inn={k:np.zeros(len(alpha)) for k in ks}
                    for l,h in b.split(groups[t],3,seed+37*idx+1009):
                        obs,paths=fold(t[l],t[h])
                        for k in ks:inn[k]+=np.nansum((paths[k]-obs)**2,(1,2))
                    obs,paths=fold(t,v)
                    den[v]=np.nansum(obs**2,axis=1)
                    for k in ks:ls[k][v]=np.nansum((paths[k][np.argmin(inn[k])]-obs)**2,axis=1)
                for k in ks:res[k].append((ls[k],den.copy()))
            _,inc=np.unique(groups,return_inverse=True)
            G0=inc.max()+1
            W=np.random.default_rng(399001).multinomial(G0,np.full(G0,1/G0),2000)
            C=lambda f:np.bincount(inc,weights=f,minlength=G0)
            final={}
            for k,v in res.items():
                L,B=np.stack(v).mean(0)
                boot=1-(W@C(L))/np.maximum(W@C(B),1e-10)
                final[k]=dict(Q2=float(1-L.sum()/B.sum()),CI95=np.quantile(boot,[.025,.975]).tolist(),
                    seed_Q2=[float(1-z.sum()/b.sum()) for z,b in v])
            out[tag]=dict(n=len(y),groups=int(G0),metrics=final)
    ans=dict(question='Does calculated structure recover measured FTIR on held-out materials? Tg is not used in this experiment.',
        target='source-raw measured absorbance at observed Bath-grid positions, standardized using training only',
        method='5×5 group CV, inner 3-group tuning; RBF KernelRidge multi-output, comparator training spectral mean; no error assigned to unmeasured wavenumbers.',
        tests=out)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(ans,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
