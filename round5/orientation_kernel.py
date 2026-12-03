"""Can a paired, polarity-invariant spectral similarity boost the locked Round 3 model?"""
import sys,argparse,json
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/x) for x in ('','round2','round3')]
import numpy as np
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits
from audits import old_modules,dump
from data import load,neighborhood
import benchmark as b
import transfer_prior as tp
import confirm_transfer as ct
import transport_geometry as tg
def normalized(A):
    Z=A-A.mean(1,keepdims=True)
    return Z/np.maximum(np.linalg.norm(Z,axis=1,keepdims=True),1e-9)
def make(X,w):
    raw=X['full']; keep=(w>=700)&(w<=3900);z=raw[:,keep]
    if not np.isfinite(z).all():raise ValueError('full spectrum contains missing')
    # Savitzky–Golay derivatives are purely per Item; no target or cohort scaling here.
    D=savgol_filter(z,window_length=11,polyorder=2,deriv=1,axis=1)
    A=normalized(z);B=normalized(D);C=np.abs(B);C=normalized(C)
    return {'shape_sign_invariant':np.square(A@A.T),'derivative_sign_invariant':np.square(B@B.T),
            'absolute_derivative':C@C.T, 'signed_shape_control':A@A.T,'signed_derivative_control':B@B.T}
def matrix(Q,t,v,k):
    A=Q[k][np.ix_(t,t)];B=Q[k][np.ix_(v,t)];m=A.mean(0);z=m.mean()
    A=A-A.mean(1)[:,None]-m[None,:]+z;B=B-B.mean(1)[:,None]-m[None,:]+z;s=max(A.trace()/len(t),1e-9)
    return A/s,B/s
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--external',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('round5'));a=p.parse_args()
    X,y,g,ids,w,names,_=load(a.source);mods=old_modules(a.source);cg,_=neighborhood(g)
    base=json.loads((Path(__file__).resolve().parents[1]/'round3/weighted_fusion_results.json').read_text())
    G=make(X,w);out={'interpretation':'Paired exploratory test. Kernels include a degree-2 polynomial of normalized dot products (the convergence of signs is designed into the kernel). This does not imply the source actually mixed transmission and absorbance modes. Signed controls share windows and cross-validation.'}
    branches=[('polarity_invariant',['shape_sign_invariant','derivative_sign_invariant','absolute_derivative']),('signed_control',['signed_shape_control','signed_derivative_control'])]
    with threadpool_limits(1):
        p,_=tp.train_prior(ct.get_ext(a.external),g)
        for n,h in [('canonical',g),('chemical',cg)]:
            P,S=tg.run(G,X,y,h,w,names,mods,p,ct.FRESH,branches,matrix)
            R=tg.stats(P,y,h)
            assert np.allclose(R['r3_locked']['seed_R2'],base[n]['metrics']['blend_0.3']['by_seed'],atol=1e-10)
            out[n]={'metrics':R,'choices':S}
            print(n,{k:round(v['R2_mean'],5) for k,v in R.items()},flush=True)
    dump(a.out/'orientation_kernel_results.json',out)
if __name__=='__main__':main()
