"""True refit and independent split calibration stress-tests of the strongest locked committee."""
from pathlib import Path
import sys,argparse
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/x) for x in ('','round2','round3')]
import numpy as np
from threadpoolctl import threadpool_limits
from audits import old_modules,dump
from data import load,neighborhood
import benchmark as b
import confirm_transfer as ct
import transfer_prior as tp
import weighted_fusion as wf
import reliability
def fit(X,y,g,w,names,mods,prior,t,v,seed):
    T={}
    for a,k in b.split(g[t],3,seed+1009):
        J=wf.paths(X,y,g,w,names,t[a],t[k],mods,prior,seed)
        for n,F in J.items():T.setdefault(n,np.zeros((len(F),len(t))))[:,k]=F
    V=wf.paths(X,y,g,w,names,t,v,mods,prior,seed)
    P,_=wf.select(T,V,y[t],0)
    return P
def calib(X,y,g,w,names,mods,prior):
    out={}; seed=ct.FRESH[0];folds=b.split(g,5,seed)
    cal={k:[] for k in ('r2_prior_fine','blend_0.3')};pred={k:np.zeros(len(y)) for k in cal}
    for i,(T,V) in enumerate(folds):
        t,c=b.split(g[T],4,1901+i)[0];t,c=T[t],T[c]
        p=fit(X,y,g,w,names,mods,prior,t,np.r_[c,V],seed+37*(i+1))
        for k in cal:
            cal[k].append((c,p[k][:len(c)]));pred[k][V]=p[k][len(c):]
    for k in cal:
        r=reliability.run(X,y,g,folds,pred[k],split_calibration=cal[k])
        out[k]={'pooled':r['pooled'],'within':r['combined']['in_domain'],'outside':r['combined']['out_of_domain'],
                'intervals':{l:{u:f[u] for u in ('coverage_whole_group_fraction','median_finite_width')} for l,f in r['interval_diagnostics'].items()}}
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--external',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('round5'));a=p.parse_args()
    X,y,g,ids,w,names,_=load(a.source);mods=old_modules(a.source);cg,_=neighborhood(g)
    i=np.argmin(y);keep=g!=g[i];out={'scope':'Do not use low-tail removal to claim primary success. Dropping the whole extreme group changes denominator; split calibration uses separate training groups and labels, not the actual same full-training-size point model.',
               'extreme_Item':ids[i],'SST_share':(y[i]-y.mean())**2/np.square(y-y.mean()).sum()}
    with threadpool_limits(1):
        prior,_=tp.train_prior(ct.get_ext(a.external),g)
        for n,h in [('canonical',g),('chemical',cg)]:
            D,_=wf.run({k:v[keep] for k,v in X.items()},y[keep],h[keep],w,names,mods,prior[keep],ct.FRESH)
            u=wf.assess(D,y[keep],h[keep],ids[keep])
            out[n+'_refit_without_extreme']=u['metrics']
            print(n,u['metrics']['blend_0.3'],flush=True)
        out['conformal_canonical_seed_981']=calib(X,y,g,w,names,mods,prior)
    dump(a.out/'round3_stress_results.json',out)
if __name__=='__main__':main()
