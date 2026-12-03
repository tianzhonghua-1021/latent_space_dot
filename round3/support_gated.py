"""Group-honest support-dependent blending with soft extrapolation guard."""
import argparse
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'round2')]
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
import benchmark as b
import reliability
from data import load,neighborhood
from audits import old_modules,dump
import transfer_prior as tp
import confirm_transfer as ct
import weighted_fusion as wf
def domain(X,g,t,v):
    d=[]
    for k in ('full','chain','fine'):
        p,_=reliability.domain(X[k][t],X[k][v],g[t]); d.append(p)
    ar=np.array(d)
    # Median across views: one missing/poor modality alone does not change the gate.
    z=np.nanmedian(ar,axis=0)
    return expit(4.*(np.nan_to_num(z,nan=1.)-1.))
def gate(Z,y,G,V,H,prior):
    p=len(prior);start=np.tile(prior,2)
    def loss(a):
        l,h=a.reshape(2,p);pred=(1-G)*(Z@l)+G*(Z@h)
        return np.square(pred-y).mean()+.3*np.sum((l-prior)**2+(h-prior)**2)+.25*np.sum((l-h)**2)
    cons=[{'type':'eq','fun':lambda a:a[:p].sum()-1},{'type':'eq','fun':lambda a:a[p:].sum()-1}]
    r=minimize(loss,start,bounds=[(0,1)]*(2*p),constraints=cons,method='SLSQP',options={'ftol':1e-8,'maxiter':100})
    l,h=(r.x if r.success else start).reshape(2,p)
    return (1-H)*(V@l)+H*(V@h),(l,h)
def run(X,y,g,ids,w,names,mods,prior):
    P={};summary={}
    for seed in ct.FRESH:
        D={};summary[seed]=[]
        for m,(tr,te) in enumerate(b.split(g,5,seed)):
            T={};in_gate=np.zeros(len(tr));fs=seed+37*(m+1)
            for i,j in b.split(g[tr],3,fs+1009):
                v=wf.paths(X,y,g,w,names,tr[i],tr[j],mods,prior,fs)
                ii=domain(X,g,tr[i],tr[j]);in_gate[j]=ii
                for k,W in v.items():T.setdefault(k,np.zeros((len(W),len(tr))))[:,j]=W
            Q=wf.paths(X,y,g,w,names,tr,te,mods,prior,fs)
            base,_=wf.select(T,Q,y[tr],m)
            choices={k:np.argmin(np.square(V-y[tr]).mean(1)) for k,V in T.items()};names_mod=list(choices)
            A=np.column_stack([T[k][j] for k,j in choices.items()])
            V=np.column_stack([Q[k][j] for k,j in choices.items()])
            s=domain(X,g,tr,te)
            fixed=np.array([float(k=='ref') for k in choices])
            p,(wa,wb)=gate(A,y[tr],in_gate,V,s,fixed)
            base['domain_gate']=p
            # Soft extrapolation safeguard: always training-fold range with one unit margin.
            lo,hi=y[tr].min()-1,y[tr].max()+1
            base['guarded_fixed_blend']=np.clip(base['blend_0.3'],lo,hi)
            base['guarded_domain_gate']=np.clip(p,lo,hi)
            summary[seed].append({'experts':names_mod,'in_support_weights':wa,'low_support_weights':wb,
                'n_test_low_support_gate_gt_half':int(np.count_nonzero(s>.5)),
                'n_clipped_fixed':int(np.count_nonzero(base['guarded_fixed_blend']!=base['blend_0.3']))})
            for k,v in base.items():D.setdefault(k,np.zeros(len(y)))[te]=v
        P[seed]=D
    r=wf.assess(P,y,g,ids);r.pop('plot_inputs');r['fold_details']=summary
    return r
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--external',type=Path,required=True);ap.add_argument('--out',type=Path,default=Path('round3'));a=ap.parse_args()
    X,y,g,ids,w,names,_=load(a.source);mods=old_modules(a.source);cg,_=neighborhood(g)
    results={'scope':'Post-screening but outer-honest comparison; gates learned from outer training only, no test exclusions, and training-range safety guard checked as distinct arm.'}
    with threadpool_limits(1):
        prior,_=tp.train_prior(ct.get_ext(a.external),g)
        for k,h in [('canonical',g),('chemical',cg)]:
            results[k]=run(X,y,h,ids,w,names,mods,prior)
            print(k,[(m,round(v['mean_R2'],4)) for m,v in results[k]['metrics'].items() if 'gate' in m or 'guard' in m],flush=True)
    dump(a.out/'support_gated_results.json',results)
if __name__=='__main__':main()
