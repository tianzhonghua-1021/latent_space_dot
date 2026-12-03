"""Train-only measured external gas tasks, including CO2-vs-CH4 differential score."""
from pathlib import Path
import sys,argparse
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'round2'),str(Path(__file__).resolve().parents[1]/'round3')]
import numpy as np,pandas as pd
from collections import defaultdict
from scipy.linalg import solve
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import benchmark as b
from data import load,neighborhood
from audits import old_modules,dump
import transfer_prior as tp
import confirm_transfer as ct
from prepare_external import Bath, molecule,capped,key
from rdkit import rdBase
from extension import evaluate
def train_tasks(table,source,groups,cutoff=.7):
    filt=Bath(source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv',
              source/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json')
    d=pd.read_csv(table)
    props=['p_exp_'+x for x in ('H2','He','O2','N2','CH4','CO2')]
    wanted=d[d.property.isin(props)].copy()
    index={}; rows={p:defaultdict(list) for p in props};skip=defaultdict(int)
    for r in wanted.itertuples(index=False):
        if not np.isfinite(r.value) or not np.isfinite(r.unscaled_value) or r.unscaled_value<=0:continue
        if abs(r.value-np.log10(r.unscaled_value))>1e-6:raise ValueError('unit mismatch')
        if r.p_csmiles not in index:
            with rdBase.BlockLogs():
                m=molecule(r.p_csmiles)
                if m is None:m=molecule(r.smiles_string)
                c=capped(m) if m is not None else None
            if m is None or c is None:index[r.p_csmiles]=None
            elif filt.screen(m,'',cutoff) or filt.screen(c,'',cutoff,cap=True):index[r.p_csmiles]=None
            else:index[r.p_csmiles]=key(m)
        if (s:=index[r.p_csmiles]) is not None:rows[r.property][s].append(r.value+10)
        else:skip[r.property]+=1
    series=lambda p:{x:float(np.median(y)) for x,y in rows[p].items()}
    M={p:series(p) for p in props}
    overlap=sorted(set(M['p_exp_CO2'])&set(M['p_exp_CH4']))
    M['CO2_minus_CH4']={s:M['p_exp_CO2'][s]-M['p_exp_CH4'][s] for s in overlap}
    axes={};audit={}
    for k,t in M.items():
        if len(t)<20:continue
        P,stat=tp.train_prior((list(t),np.array(list(t.values()))),groups)
        axes[k]=P; audit[k]=stat
    keep=[k for k in props[:5] if k in axes]
    V=np.column_stack([(axes[k]-np.mean(list(M[k].values())))/max(np.std(list(M[k].values())),1e-8) for k in keep])
    # Auxiliary-head normalization uses external labels only, not Bath features or labels.
    axes['shared_gas_transport']=V.mean(1)
    return axes,audit,dict(skip)
def kernel_fit(mod,X,y,w,t,v,prior):
    a,f,c,h=mod
    ks=h.build(a,f,c,{'FTIR':X['full'],'Chain':X['chain']},w,t,v)[0]['Model A']
    b,_,_,operator=h.fit(ks,y[t],h.MODELS['Model A'][1])
    return b,prior[v,:]-operator@prior[t,:]
def grid(mod,X,y,w,t,v,axes):
    q,A=kernel_fit(mod,X,y,w,t,v,axes)
    return q,A
def run(X,y,groups,w,mods,prior,added):
    seeds=ct.FRESH; out={};choices={}
    # Freeze small coefficients. Jointly choose the Yang contribution and an auxiliary scale in outer-train only.
    W=np.array(tp.SCALES);L=np.array([-.5,-.25,0,.25,.5,1.]); names=list(added)
    allcols=np.c_[prior,*added.values()]
    for seed in seeds:
        D={'legacy_A':np.zeros(len(y)),'Yang':np.zeros(len(y)),'selector':np.zeros(len(y))}
        D.update({n:np.zeros(len(y)) for n in names}); choices[seed]=[]
        for f,(t,v) in enumerate(b.split(groups,5,seed)):
            P=np.zeros((len(t),len(names),len(W),len(L)))
            for i,j in b.split(groups[t],3,seed+37*(f+1)+1009):
                zp,z=grid(mods,X,y,w,t[i],t[j],allcols)
                P[j,:,:,:]=zp[:,None,None,None]+z[:,0,None,None,None]*W[None,None,:,None]+z[:,1:,None,None]*L[None,None,None,:]
            loss=np.square(P-y[t,None,None,None]).mean(0);idx0=np.argmin(loss[0,:,list(L).index(0)])
            q,T=grid(mods,X,y,w,t,v,allcols);D['legacy_A'][v]=q;D['Yang'][v]=q+T[:,0]*W[idx0]
            for k,n in enumerate(names):
                i,j=np.unravel_index(np.argmin(loss[k]),loss[k].shape)
                D[n][v]=q+W[i]*T[:,0]+L[j]*T[:,k+1]
            k,i,j=np.unravel_index(np.argmin(loss),loss.shape);D['selector'][v]=D[names[k]][v]
            choices[seed].append(dict(axis=names[k],prior_weight=W[i],aux_weight=L[j]))
        out[seed]=D
    return evaluate(out,y,groups),choices
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--external',type=Path,required=True);p.add_argument('--polyverse',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('round4'));a=p.parse_args()
    X,y,g,ids,w,names,_=load(a.source);mods=old_modules(a.source);cg,_=neighborhood(g);R={}
    with threadpool_limits(1):
        aug,au,skip=train_tasks(a.polyverse,a.source,g,.7);p0,q=tp.train_prior(ct.get_ext(a.external),g)
        new={k:v for k,v in aug.items() if k!='p_exp_CO2'}
        R={'scoping':'No measured cross-gas labels used at Bath prediction time; measured PolyVERSE outcomes reside exclusively in fixed external training pools, screened against Bath by proxy graph. Internal development only. Shared-axis normalization uses only the external training-label means and scales.', 'pretrain':au,'external_excluded':skip,'external_direction_spearman':{k:spearmanr(v,p0).statistic for k,v in new.items()}}
        for k,h in [('canonical',g),('chemical',cg)]:
            z,r=run(X,y,h,w,mods,p0,new);R[k]={'metrics':z,'selection':r}
            print(k,{m:round(v['mean_R2'],4) for m,v in z.items()},flush=True)
    dump(a.out/'external_gas_results.json',R)
if __name__=='__main__':main()
