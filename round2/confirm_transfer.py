"""Locked-score stress tests and exploratory addition of a second, Fine-only axis."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,csv
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from rdkit import Chem
from threadpoolctl import threadpool_limits
import benchmark as b
import reliability
from audits import old_modules,dump
from data import load,neighborhood
from extension import evaluate
import transfer_prior as tp
import residual_axes as ra
FRESH=[981,2761,6577,12031,84421]
FINE_S=[0.,.25,.5]
def get_ext(p):
    rows=list(csv.DictReader(p.open(encoding='utf-8-sig')))
    return [r['smiles'] for r in rows],np.array([float(r['log10_barrer']) for r in rows])
def cap(s):
    a=Chem.RWMol(Chem.MolFromSmiles(s));C=[v.GetIdx() for v in a.GetAtoms() if v.GetAtomicNum()==0]
    for i in reversed(C):a.RemoveAtom(i)
    m=a.GetMol();Chem.SanitizeMol(m);m=Chem.RemoveHs(m)
    return Chem.MolToSmiles(m,isomericSmiles=False)
def calc(X,y,g,w,t,v,mods,prior,seed,with_fine):
    bp,ex=tp.base_components(mods,X,y,w,t,v,prior)
    fine=np.zeros(len(v))
    if with_fine:
        bp2,p,_=ra.candidate_paths(X,{'fine':X['fine']},y,g,w,t,v,mods,seed)
        if np.max(abs(bp2-bp))>1e-6:raise ValueError('Base mismatch')
        fine=p['fine'][:,2]
    scales=np.array(tp.SCALES);fs=np.array(FINE_S if with_fine else [0.])
    return bp[None,None,:]+scales[:,None,None]*ex[None,None,:]+fs[None,:,None]*fine[None,None,:]
def fit(X,y,g,w,t,v,mods,prior,seed,with_fine=False):
    n=len(t);cc=len(FINE_S) if with_fine else 1
    errs=np.zeros((len(tp.SCALES),cc,n))
    for i,j in b.split(g[t],3,seed+1009):
        p=calc(X,y,g,w,t[i],t[j],mods,prior,seed,with_fine)
        errs[:,:,j]=np.square(p-y[t[j]])
    losses=errs.mean(2);i=np.argmin(losses[:,0]);j,k=np.unravel_index(np.argmin(losses),losses.shape)
    p=calc(X,y,g,w,t,v,mods,prior,seed,with_fine)
    out={'legacy_A':p[0,0],'select_prior':p[i,0]}
    if with_fine:out['select_prior_fine']=p[j,k]
    return out,{'prior_weight':tp.SCALES[i],'joint_prior_weight':tp.SCALES[j],'joint_fine_weight':FINE_S[k] if with_fine else 0.}
def run(X,y,g,w,mods,prior,seeds=FRESH,with_fine=False):
    D={};M={};stats={};mat={}
    for seed in seeds:
        fold=b.split(g,5,seed); O={}; records=[]
        for k,(t,v) in enumerate(fold):
            p,r=fit(X,y,g,w,t,v,mods,prior,seed+37*(k+1),with_fine)
            for label,x in p.items(): O.setdefault(label,np.zeros(len(y)))[v]=x
            records.append(r)
        D[seed]=O;M[seed]=records
    return {'metrics':evaluate(D,y,g),'choices':M},D
def joint_bounds(D,y,bgroup):
    # A single bootstrap of Morgan-cluster IDs shared by the two split designs.
    # This preserves paired errors and tests a candidate in both designs at once.
    groups=[np.flatnonzero(bgroup==k) for k in np.unique(bgroup)]
    rng=np.random.default_rng(233001)
    spec=[(s,u,v) for u,v in [('select_prior','legacy_A'),('select_prior_fine','select_prior')]
          for s in ('canonical','chemical_blocks')]
    err=np.array([np.mean([np.square(p[v]-y)-np.square(p[u]-y) for p in D[s].values()],axis=0)
                  for s,u,v in spec])
    delta=err.mean(1)/y.var()
    reps=np.empty((6000,len(spec)))
    for i in range(len(reps)):
        ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
        reps[i]=err[:,ix].mean(1)/max(y[ix].var(),1e-12)
    out={}
    for start,key in [(0,'frozen_Yang_prior_vs_legacy'),(2,'exploratory_fine_axis_after_Yang')]:
        ids=[start,start+1];offset=np.quantile(np.max(delta[ids]-reps[:,ids],axis=1),.90)
        out[key]={'Morgan_bootstrap_groups':len(groups),'simultaneous_confidence':.90,
                  'results':{spec[i][0]:{'delta_R2':delta[i],
                            'pointwise_CI90':np.quantile(reps[:,i],[.05,.95]),
                            'simultaneous_90_lower':delta[i]-offset} for i in ids}}
    return out
def cuts(X,y,g,w,mods,prior):
    P={};cal={k:[] for k in ['legacy_A','select_prior']}; outer=b.split(g,5,FRESH[0])
    for ix,(tr,te) in enumerate(outer):
        i,j=b.split(g[tr],4,300+ix)[0];t,c=tr[i],tr[j]
        p,_=fit(X,y,g,w,t,np.r_[c,te],mods,prior,1058+ix)
        for label,x in p.items():
            P.setdefault(label,np.zeros(len(y)))[te]=x[len(c):];cal[label].append((c,x[:len(c)]))
    output={}
    for k,v in P.items():
        a=reliability.run(X,y,g,outer,v,split_calibration=cal[k])
        output[k]={'pooled':a['pooled'],'within_support':a['combined']['in_domain'],'low_support':a['combined']['out_of_domain'],
                   'intervals':{l:{q:z[q] for q in ['coverage_whole_group_fraction','median_finite_width']} for l,z in a['interval_diagnostics'].items()}}
    return output
def family(X,y,g,w,mods,prior,meta):
    out={}
    for label,n in Counter(meta).items():
        if n<5 or label=='Other':continue
        v=np.flatnonzero(meta==label);t=np.flatnonzero(~np.isin(g,g[v]))
        P,sel=fit(X,y,g,w,t,v,mods,prior,70912)
        out[label]={'n_items':len(v),'tuned_prior_weight':sel['prior_weight'],
                    'results':{k:{'R2':b.r2(y[v],p),'MAE':np.mean(np.abs(p-y[v]))} for k,p in P.items()}}
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--external',type=Path,required=True);p.add_argument('--external_combined',type=Path,required=True);p.add_argument('--external_strict',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('round2'));a=p.parse_args()
    X,y,g,ids,w,names,_=load(a.source);mods=old_modules(a.source);cg,_=neighborhood(g)
    from source_checks import audit
    _,f=audit(a.source,X,y,g,ids)
    base=get_ext(a.external);cp=[cap(s) for s in g]
    ans={'scope':'Same Bath cohort, fixed new split seeds are not independent samples; all validation claims are internal, paired conditional 90% intervals.',
         'seeds':FRESH}
    with threadpool_limits(1):
        prior,d=tp.train_prior(base,g);ans['yang_pretrain']=d; predictions={}
        for label,h in [('canonical',g),('chemical_blocks',cg)]:
            ans[label],predictions[label]=run(X,y,h,w,mods,prior,with_fine=True)
            print(label,ans[label]['metrics'],flush=True)
        ans['joint_paired_intervals']=joint_bounds(predictions,y,cg)
        i=np.argmin(y);j=g!=g[i]
        ans['without_extreme_group_true_refit'],_=run({k:v[j] for k,v in X.items()},y[j],g[j],w,mods,prior[j])
        ans['named_families']=family(X,y,g,w,mods,prior,f)
        ans['separate_group_calibration_seed981']=cuts(X,y,g,w,mods,prior)
        for label,x in [('combined_capped',a.external_combined),('combined_capped_strict_lt0p60',a.external_strict)]:
            c,d=tp.train_prior(get_ext(x),cp);ans[label]={'pretrain':d,'rank_correlation_with_uncapped_yang_in_Bath':spearmanr(prior,c).statistic}
            if label.endswith('lt0p60') and d['target_nearest_external_Tanimoto_min_median_max'][-1]>=.60:raise ValueError('stricter filter violated')
            for s,h in [('canonical',g),('chemical_blocks',cg)]:
                ans[label][s],_=run(X,y,h,w,mods,c)
            print(label,ans[label]['canonical']['metrics'],ans[label]['chemical_blocks']['metrics'],flush=True)
    dump(a.out/'transfer_followup_results.json',ans)
if __name__=='__main__':main()
