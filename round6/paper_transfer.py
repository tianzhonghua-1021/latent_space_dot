"""Screen Yang measurements; test a publication random intercept in training only."""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'round3'), str(ROOT / 'round2'), str(ROOT)]
import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from rdkit import RDLogger
import benchmark as b
from audits import old_modules, dump
from data import load, neighborhood
import prepare_external as pe
import transfer_prior as tp
import confirm_transfer as ct
import weighted_fusion as wf

PAPER = (0., .03, .1, .3, 1., 3.)

def get_rows(source, path):
    meta = source / '2_spec_stage1_reproduction/data/bath1709/Dataset.csv'
    audit = source / '5_latent_1a_outputs/5_latent_1a_data_space_audit.json'
    hashes = {k: pe.sha(p) for k, p in [('bath',meta),('bath_audit',audit),('yang',path)]}
    assert all(hashes[k] == pe.EXPECTED[k] for k in hashes), hashes
    bath = pe.Bath(meta,audit)
    raw = pe.measured(pd.read_csv(path))
    assert np.max(np.abs(raw.log10_CO2 - raw.log10_barrer)) < 1e-6
    rows = []
    for r in raw.itertuples(index=False):
        mol = pe.molecule(r.Smiles)
        if mol is None or bath.screen(mol,r.Name,.70):
            continue
        paper = pe.paper_id(r.Reference) if isinstance(r.Reference,str) else ''
        s = pe.key(mol)
        temp = isinstance(r.Condition,str) and bool(re.search(r'\[\s*[CFK]\s*\]',r.Condition,re.I))
        rows.append((s,paper,r.log10_barrer,temp))
    raw = pd.DataFrame(rows,columns=['smiles','paper','y','explicit_temperature'])
    pairs = raw.groupby(['smiles','paper'],as_index=False).y.median()
    agg = pairs.groupby('smiles').y.agg(['median','size','min','max'])
    span = (agg['max']-agg['min'])[agg['size']>1].to_numpy()
    stats = {'input_hashes':hashes,'retained_measurements':len(raw), 'structures':len(agg),
             'known_paper_keys':pairs.loc[pairs.paper!='','paper'].nunique(),
             'graph_paper_pairs':len(pairs), 'pairs_without_reference':int((pairs.paper=='').sum()),
             'structures_with_multiple_source_buckets':len(span),
             'multi_source_log10_spread_quantiles_10_50_90':np.quantile(span,[.1,.5,.9]),
             'explicit_temperature_rows':int(raw.explicit_temperature.sum()),
             'explicit_temperature_structures':raw[raw.explicit_temperature].smiles.nunique()}
    return pairs,agg,stats

def model(A, J, y, train_graph, train_paper, val_graph, alpha, lam):
    # Weight each structure equally, regardless of how many papers reported it.
    counts = np.bincount(train_graph)[train_graph].astype(float)
    src = (train_paper[:,None] == train_paper[None,:]) & (train_paper[:,None] != '')
    C = A[np.ix_(train_graph,train_graph)] + lam*src + alpha*np.diag(counts)
    i1, iy = solve(C,np.column_stack((np.ones(len(y)),y)),assume_a='pos').T
    intercept = iy.sum()/i1.sum()
    return intercept + J[val_graph][:,train_graph]@(iy-i1*intercept)

def training_smoothed(pairs,agg,K,D,cl,nt):
    n = len(agg)
    ix = agg.index.get_indexer(pairs.smiles)
    paper, y = pairs.paper.to_numpy(),pairs.y.to_numpy()
    spec = [(w,a,s) for w in tp.MIX for a in tp.LAM for s in PAPER]
    losses = np.zeros((len(spec),n))
    for t,v in b.split(cl,5,8802):
        local = np.full(n,-1);local[t]=np.arange(len(t))
        r = local[ix]>=0
        for i,(w,a,s) in enumerate(spec):
            A,J = tp.kern(K,D,t,v,w)
            pred = model(A,J,y[r],local[ix[r]],paper[r],np.arange(len(v)),a,s)
            losses[i,v] = (pred-agg['median'].to_numpy()[v])**2
    score = losses.mean(1)
    arms = {'row_weighted_no_paper': [i for i,z in enumerate(spec) if z[2]==0],
            'paper_intercept': [i for i,z in enumerate(spec) if z[2]>0]}
    free = int(score.argmin())
    out,info = {},{'external_selection':{}, 'structures_in_external_chemical_groups':len(set(cl)),
                   'unconstrained_best_descriptor_weight_alpha_and_paper':spec[free]}
    for name,allowed in arms.items():
        i = min(allowed,key=lambda i:score[i])
        w,a,s = spec[i]
        A,J = tp.kern(K,D,np.arange(n),np.arange(n,n+nt),w)
        out[name] = model(A,J,y,ix,paper,np.arange(nt),a,s)
        info['external_selection'][name] = {'mix_descriptor':w,'alpha':a,'paper_penalty_ratio':s,
                                  'chemical_group_cv_r2':1-score[i]/agg['median'].to_numpy().var()}
    # Not an independent choice or estimate: held-paper diagnostic after choosing
    # settings on chemistry folds. A held paper effect is never supplied at inference.
    known = np.flatnonzero(paper!='')
    sourcecv = list(b.split(paper[known],5,7233))
    resid = {name: np.full(len(pairs),np.nan) for name in arms}
    seen = np.zeros(len(pairs),bool)
    for _,v in sourcecv:
        v=known[v];r=np.ones(len(ix),bool);r[v]=False
        assert not np.intersect1d(paper[r],paper[v]).size
        t=np.unique(ix[r]);vv=np.unique(ix[v]);local=np.full(n,-1);local[t]=np.arange(len(t))
        seen[v]=np.isin(ix[v],t)
        for name,q in info['external_selection'].items():
            A,J=tp.kern(K,D,t,vv,q['mix_descriptor'])
            pred=model(A,J,y[r],local[ix[r]],paper[r],np.searchsorted(vv,ix[v]),q['alpha'],q['paper_penalty_ratio'])
            resid[name][v]=pred-y[v]
    info['held_paper_diagnostic']={}
    for label,rows in [('all',known),('unseen_structure',known[~seen[known]]),('seen_structure',known[seen[known]])]:
        info['held_paper_diagnostic'][label]={'n_pairs':len(rows),
            'row_MAE':{name:float(np.abs(err[rows]).mean()) if len(rows) else None for name,err in resid.items()}}
    return out,info

def compare(pred,y,g):
    labels=list(pred)
    E=np.square(np.stack([pred[k] for k in labels])-y)
    R=1-E.mean(2)/y.var()
    rng=np.random.default_rng(6084)
    groups=[np.flatnonzero(g==j) for j in np.unique(g)]
    boot=[]
    for _ in range(5000):
        z=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        e=E[:,:,z].mean((1,2))
        boot.append((e[0]-e)/max(y[z].var(),1e-12))
    B=np.array(boot)
    d=R.mean(1)-R[0].mean()
    lower=d-np.quantile(np.max(d[None,1:]-B[:,1:],axis=1),.95)
    return {name:{'mean_r2':R[i].mean(),'by_seed_r2':R[i],
                 'mae':np.abs(pred[name]-y).mean(),'delta_r2_from_locked':d[i],
                 'paired_fixed_OOF_delta_CI90':np.quantile(B[:,i],[.05,.95]),
                 'simultaneous_one_sided_95_lower_delta':None if i==0 else lower[i]} for i,name in enumerate(labels)}

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--yang',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    z=a.parse_args()
    RDLogger.DisableLog('rdApp.*')
    X,y,g,ids,w,names,_=load(z.source)
    mods=old_modules(z.source)
    cg,_=neighborhood(g)
    pairs,agg,stats=get_rows(z.source,z.yang)
    target=list(g)
    cl,_=neighborhood(np.asarray(agg.index),.70)
    with threadpool_limits(1):
        K,D=tp.feats([*agg.index,*target])
        n=len(agg)
        assert K[n:,:n].max()<.70
        prior,fresh=training_smoothed(pairs,agg,K,D,cl,len(g))
        locked,old=tp.train_prior((list(agg.index),agg['median'].to_numpy()),target)
        prior={'locked_round3':locked,**prior}
        out={'interpretation':'Only prior construction changes. Same Bath folds, targets, candidates and blend_0.3; no Bath outcomes in external calibration.',
             'provenance':stats,'external_prior':fresh,'locked_prior':old}
        print(stats,fresh,flush=True)
        for label,groups in [('canonical',g),('chemical',cg)]:
            result={}
            for k,p in prior.items():
                preds,_=wf.run(X,y,groups,w,names,mods,p,ct.FRESH)
                result[k]=np.stack([preds[s]['blend_0.3'] for s in ct.FRESH])
                print(label,k,np.mean([b.r2(y,j) for j in result[k]]),flush=True)
            out[label]=compare(result,y,groups)
            # Summaries and diagnostics only, not the raw Yang literature rows.
            out[label+'_prior_correlation']={k:np.corrcoef(p,locked)[0,1] for k,p in prior.items()}
    dump(z.out,out)

if __name__=='__main__':
    main()
