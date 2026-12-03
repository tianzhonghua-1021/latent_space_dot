"""Retest the three-window interaction against pair-only and reduced-chemistry products on fixed alternate folds."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from fine_features import data,d,PRIMARY,FEATURES,FAMILIES
import fine_case as c
from replicate_kernels import normalized

PRODUCT={**{f'pair_without_{x}':[k for k in PRIMARY if k!=x] for x in PRIMARY},'three_product':PRIMARY}
ARMS=[*PRODUCT,'three_strength_product','three_shape_product','three_baseline_product']
P={key:[('fullW',1),('chain35',.15),(key,.28)] for key in ARMS}
def augment(base,G,X,y,w,prior,F,V):
    old=c.aug(base,X,y,w,prior,G,F,V)
    def grab(X,y,t,v,w,names):
        K=old(X,y,t,v,w,names)
        for k,windows in PRODUCT.items():
            K[k]=normalized(*[np.prod([K['window_RBF_'+r][i] for r in windows],axis=0) for i in range(2)])
        for k in ['strength','shape','baseline']:
            cols=[FEATURES.index(a) for a in FAMILIES[k]]
            h=[d.b.kernel(*d.b.transform(F[z][:,cols],t,v,mincov=.55)[:2],1) for z in PRIMARY]
            K['three_'+k+'_product']=normalized(*[np.prod([q[i] for q in h],axis=0) for i in range(2)])
        return K
    return grab

def run(X,y,G,w,names,F,V,prior,mods,seeds):
    O={'R11':[],**{k:[] for k in ARMS}}
    old=d.b.batch
    try:
        d.b.batch=augment(old,G,X,y,w,prior,F,V)
        for seed in seeds:
            R={k:np.full(len(y),np.nan) for k in O}
            for j,(t,v) in enumerate(d.b.split(G,5,seed)):
                s=seed+37*(j+1);T={}
                d.wf.PRESETS=d.OLD|{'axis_plus_tail':c.R11}|P
                for a,b in d.b.split(G[t],3,s+1009):
                    Q=d.wf.paths(X,y,G,w,names,t[a],t[b],mods,prior,s)
                    for k,W in Q.items():T.setdefault(k,np.zeros((len(W),len(t))))[:,b]=W
                Q=d.wf.paths(X,y,G,w,names,t,v,mods,prior,s)
                for k in O:
                    d.wf.PRESETS=d.OLD|{'axis_plus_tail':c.R11}|({} if k=='R11' else {k:P[k]})
                    J=['ref',*d.wf.PRESETS]
                    Z,_=d.wf.select({a:T[a] for a in J},{a:Q[a] for a in J},y[t],j)
                    R[k][v]=Z['blend_0.3']
            for a in O: O[a].append(R[a])
            print(seed,d.b.r2(y,R['three_product']),flush=True)
    finally:
        d.b.batch=old;d.wf.PRESETS=d.OLD
    return {k:np.stack(V) for k,V in O.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','external','out']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--original',action='store_true')
    a=p.parse_args();d.RDLogger.DisableLog('rdApp.*')
    assert d.pe.sha(a.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    dump='fixed_final' if a.original else 'alternate'
    R=json.loads((d.ROOT/'round11_latent_directions'/f'{dump}.json').read_text()); seeds=R['seed_order']
    with d.threadpool_limits(1):
        X,y,g,ids,w,names,F,V,diag=data(a.source);C,_=d.neighborhood(g)
        prior,_=d.tp.train_prior(d.ct.get_ext(a.external),g);mods=d.old_modules(a.source)
        out={'schedule':dump,'seeds':seeds}
        for k,G in [('canonical',g),('chemical',C)]:
            O=run(X,y,G,w,names,F,V,prior,mods,seeds)
            assert np.allclose([d.b.r2(y,P) for P in O['R11']],R[k]['arms']['axis_plus_tail']['by_seed_r2'],atol=1e-8)
            out[k]=d.compare(O,y,G)
            d.dump(a.out,out)
if __name__=='__main__':main()
