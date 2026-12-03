"""Matched additions and shared/private latent Fine FTIR decomposition on locked R11."""
import argparse
import json
from pathlib import Path
import numpy as np
from fine_features import data,d,FEATURES,FAMILIES,BANDS,PRIMARY
import fixed_directions as f
from replicate_kernels import normalized

OLD=d.OLD.copy()
R11=f.SET['axis_plus_tail']
SELECTED=[(key,j) for key in PRIMARY for j in FEATURES]
FAM=['three_'+k for k in FAMILIES]
WINDOW=['all_'+k for k in PRIMARY]
OMIT=['minus_'+k for k in PRIMARY]
DECOMP=['shared_structure','private_structure','shared_outside','private_outside']
CONTROLS=['mask_only','spread_only','three_all','parent_carbonyl','three_interaction','private_plus_shared']
SINGLE=['one_'+k+'_'+j for k,j in SELECTED]
EXTRAS=FAM+WINDOW+OMIT+DECOMP+CONTROLS+SINGLE
KEYS={k:[('fullW',1),('chain35',.15),(k,.28)] for k in EXTRAS}
KEYS['joint_R11_Fine']=R11+[('three_all',.14)]
KEYS['joint_R11_private']=R11+[('private_structure',.14)]
KEYS['joint_R11_parent']=R11+[('parent_carbonyl',.14)]

def indices(names):return [FEATURES.index(k) for k in names]

def aug(original,X,y,w,prior,G,fine,spread):
    ref=f.restore(original,prior,G)
    bandmask=np.logical_or.reduce([(w>=BANDS[k][0]-27)&(w<=BANDS[k][1]+27) for k in PRIMARY])
    raw=np.hstack([fine[k] for k in PRIMARY])
    masks=np.isfinite(raw).astype(float)
    def use(X,y,t,v,w,names):
        B=ref(X,y,t,v,w,names)
        def block(M,mincov=.55):
            return d.b.transform(M,t,v,mincov=mincov)[:2]
        def put(k,M,kind='linear',mincov=.55):
            T,V=block(M,mincov);B[k]=d.b.kernel(T,V,kind)
        put('three_all',raw)
        for k in FAMILIES:
            put('three_'+k,np.hstack([fine[b][:,indices(FAMILIES[k])] for b in PRIMARY]))
        for k in PRIMARY:
            put('all_'+k,fine[k])
            put('minus_'+k,np.hstack([fine[j] for j in PRIMARY if j!=k]))
            for a in FEATURES:put('one_'+k+'_'+a,fine[k][:,[FEATURES.index(a)]])
        put('parent_carbonyl',fine['parent_CO'])
        put('mask_only',masks)
        put('spread_only',np.hstack([spread[k] for k in PRIMARY]))
        for key in PRIMARY:put('window_RBF_'+key,fine[key],1)
        B['three_interaction']=normalized(*[np.prod(np.stack([B['window_RBF_'+key][j] for key in PRIMARY]),axis=0) for j in range(2)])
        T,V=block(raw)
        views=d.cached_views(X,t,v)
        H,J=views['structure']; A,C=d.b.kernel(H,J,1)
        F,W=block(X['full'][:,~bandmask]); Q,Z=d.b.kernel(F,W,1)
        for tag,K,L in [('structure',A,C),('outside',Q,Z)]:
            U,W=d.fit_held_training_groups(K,L,T,.55,G[t])
            B['shared_'+tag]=d.b.kernel(U,W,'linear')
            B['private_'+tag]=d.b.kernel(T-U,V-W,'linear')
        B['private_plus_shared']=tuple(.5*(a+b) for a,b in zip(B['shared_structure'],B['private_structure']))
        return B
    return use

def rank_addition(inputs,keys,y):
    score=[np.min(np.square(inputs[k]-y).mean(1)) for k in keys]
    return keys[int(np.argmin(score))]

def run(X,y,G,w,names,F,V,prior,mods):
    orig=d.b.batch
    arms=['R3','R11',*EXTRAS,'joint_R11_Fine','joint_R11_private','joint_R11_parent','adaptive_family','adaptive_single']
    pred={k:[] for k in arms}; choice={'adaptive_family':{},'adaptive_single':{}}
    try:
        d.b.batch=aug(orig,X,y,w,prior,G,F,V)
        for seed in d.ct.FRESH:
            o={k:np.full(len(y),np.nan) for k in arms}
            for j,(t,v) in enumerate(d.b.split(G,5,seed)):
                c=seed+37*(j+1); T={}
                d.wf.PRESETS=OLD|{'axis_plus_tail':R11}|KEYS
                for a,b in d.b.split(G[t],3,c+1009):
                    q=d.wf.paths(X,y,G,w,names,t[a],t[b],mods,prior,c)
                    for k,A in q.items():T.setdefault(k,np.zeros((len(A),len(t))))[:,b]=A
                Q=d.wf.paths(X,y,G,w,names,t,v,mods,prior,c)
                sel={'adaptive_family':rank_addition(T,FAM+WINDOW,y[t]),
                     'adaptive_single':rank_addition(T,SINGLE,y[t])}
                for k,q in sel.items():choice[k][q]=choice[k].get(q,0)+1
                for k in arms:
                    K=OLD.copy()
                    if k=='R11' or k in EXTRAS or k in sel:K['axis_plus_tail']=R11
                    if k in KEYS:K[k]=KEYS[k]
                    if k in sel:K[sel[k]]=KEYS[sel[k]]
                    d.wf.PRESETS=K
                    keys=['ref',*K]
                    ans,_=d.wf.select({a:T[a] for a in keys},{a:Q[a] for a in keys},y[t],j)
                    o[k][v]=ans['blend_0.3']
            for k in arms:
                assert np.isfinite(o[k]).all()
                pred[k].append(o[k])
            print(seed,{k:round(d.b.r2(y,o[k]),5) for k in ('R11','three_all','adaptive_single','private_structure')},flush=True)
    finally:
        d.b.batch=orig;d.wf.PRESETS=OLD
    return {k:np.stack(x) for k,x in pred.items()},choice

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','external','out'):p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();d.RDLogger.DisableLog('rdApp.*')
    assert d.pe.sha(a.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    r3=json.loads((d.ROOT/'round3/weighted_fusion_results.json').read_text())
    r11=json.loads((d.ROOT/'round11_latent_directions/fixed_final.json').read_text())
    with d.threadpool_limits(1):
        X,y,g,ids,w,names,F,V,diag=data(a.source);C,_=d.neighborhood(g)
        prior,_=d.tp.train_prior(d.ct.get_ext(a.external),g);mods=d.old_modules(a.source)
        out={'stage':'R11 matched additions, whole fixed cohort','features':FAMILIES,'bands':BANDS,'seeds':d.ct.FRESH,'qc':diag}
        for k,G in [('canonical',g),('chemical',C)]:
            P,C0=run(X,y,G,w,names,F,V,prior,mods)
            assert np.allclose(P['R3'],r3[k]['plot_inputs']['prediction_by_seed']['blend_0.3'],atol=1e-8,rtol=1e-8)
            assert np.allclose([d.b.r2(y,q) for q in P['R11']],r11[k]['arms']['axis_plus_tail']['by_seed_r2'],atol=1e-8,rtol=1e-8)
            order=['R11','R3']+list(x for x in P if x not in ['R3','R11'])
            out[k]={'vs_R11':d.compare({x:P[x] for x in order},y,G),'chosen':C0,
                    'increment_given_other_Fine_windows':{a:d.compare({'minus_'+a:P['minus_'+a],'three_all':P['three_all']},y,G)['three_all'] for a in PRIMARY},
                    'private_vs_shared':{b:d.compare({'shared_'+b:P['shared_'+b],'private_'+b:P['private_'+b]},y,G)['private_'+b] for b in ['structure','outside']}}
            d.dump(a.out,out)
if __name__=='__main__':main()
