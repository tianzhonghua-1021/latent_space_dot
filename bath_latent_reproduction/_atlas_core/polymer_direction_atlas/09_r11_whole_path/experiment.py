from _atlas_core.runner import reference_path
"""All-path R11 group refits; zeroing is done before any preprocessing or kernel."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location("atlas03", HERE.parent/"03_feature_backmapping"/"experiment.py")
u=importlib.util.module_from_spec(spec); spec.loader.exec_module(u)
a,d,b,f,wf=u.a,u.d,u.b,u.a.f,u.a.wf

ARMS=("R11","no_fine","no_fine_1500","no_chain","triangles_only","betti_only",
      "chain_masks_only","no_fine_no_chain")
PRIMARY=(("no_fine","R11"),("no_fine_1500","R11"),("no_chain","R11"),
         ("triangles_only","no_chain"),("triangles_only","R11"),("triangles_only","betti_only"))
def make_views(X,names):
    band = np.array([s.startswith('1500-1800 ') for s in names['fine']])
    triangle=np.array([s.startswith(('N3_','N5_')) and 'Contact triangles' in u.tags('Chain',s) for s in names['chain']])
    betti=np.array([s.startswith(('N3_','N5_')) and 'Betti' in u.tags('Chain',s) for s in names['chain']])
    assert band.any() and triangle.sum()==betti.sum()==40 and not (triangle & betti).any(), (band.sum(),triangle.sum(),betti.sum())
    drop=lambda M, mask:np.where(mask[None,:],0,M)
    cf=X['chain']; ff=X['fine']
    return dict(R11=X, no_fine=X|{'fine':np.zeros_like(ff)}, 
        no_fine_1500=X|{'fine':drop(ff,band)}, no_chain=X|{'chain':np.zeros_like(cf)},
        triangles_only=X|{'chain':drop(cf,~triangle)}, betti_only=X|{'chain':drop(cf,~betti)},
        chain_masks_only=X|{'chain':np.where(np.isfinite(cf),0,np.nan)},
        no_fine_no_chain=X|{'fine':np.zeros_like(ff),'chain':np.zeros_like(cf)})

def replay(X,y,G,w,names,mods,prior,seeds,arms):
    allp={k:[] for k in arms}
    base=b.batch; presets=wf.PRESETS
    try:
        wf.PRESETS=d.OLD|{'axis_plus_tail':f.SET['axis_plus_tail']}
        b.batch=f.restore(base,prior,G)
        for seed in seeds:
            out={k:np.full(y.shape,np.nan) for k in arms}
            for j,(t,v) in enumerate(b.split(G,5,seed)):
                s=seed+37*(j+1)
                folds=list(b.split(G[t],3,s+1009))
                for key,V in arms.items():
                    T={}
                    for l,h in folds:
                        for k,M in wf.paths(V,y,G,w,names,t[l],t[h],mods,prior,s).items():
                            T.setdefault(k,np.empty((len(M),len(t))))[:,h]=M
                    pred,_=wf.select(T,wf.paths(V,y,G,w,names,t,v,mods,prior,s),y[t],j)
                    out[key][v]=pred['blend_0.3']
            for k,p in out.items():
                assert np.isfinite(p).all()
                allp[k].append(p)
            print(seed, {k:round(b.r2(y,p),5) for k,p in out.items()}, flush=True)
    finally:
        b.batch=base;wf.PRESETS=presets
    return {k:np.stack(v) for k,v in allp.items()}

def summarize(P,y,G):
    _, ix=np.unique(G,return_inverse=True)
    n=ix.max()+1; err={k:(p-y)**2 for k,p in P.items()}
    W=np.random.default_rng(64923).multinomial(n,np.full(n,1/n),2000)
    C=lambda x:np.bincount(ix,weights=x,minlength=n)
    var=W@C(y*y)-(W@C(y))**2/(W@C(np.ones(len(y))))
    B={k:1-(W@C(e.mean(0)))/np.maximum(var,1e-10) for k,e in err.items()}
    main={k: {'r2':1-e.mean()/y.var(),
        'r2_seed':1-e.mean(1)/y.var(),'mae':np.abs(P[k]-y).mean(),
        'r2_ci95':np.quantile(B[k],[.025,.975])} for k,e in err.items()}
    pairs = [j for j in PRIMARY if all(k in P for k in j)]
    pairs += [j for j in [('chain_masks_only','no_chain'),('no_fine_no_chain','R11')] if all(k in P for k in j)]
    boot=np.column_stack([B[a]-B[b0] for a,b0 in pairs])
    obs=np.array([main[a]['r2']-main[b0]['r2'] for a,b0 in pairs])
    q=np.quantile(np.abs(boot[:,:min(len(PRIMARY),len(pairs))]-obs[None,:min(len(PRIMARY),len(pairs))]).max(1),.95)
    deltas={a+'--'+b0:{'delta_r2':v,'ci95_pointwise':np.quantile(z,[.025,.975]),
            'ci95_simultaneous_primary':np.array([v-q,v+q]) if i<len(PRIMARY) else None,
            'seed_delta':(err[b0]-err[a]).mean(1)/y.var(),
            'delta_mae':main[a]['mae']-main[b0]['mae']} for i,((a,b0),v,z) in enumerate(zip(pairs,obs,boot.T))}
    return {'metrics':main,'contrasts':deltas}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for nm in ('source','out'):p.add_argument('--'+nm,type=Path,required=True)
    p.add_argument('--mode',choices=['strict','strict_alt'])
    z=p.parse_args()
    d.RDLogger.DisableLog('rdApp.*')
    X,y,g,ids,w,names,_=d.load(z.source)
    assert len(y)==124
    G,_=d.neighborhood(g); assert len(set(G))==88
    mods=d.old_modules(z.source)
    assert len(set(g))==116
    with d.threadpool_limits(1):
        prior=np.zeros(len(y),dtype=float)
        output={'n':len(y),'chemical_groups':len(set(G)),'primary_pairs':PRIMARY,'modes':{}}
        views=make_views(X,names)
        for mode,record in [('strict','fixed_final.json'),('strict_alt','alternate.json')]:
            if z.mode and z.mode!=mode:continue
            r=json.loads((ROOT/'round11_latent_directions'/record).read_text())
            R=replay(X,y,G,w,names,mods,prior,r['seed_order'],views)
            ref=json.loads(reference_path(1).read_text())['tests'][mode]
            actual=[b.r2(y,v) for v in R['R11']]
            old=ref.get('metrics',{}).get('r11',{}).get('seed_R2')
            if old is not None:np.testing.assert_allclose(actual,old,atol=1e-6,rtol=0)
            output['modes'][mode]=summarize(R,y,G)|{'R11_replay_max_R2_error':None if old is None else np.max(np.abs(np.asarray(actual)-old)),'seeds':r['seed_order']}
            z.out.write_text(json.dumps(a.plain(output),ensure_ascii=False,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
