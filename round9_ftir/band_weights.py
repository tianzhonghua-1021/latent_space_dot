"""Nested five-window FTIR weight benchmark with historical Model A and R3 controls."""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'round6')]
from paper_transfer import tp,b,ct,pe,compare,load,neighborhood,old_modules,wf,dump,threadpool_limits
import numpy as np

OLD=wf.PRESETS.copy()
WINDOWS={'ether':(1120,1200),'carbonyl':(1740,1800),'oh_nh':(3200,3400),'ch':(2800,3000),'co2':(2430,2440)}
HIST=(8,1,4,1,1)
ARMS={
  'equal':(1,1,1,1,1), '8x4':HIST, '2x2':(2,1,2,1,1), '4x2':(4,1,2,1,1),
  '4x4':(4,1,4,1,1), '8x2':(8,1,2,1,1), '16x4':(16,1,4,1,1),
  '8x8':(8,1,8,1,1), '16x8':(16,1,8,1,1), 'ether0':(0,1,4,1,1), 'hydrogen0':(8,1,0,1,1),
  'carbonyl0':(8,0,4,1,1), 'carbonyl2':(8,2,4,1,1), 'carbonyl4':(8,4,4,1,1),
  'ch2':(8,1,4,2,1), 'co2mask':(8,1,4,1,0)
}
ADDED={f'w_{k}':[(f'w_{k}',1)] for k in ARMS}
METHODS=['locked_R3','equal_branch','history_branch','nested_branch','R3_plus_selected_band_branch']

def verify_pairs(L,M):
    return all(np.allclose(a,b,atol=1e-8,rtol=1e-9) for a,b in zip(L,M))

def band_pairs(X,w,t,v,mods):
    m,k,_,h=mods
    F,H,_,_,ix=m.prep(X['full'],t,v)
    g=w[ix]
    pairs=h.build(*mods[:3],{'FTIR':X['full'],'Chain':X['chain']},w,t,v)[0]
    A=pairs['Model A']
    grids=[]
    for lo,hi in WINDOWS.values():
        iz=(g>=lo)&(g<=hi);assert iz.any()
        grids.append(k.gram(F[:,iz],H[:,iz]))
    # Remove only historical unequal contributions. Keep all other numerical
    # spectra, the whole missingness block and Chain fixed. Normalize later so
    # overall spectral scale is not confounded with alpha.
    E=k.plus(A,*[k.scale(G,1-u) for G,u in zip(grids,HIST) if u!=1])
    W={a:k.plus(E,*[k.scale(G,z-1) for G,z in zip(grids,p) if z!=1]) for a,p in ARMS.items()}
    assert verify_pairs(W['8x4'],A)
    for name,(B,J) in W.items():
        norm=max(np.trace(B)/len(B),1e-12)
        W[name]=(B/norm,J/norm)
    return W

def evaluate(p,y,g):
    d=compare(p,y,g)
    # Compare the effect of weighting with equal nuisance parameter search and the same kernel family.
    for a in ['history_branch','nested_branch','R3_plus_selected_band_branch']:
        ref='equal_branch' if a!='R3_plus_selected_band_branch' else 'locked_R3'
        d[a]['vs_'+ref]=compare({ref:p[ref],a:p[a]},y,g)[a]['paired_fixed_OOF_delta_CI90']
    return d

def run(X,y,g,w,names,mods,prior):
    keep=b.batch
    pred={k:[] for k in METHODS}
    selected=[]; weights=[]; fit_gap=[]
    def augment(X,y,t,v,w,names):
        B=keep(X,y,t,v,w,names)
        B.update({f'w_{k}':q for k,q in band_pairs(X,w,t,v,mods).items()})
        return B
    try:
        b.batch=augment
        for seed in ct.FRESH:
            out={m:np.zeros(len(y)) for m in METHODS}
            for j,(t,v) in enumerate(b.split(g,5,seed)):
                s=seed+37*(j+1);T={}
                wf.PRESETS=OLD | ADDED
                for a,c in b.split(g[t],3,s+1009):
                    H=wf.paths(X,y,g,w,names,t[a],t[c],mods,prior,s)
                    for key,a0 in H.items():T.setdefault(key,np.zeros((len(a0),len(t))))[:,c]=a0
                V=wf.paths(X,y,g,w,names,t,v,mods,prior,s)
                assert verify_pairs((V['w_8x4'],T['w_8x4']),(V['weighted_legacyA'],T['weighted_legacyA']))
                losses={key:np.mean(np.square(T[key]-y[t]),axis=1) for key in ADDED}
                chosen=min(losses,key=lambda key:losses[key].min())
                for tag,key in [('equal_branch','w_equal'),('history_branch','w_8x4'),('nested_branch',chosen)]:
                    i=int(losses[key].argmin());out[tag][v]=V[key][i]
                fit_gap.append([float(np.sqrt(losses[chosen].min())),float(np.sqrt(np.mean(np.square(out['nested_branch'][v]-y[v]))))])
                selected.append(chosen[2:])
                for tag,new in [('locked_R3',{}),('R3_plus_selected_band_branch',{chosen:ADDED[chosen]})]:
                    # If history wins avoid adding an exact duplicate learner to SLSQP.
                    if chosen=='w_8x4':new={}
                    wf.PRESETS=OLD|new; keys=['ref',*wf.PRESETS]
                    P,M=wf.select({key:T[key] for key in keys},{key:V[key] for key in keys},y[t],j)
                    out[tag][v]=P['blend_0.3']
                    if tag=='R3_plus_selected_band_branch':weights.append(M['blend_0.3'].get(chosen,0.))
            for k in METHODS:pred[k].append(out[k])
    finally:
        b.batch=keep
        wf.PRESETS=OLD
    return {k:np.stack(x) for k,x in pred.items()},{'choices':dict(Counter(selected)),
                'mean_added_committee_weight':np.mean(weights),'inner_outer_fold_mean_rmse':np.mean(fit_gap,axis=0)}

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',required=True,type=Path)
    a.add_argument('--external',required=True,type=Path)
    a.add_argument('--out',required=True,type=Path)
    z=a.parse_args()
    assert pe.sha(z.external)==pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    X,y,g,ids,w,names,_=load(z.source)
    mods=old_modules(z.source)
    cg,_=neighborhood(g)
    R=json.loads((ROOT/'round3/weighted_fusion_results.json').read_text())
    out={'description':'Numeric FTIR windows only. All remaining weights one; historical Chain/missingness fixed. Each resulting combined kernel normalized by train trace.',
         'window_order':list(WINDOWS),'window_ranges_cm1':WINDOWS,'weights':ARMS,'seed_order':ct.FRESH,
         'grid_points_per_window':{s:int(((w>=l)&(w<=r)).sum()) for s,(l,r) in WINDOWS.items()}}
    with threadpool_limits(1):
        prior,_=tp.train_prior(ct.get_ext(z.external),g)
        for tag,G in [('canonical',g),('chemical',cg)]:
            pred,diag=run(X,y,G,w,names,mods,prior)
            fr=R[tag]['plot_inputs']
            assert np.array_equal(fr['id'],ids)
            assert np.allclose(pred['locked_R3'],fr['prediction_by_seed']['blend_0.3'],atol=1e-8,rtol=1e-8)
            out[tag]={'metrics':evaluate(pred,y,G),'diagnostics':diag}
            print(tag,{m:round(v['mean_r2'],4) for m,v in out[tag]['metrics'].items()},diag,flush=True)
            dump(z.out,out)
if __name__=='__main__':
    main()
