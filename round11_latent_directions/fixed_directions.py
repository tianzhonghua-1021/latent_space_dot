"""Freeze the exploratory Fine tail and FTIR direction; test matched amplitude, shape and mask controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import directions as d

FIXED=['front8','tail8','all_fine','fine_mask','fine_amplitude','fine_shape',
       'fine_tail_amplitude','fine_tail_shape','full_co2_axis','amideII_drop',
       'fine_900_1200','fine_1500_1800','fine_2800_3100','fine_3100_3600']
SET={name:[('fullW',1),('chain35',.15),(name,.28)] for name in FIXED}
SET['amideII_drop']=[('amideII_drop',1),('chain35',.15)]
SET['axis_plus_tail']=[('fullW',1),('chain35',.15),('full_co2_axis',.14),('tail8',.14)]

def restore(original,prior,g):
    def fn(X,y,t,v,w,names):
        B=original(X,y,t,v,w,names)
        F=X['fine']
        T,V,K=d.b.transform(F,t,v,mincov=.55)
        P,Q=d.top_pcs(T,V);U,W=d.top_pcs(T,V,tail=True)
        lab=np.array(names['fine'])[K]
        amplitude=np.array([s.endswith((' Area',' Height')) and not s.endswith('Left area fraction') for s in lab])
        ok=np.array([not s.endswith('Peak count') for s in lab])
        shape=~amplitude&ok
        M,J,_=d.b.transform(np.isfinite(F).astype(float),t,v)
        group={
          'front8':(P,Q),'tail8':(U,W),'all_fine':(T,V),'fine_mask':(M,J),
          'fine_amplitude':(T[:,amplitude],V[:,amplitude]),
          'fine_shape':(T[:,shape],V[:,shape]),'fine_tail_amplitude':(U[:,amplitude],W[:,amplitude]),
          'fine_tail_shape':(U[:,shape],W[:,shape])}
        for n in ['900-1200','1500-1800','2800-3100','3100-3600']:
            k=np.array([s.startswith(n+' ') for s in lab])
            group['fine_'+n.replace('-','_')]=(U[:,k],W[:,k])
        for k,(a,b) in group.items():B[k]=d.b.kernel(a,b,'linear')
        T,V,_=d.b.transform(X['full'],t,v)
        A,L=d.b.kernel(T,V,'linear')
        P,Q=d.fit_held_training_groups(A,L,(y-prior)[t],.50,g[t])
        B['full_co2_axis']=d.b.kernel(P[:,None],Q[:,None],'linear')
        scale=np.ones(len(w));scale[(w>=1120)&(w<=1200)]=np.sqrt(8);scale[(w>=3200)&(w<=3400)]=2
        k=(w<1490)|(w>1580)
        B['amideII_drop']=d.b.kernel((T*scale)[:,k],(V*scale)[:,k],'linear')
        return B
    return fn

def run(X,y,g,w,names,mods,prior,seeds):
    pred={k:[] for k in ['locked','axis_and_tail_two_paths',*SET]}
    orig=d.b.batch
    try:
        d.b.batch=restore(orig,prior,g)
        for seed in seeds:
            R={k:np.full(len(y),np.nan) for k in pred}
            for j,(t,v) in enumerate(d.b.split(g,5,seed)):
                s=seed+37*(j+1);I={}
                d.wf.PRESETS=d.OLD|SET
                for a,c in d.b.split(g[t],3,s+1009):
                    Z=d.wf.paths(X,y,g,w,names,t[a],t[c],mods,prior,s)
                    for k,M in Z.items():I.setdefault(k,np.zeros((len(M),len(t))))[:,c]=M
                Q=d.wf.paths(X,y,g,w,names,t,v,mods,prior,s)
                for k in R:
                    extra=[] if k=='locked' else (['tail8','full_co2_axis'] if k=='axis_and_tail_two_paths' else [k])
                    d.wf.PRESETS=d.OLD|{a:SET[a] for a in extra};keys=['ref',*d.wf.PRESETS]
                    Z,_=d.wf.select({a:I[a] for a in keys},{a:Q[a] for a in keys},y[t],j)
                    R[k][v]=Z['blend_0.3']
            for k,P in R.items():
                assert np.isfinite(P).all()
                pred[k].append(P)
            print(seed,{k:round(d.b.r2(y,R[k]),4) for k in ('locked','tail8','full_co2_axis')},flush=True)
    finally:
        d.b.batch=orig;d.wf.PRESETS=d.OLD
    return {k:np.stack(P) for k,P in pred.items()}

def main():
    z=argparse.ArgumentParser(description=__doc__)
    for k in ['source','external','out']:z.add_argument('--'+k,required=True,type=Path)
    z.add_argument("--alternate",action="store_true",help="Use a second fixed split schedule on the same cohort.")
    a=z.parse_args()
    seeds=[int.from_bytes(hashlib.sha256(f"r11-fixed-fold-sensitivity-{i}".encode()).digest()[:4],"big") for i in range(5)] if a.alternate else d.ct.FRESH
    X,y,g,ids,w,names,_=d.load(a.source)
    d.RDLogger.DisableLog('rdApp.*')
    assert d.pe.sha(a.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    ref=json.loads((d.ROOT/'round3/weighted_fusion_results.json').read_text())
    out={'seed_order':seeds,'note':'follow-up on the same selected cohort, no independent confirmation'}
    with d.threadpool_limits(1):
        cg,_=d.neighborhood(g);prior,_=d.tp.train_prior(d.ct.get_ext(a.external),g)
        mods=d.old_modules(a.source)
        for k,G in [('canonical',g),('chemical',cg)]:
            P=run(X,y,G,w,names,mods,prior,seeds)
            r=ref[k]['plot_inputs']
            assert np.array_equal(r['id'],ids) and np.allclose(r['y'],y)
            if not a.alternate:assert np.allclose(P['locked'],r['prediction_by_seed']['blend_0.3'],atol=1e-8,rtol=1e-8)
            out[k]={'arms':d.compare(P,y,G),'matched':{c:d.compare({a:P[a],c:P[c]},y,G)[c] for a,c in
                     [('front8','tail8'),('fine_mask','fine_tail_shape'),('fine_tail_amplitude','fine_shape')]},
                     'joint_vs_axis':d.compare({'full_co2_axis':P['full_co2_axis'],'axis_plus_tail':P['axis_plus_tail']},y,G)['axis_plus_tail'],
                     'joint_vs_tail':d.compare({'tail8':P['tail8'],'axis_plus_tail':P['axis_plus_tail']},y,G)['axis_plus_tail']}
            d.dump(a.out,out)

if __name__=='__main__':main()
