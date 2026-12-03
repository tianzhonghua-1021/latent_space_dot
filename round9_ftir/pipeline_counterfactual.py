"""Change original band boosts through R3 main paths, not just add a branch."""
from pathlib import Path
import argparse
import json
from band_weights import ROOT,load,b,ct,dump,neighborhood,old_modules,wf,tp,pe,compare,threadpool_limits,np

def evaluate_variant(X,y,g,w,names,mods,prior,weights):
    h=mods[3]
    native_h=h.build
    native_b=b.batch
    def fit_19h(m,k,c,X,grid,t,v):
        raw= native_h(m,k,c,X,grid,t,v)
        F,H,_,_,ix=m.prep(X['FTIR'],t,v);g=grid[ix]
        D=[]
        for (lo,hi),u,z in zip([(1120,1200),(3200,3400)],[8,4],weights):
            j=(g>=lo)&(g<=hi);D.append(k.scale(k.gram(F[:,j],H[:,j]),z-u))
        out={}
        for name,(K,J) in raw[0].items():
            S,Q=k.plus((K,J),*D)
            r=np.trace(K)/max(np.trace(S),1e-12)
            out[name]=(r*S,r*Q)
        return (out,*raw[1:])
    def fit_b(X,y,t,v,w,names):
        B=native_b(X,y,t,v,w,names)
        T,V,j=b.transform(X['full'],t,v,mincov=.75);g=w[j];a=np.ones(len(g))
        a[(g>=1120)&(g<=1200)]=weights[0]**.5;a[(g>=3200)&(g<=3400)]=weights[1]**.5
        B['fullW']=b.kernel(T*a,V*a,'linear')
        return B
    try:
        h.build=fit_19h;b.batch=fit_b
        ret,_=wf.run(X,y,g,w,names,mods,prior,ct.FRESH)
    finally:
        h.build=native_h;b.batch=native_b
    return np.stack([ret[s]['blend_0.3'] for s in ct.FRESH])

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',type=Path,required=True);a.add_argument('--external',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    z=a.parse_args()
    assert pe.sha(z.external)==pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    X,y,g,ids,w,names,_=load(z.source);cg,_=neighborhood(g);mods=old_modules(z.source)
    fr=json.loads((ROOT/'round3/weighted_fusion_results.json').read_text())
    arms={'equal_core':(1,1),'weaker_core':(4,2)}
    out={'description':'Updates both weighted fullW and historical legacy/residual/transfer FTIR paths. Keeps fine, dedicated band & other covariates intact. Original kernel total trace preserved in legacy paths.',
         'presets':arms}
    with threadpool_limits(1):
        prior,_=tp.train_prior(ct.get_ext(z.external),g)
        for tag,G in [('canonical',g),('chemical',cg)]:
            f=fr[tag]['plot_inputs']
            assert np.array_equal(f['id'],ids) and np.allclose(f['y'],y)
            P={'locked_R3':np.array(f['prediction_by_seed']['blend_0.3'])}
            for k,p in arms.items():
                P[k]=evaluate_variant(X,y,G,w,names,mods,prior,p)
            out[tag]=compare(P,y,G)
            print(tag,{k:round(v['mean_r2'],4) for k,v in out[tag].items()},flush=True)
            dump(z.out,out)
if __name__=='__main__':
    main()
