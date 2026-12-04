"""Bath-only, grouped reconstruction and direction tests adapted from 4_latent and 5_latent."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve, eigh
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
VIEWS = ('full','fine','rdkit','polymer','chain')
STRUCT = ('rdkit','polymer','chain')
RECON = tuple(c for n in (1,2,3) for c in combinations(STRUCT,n))
SCHEDULES = {
    'A': (981,2761,6577,12031,84421),
    'B': (3427000855,758705245,2416340969,3800515899,4121343702),
}
ALPHAS = (.01,.04,.16,.64,2.56)
BANDS = ((1120,1200),(1740,1800),(3200,3400))


def grams(x, z, kind):
    if not x.shape[1] or float(np.square(x).sum()) < 1e-14:
        return np.zeros((len(x),len(x))), np.zeros((len(z),len(x)))
    return bench.kernel(x, z, kind)


def direction(x, y, alpha=.25):
    K = x @ x.T
    penalty = max(1e-9, np.trace(K)/len(K)*alpha)
    w = x.T @ solve(K+penalty*np.eye(len(K)),y-y.mean(),assume_a='pos')
    return w / max(float(np.linalg.norm(w)), 1e-15)


def inputs(X,t,v):
    return {m:bench.transform(X[m],t,v,mincov=.55 if m=='fine' else .75)[:2] for m in VIEWS}


def predict_grid(K,J,y):
    vals,Q=eigh((K+K.T)*.5,check_finite=False)
    inv=1/(np.maximum(vals,0)[:,None] + np.asarray(ALPHAS)[None,:])
    return ((J@Q)*((y-y.mean())@Q)[None,:])@inv+y.mean()


def axes(x,z,y):
    d=direction(x,y)
    if np.square(x).sum()<1e-14:
        pc=np.zeros(x.shape[1])
    else:
        _,_,vh=np.linalg.svd(x,full_matrices=False)
        pc=vh[0]
    return d, {
        'ridge_axis': grams(x@d[:,None],z@d[:,None],'linear'),
        'pc1': grams(x@pc[:,None],z@pc[:,None],'linear'),
        'full_linear': grams(x,z,'linear'),
        'full_rbf': grams(x,z,1.0),
    }


def property_grids(X,y,t,v):
    pred={}; geom={}
    for m,(x,z) in inputs(X,t,v).items():
        d,kernels=axes(x,z,y[t]);geom[m]=(z,d)
        pred[m]={k:predict_grid(*K,y[t]) for k,K in kernels.items()}
    return pred,geom


def angle_pairs(z,d,g,test,max_relative_gap=.10):
    """Select one maximum-angle-gap neighbor pair per held-out anchor, label blind."""
    rows=[]
    for j in range(len(z)):
        offsets=z-z[j]; dd=np.linalg.norm(offsets,axis=1)
        cos=np.abs(offsets@d)/np.maximum(dd,1e-15)
        cand=np.flatnonzero((g[test]!=g[test[j]])&(dd>1e-12))
        best=None
        for i,k in combinations(cand,2):
            if g[test[i]]==g[test[k]]:continue
            distance_gap=abs(dd[i]-dd[k])/max(dd[i],dd[k])
            if distance_gap>max_relative_gap:continue
            gap=abs(cos[i]-cos[k])
            if gap<.20:continue
            hi,lo=(i,k) if cos[i]>cos[k] else (k,i)
            val=(float(gap),-float(distance_gap),-int(hi),-int(lo))
            if best is None or val>best[0]:
                best=(val,hi,lo)
        if best is not None:
            val,hi,lo=best
            rows.append((test[j],test[hi],test[lo],val[0],-val[1]))
    return rows


def encode_spectra(y):
    mu=y.mean(0); z=y-mu
    _,_,vh=np.linalg.svd(z,full_matrices=False)
    E=vh[:min(24,len(vh))]
    return mu,E,z@E.T


def backmap(X,t,v):
    # Spectral target is natural absorbance on the archived common grid.
    # Only training spectra define the mean/PCA basis.
    Y=X['full']; mu,E,target=encode_spectra(Y[t])
    B=inputs(X,t,v); mt={}
    for choice in RECON:
        K=J=0
        for m in choice:
            k,j=grams(*B[m],'linear'); K=K+k/len(choice); J=J+j/len(choice)
        # Prespecified shrinkage (same for all modalities, no CO2 use).
        C=solve(K+.16*np.eye(len(K)),target,assume_a='pos')
        mt['+'.join(choice)]=(J@C@E,mu)
    return mt


def bootstrap(y,G,P):
    group,gi=np.unique(G,return_inverse=True)
    ng=len(group); rng=np.random.default_rng(4991)
    W=rng.multinomial(ng,np.full(ng,1/ng),size=2000)
    bins=lambda x:np.bincount(gi,weights=x,minlength=ng)
    nr=W@bins(np.ones(len(y))); den=W@bins(y*y)-(W@bins(y))**2/nr
    den=np.maximum(den,1e-12)
    D={}
    for mode,p in P.items():
        loss=np.square(p-y)
        bd=1-W@bins(loss.mean(0))/den
        D[mode]={'R2':float(1-loss.mean()/y.var()),'MAE':float(np.abs(p-y).mean()),
                 'R2_CI95_group_percentile':np.quantile(bd,[.025,.975]).tolist(),
                 'seed_R2':(1-loss.mean(1)/y.var()).tolist()}
    contrast={}
    for name in ('pc1','full_linear','full_rbf'):
        diff=np.square(P[name]-y)-np.square(P['ridge_axis']-y)
        q=W@bins(diff.mean(0))/den
        contrast['ridge_axis_minus_'+name]={'delta_R2':float(diff.mean()/y.var()),'pointwise_CI95':np.quantile(q,[.025,.975]).tolist()}
    return D,contrast


def main_run(source):
    X,y,g,ids,w,names,audit=loader.load(source)
    G,missing=loader.neighborhood(g,threshold=.70)
    assert len(y)==124 and len(set(G))==88 and not missing
    out={'source_sha':audit['commit'],'n':len(y),'n_chemical_groups':len(set(G)),
         'wavenumber_cm-1':w.tolist(),'band_windows_cm-1':BANDS,
         'axis_note':'Nested alpha selection; fixed .25 ridge direction; first principal component learned without CO2. Intervals are pointwise, fixed fold-out prediction grouped bootstrap.',
         'backmap_note':'Fold-local FTIR PCA24 + Ridge from structural views; unit is archived absorbance; Q2 denominator is fold training mean, not per-test mean.',
         'angles_note':'Same held-out fold, 3 different Morgan clusters, distance mismatch ≤10% and absolute-cosine gap ≥.20. One pair per anchor, overlapping observations, descriptive only.',
         'schedules':{}}
    for name,seeds in SCHEDULES.items():
        P={m:{k:np.empty((len(seeds),len(y))) for k in ('ridge_axis','pc1','full_linear','full_rbf')} for m in VIEWS}
        spe={'+'.join(C):np.zeros(len(w)) for C in RECON}; null=np.zeros(len(w))
        A={m:[] for m in VIEWS}
        for si,seed in enumerate(seeds):
            for fi,(t,v) in enumerate(bench.split(G,5,seed)):
                L={m:{k:np.zeros((len(t),len(ALPHAS))) for k in P[m]} for m in VIEWS}
                for tr,va in bench.split(G[t],3,seed+37*(fi+1)+1009):
                    z,_=property_grids(X,y,t[tr],t[va])
                    for m,kernels in z.items():
                        for k,p in kernels.items():L[m][k][va]=p
                z,geo=property_grids(X,y,t,v)
                for m,pp in z.items():
                    for k,p in pp.items():
                        ai=np.argmin(np.square(L[m][k]-y[t,None]).mean(0))
                        P[m][k][si,v]=p[:,ai]
                    Z,d=geo[m]
                    ap=angle_pairs(Z,d,G,v)
                    for j,hi,lo,ag,dg in ap:
                        high,low=abs(y[hi]-y[j]),abs(y[lo]-y[j])
                        A[m].append((si,j,float(high-low),ag,dg))
                re=backmap(X,t,v)
                meanX=X['full'][t].mean(0)
                null+=np.square(X['full'][v]-meanX).sum(0)
                for m,(centered_prediction,mean) in re.items():
                    spe[m]+=np.square(X['full'][v]-mean-centered_prediction).sum(0)
        result={'seeds':seeds,'property':{},'backmap':{},'angle':{}}
        for m,s in P.items():
            score,delta=bootstrap(y,G,s)
            result['property'][m]={'metrics':score,'paired_comparisons':delta}
        for m,s in spe.items():
            q=1-s/np.maximum(null,1e-15)
            qw=lambda sel:float(1-s[sel].sum()/max(null[sel].sum(),1e-15))
            result['backmap'][m]={'whole_spectrum_pooled_Q2':qw(np.ones(len(w),bool)),
                'Q2_by_wavenumber':q.tolist(),
                'bands_Q2':{f'{l}-{h}':qw((w>=l)&(w<=h)) for l,h in BANDS}}
        for m,rows in A.items():
            R=np.asarray(rows,float).reshape(-1,5); gain=R[:,2]
            # Reference: repeated seeds are not independent studies.
            result['angle'][m]={'n_anchor_comparisons':int(len(R)), 'n_unique_anchors':int(len(set(R[:,1]))),
                'fraction_high_angle_alignment_has_larger_delta_y':float(np.mean(gain>0)) if len(gain) else None,
                'median_delta_of_abs_property_differences':float(np.median(gain)) if len(gain) else None,
                'median_gap_of_absolute_cosines':float(np.median(R[:,3])) if len(R) else None,
                'median_relative_distance_mismatch':float(np.median(R[:,4])) if len(R) else None,
                'per_seed_positive_fraction':[float(np.mean(gain[R[:,0]==i]>0)) if (R[:,0]==i).any() else None for i in range(len(seeds))]}
        out['schedules'][name]=result
        print('legacy schedule',name,'passed',flush=True)
    return out


def plot(out,png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams['font.family']='Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
    fig,ax=plt.subplots(2,2,figsize=(10.8,6.5),layout='constrained')
    colors=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
    D=out['schedules']; xx=np.arange(len(VIEWS)); label=['Full FTIR','Fine FTIR','RDKit','Polymer','Chain']
    for i,k in enumerate(('pc1','ridge_axis','full_linear','full_rbf')):
        s=[D['A']['property'][m]['metrics'][k]['R2'] for m in VIEWS]
        ax[0,0].bar(xx+(i-1.5)*.18,s,width=.18,label=k,color=colors[i])
    ax[0,0].set(xticks=xx,xticklabels=label,ylabel=r'Held-out $R^2$',title='a   One axis vs full modality, A')
    ax[0,0].legend(frameon=False,fontsize=8,ncol=2)
    for i,s in enumerate(D):
        z=[D[s]['backmap'][k]['whole_spectrum_pooled_Q2'] for k in D[s]['backmap']]
        ax[0,1].bar(np.arange(len(z))+(i-.5)*.35,z,width=.35,label=s,color=colors[i])
    ax[0,1].axhline(0,c='k',lw=.65)
    ax[0,1].set(xticks=np.arange(len(z)),xticklabels=['R','P','C','R+P','R+C','P+C','R+P+C'],
                 ylabel=r'Held-out spectral $Q^2$',title='b   Structure-to-spectrum recovery')
    ax[0,1].legend(frameon=False)
    w=out['wavenumber_cm-1']
    for i,k in enumerate(('rdkit','polymer','chain','rdkit+polymer+chain')):
        a=np.mean([D[s]['backmap'][k]['Q2_by_wavenumber'] for s in D],axis=0)
        ax[1,0].plot(w,a,label=k,color=colors[i],lw=.9)
    for l,h in BANDS:ax[1,0].axvspan(l,h,color='0.75',alpha=.25)
    ax[1,0].axhline(0,c='k',lw=.65)
    ax[1,0].set(xlabel=r'Wavenumber (cm$^{-1}$)',ylabel=r'Held-out $Q^2$',title='c   Where spectral information is recoverable',ylim=(-1,1))
    ax[1,0].legend(frameon=False,fontsize=8)
    for i,s in enumerate(D):
        v=[D[s]['angle'][m]['fraction_high_angle_alignment_has_larger_delta_y'] for m in VIEWS]
        ax[1,1].bar(xx+(i-.5)*.35,v,width=.35,label=s,color=colors[i])
    ax[1,1].axhline(.5,c='k',ls='--',lw=.8)
    ax[1,1].set(xticks=xx,xticklabels=label,ylabel='Larger observed difference / pairs',
                 title='d   Equal-distance angle, descriptive',ylim=(0,1))
    ax[1,1].legend(frameon=False)
    fig.savefig(png,dpi=600);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--core',type=Path,default=HERE.parent/'_atlas_core')
    ap.add_argument('--source',type=Path)
    ap.add_argument('--out',type=Path,default=HERE.parent/'outputs'/'legacy')
    p=ap.parse_args()
    sys.path.insert(0,str(p.core.resolve()))
    global loader,bench
    import data as loader
    import benchmark as bench
    p.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(1):
        o=main_run(p.source or p.core/'_inputs'/'bath')
        plot(o,p.out/'legacy.png')
    js=p.out/'legacy.json'
    js.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    assert js.stat().st_size<10_000_000

if __name__=='__main__':main()
