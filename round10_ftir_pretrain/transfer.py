"""Compare external full-spectrum masked pretraining with dimension-matched controls."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'round6'))
from paper_transfer import b,ct,pe,tp,wf,load,old_modules,neighborhood,dump,compare
import numpy as np
from scipy.linalg import eigh,solve
from scipy.stats import spearmanr
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from rdkit import RDLogger

RANK=32
OLD=wf.PRESETS.copy()
ADDED={k:{f'{k}_{m}':[('fullW',1),('chain35',.15),(f'{k}_{m}',.28)] for m in ('linear','RBF')}
       for k in ('bath_pca','external_pca','masked','unbalanced_masked')}
ALL={k:v for d in ADDED.values() for k,v in d.items()}

def features(A):
    # Identical row-only processing for external data and Bath. Remove the offset
    # and very slow drift; keep broad bands. R3's original input is not changed.
    A=np.asarray(A,float)
    S=savgol_filter(A,11,2,axis=-1)
    S=S-.65*savgol_filter(S,151,2,axis=-1)
    S-=S.mean(1,keepdims=True)
    return S/np.maximum(np.sqrt(np.mean(S*S,axis=1,keepdims=True)),1e-10)

def unique_scales(labels):
    _,inv,n=np.unique(labels,return_inverse=True,return_counts=True)
    q=1/n[inv]**.75
    return q/q.mean()

def train_basis(A, q, masked):
    # Predict clean spectra from spectra with six contiguous masked patches,
    # then retain the top 32 output directions of the optimal ridge map.
    mu=np.average(A,axis=0,weights=q); Y=A-mu
    U=np.sqrt(q)[:,None]*Y
    if not masked:
        _,V=eigh(U.T@U,subset_by_index=(A.shape[1]-RANK,A.shape[1]-1))
        return mu,V,V
    rng=np.random.default_rng(4099)
    C=U.T@U*.25; B=C.copy()
    for _ in range(8):
        X=U.copy()
        for i in range(len(A)):
            for j in rng.integers(0,A.shape[1]-31,size=6):
                X[i,j:j+32]=0
        C+=X.T@X; B+=X.T@U
    C+=np.eye(A.shape[1])*(.025*np.trace(C)/len(C))
    W=solve(C,B,assume_a='pos')
    _,V=eigh(B.T@W,subset_by_index=(A.shape[1]-RANK,A.shape[1]-1))
    return mu,W@V,V

def diagnostics(H,w,models):
    rng=np.random.default_rng(1001)
    masks=np.zeros_like(H,bool)
    for row in masks:
        for p in rng.integers(0,H.shape[1]-31,size=6):
            row[p:p+32]=True
    out={}
    bands={label:((w>=a)&(w<=c)) for label,a,c in [('1120',1120,1200),('1740',1740,1800),('3200',3200,3400)]}
    for k,(mu,T,D) in models.items():
        pred=(np.where(masks,0,H-mu)@T)@D.T+mu
        out[k]={'masked_RMSE':np.sqrt(np.mean((H-pred)[masks]**2)),
                'masked_RMSE_by_band':{label:np.sqrt(np.mean((H-pred)[masks&sel[None,:]]**2))
                   if np.any(masks&sel[None,:]) else None for label,sel in bands.items()},
                'decoder_fraction_norm_by_band':{label:np.square(D[sel]).sum()/D.shape[1]
                   if sel.any() else None for label,sel in bands.items()}}
    return out

def evaluate(X,y,g,w,names,mods,prior,processed,latent,support):
    baseline_batch=b.batch
    result={'locked':[],**{f'branch_{k}':[] for k in ADDED},**{k:[] for k in ADDED}}
    weights={k:[] for k in ADDED}
    gaps={k:[] for k in ADDED}
    geo={k:[] for k in ADDED if k!='bath_pca'}
    def advanced(X,y,t,v,w,names):
        L=baseline_batch(X,y,t,v,w,names)
        pca=PCA(n_components=RANK,svd_solver='full').fit(processed[t])
        F={'bath_pca':pca.transform(processed),**latent}
        for k,Z in F.items():
            A,B,_=b.transform(Z,t,v)
            for m,l in [('linear','linear'),('RBF',1)]:
                L[f'{k}_{m}']=b.kernel(A,B,l)
        return L
    def add_stats(t):
        k1=advanced(X,y,t,t,w,names)
        ii=np.triu_indices(len(t),1)
        for k in geo:
            geo[k].append(spearmanr(k1['bath_pca_RBF'][0][ii],k1[k+'_RBF'][0][ii]).statistic)
    try:
        b.batch=advanced
        for seed in ct.FRESH:
            R={k:np.full(len(y),np.nan) for k in result}
            for j,(t,v) in enumerate(b.split(g,5,seed)):
                wf.PRESETS=OLD|ALL
                s=seed+37*(j+1)
                I={}
                for a,c in b.split(g[t],3,s+1009):
                    Z=wf.paths(X,y,g,w,names,t[a],t[c],mods,prior,s)
                    for k,M in Z.items(): I.setdefault(k,np.zeros((len(M),len(t))))[:,c]=M
                Q=wf.paths(X,y,g,w,names,t,v,mods,prior,s)
                add_stats(t)
                for name,extra in [('locked',{}),*ADDED.items()]:
                    wf.PRESETS=OLD|extra
                    keys=['ref',*wf.PRESETS]
                    V,h=wf.select({k:I[k] for k in keys},{k:Q[k] for k in keys},y[t],j)
                    R[name][v]=V['blend_0.3']
                    if extra:
                        weights[name].append(sum(h['blend_0.3'][k] for k in extra))
                        loss=np.stack([np.square(I[k]-y[t]).mean(1) for k in extra])
                        i,sj=np.unravel_index(loss.argmin(),loss.shape); k=list(extra)[i]
                        R['branch_'+name][v]=Q[k][sj]
                        gaps[name].append([np.sqrt(loss[i,sj]),np.sqrt(np.mean(np.square(Q[k][sj]-y[v])))])
            for name,P in R.items():
                assert np.isfinite(P).all()
                result[name].append(P)
            print(seed,{k:round(b.r2(y,v),4) for k,v in R.items()},flush=True)
    finally:
        b.batch=baseline_batch
        wf.PRESETS=OLD
    p={k:np.stack(P) for k,P in result.items()}
    ix=np.argsort(support)
    domains={}
    for name,sel in [('lowest_similarity_third',ix[:len(ix)//3]),('highest_similarity_third',ix[-(len(ix)//3):])]:
        domains[name]={'n':len(sel),'similarity_range':[float(support[sel].min()),float(support[sel].max())],
                       'mae':{k:float(np.abs(P[:,sel]-y[sel]).mean()) for k,P in p.items()}}
    return p,{'mean_added_weight':{k:np.mean(V) for k,V in weights.items()},
              'train_geometry_VS_bath_only_PCA_spearman':{k:np.median(V) for k,V in geo.items()},
              'by_fold_inner_outer_mean_RMSE':{k:np.mean(V,axis=0) for k,V in gaps.items()},
              'external_support_quantiles':np.quantile(support,[0,.1,.5,.9,1]),'external_support_domain':domains}

def main():
    z=argparse.ArgumentParser(description=__doc__)
    for key in ('source','external','corpus','out'):
        z.add_argument('--'+key,type=Path,required=True)
    a=z.parse_args()
    RDLogger.DisableLog('rdApp.*')
    X,y,g,ids,w,names,_=load(a.source)
    S=np.load(a.corpus,allow_pickle=False)
    mask=np.isin(w,S['w'])
    assert np.array_equal(w[mask],S['w'])
    X0=features(X['full'][:,mask]); m,label=S['spectra'],S['labels']
    out={'corpus':json.loads(str(S['audit'])), 'latent_dimension':RANK,'preprocessing':'Savitzky-Golay, partial removal of broad baseline drift, mean centering and row RMS scaling; no Bath y.',
         'seed_order':ct.FRESH,'benchmark_note':'Same full Bath cohort, nested folds and unchanged 8/4 R3; no external CO2 labels in the added spectral encoder.'}
    cg,_=neighborhood(g); mods=old_modules(a.source)
    assert pe.sha(a.external)==pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    prior,_=tp.train_prior(ct.get_ext(a.external),g)
    original=json.loads((ROOT/'round3/weighted_fusion_results.json').read_text())
    with threadpool_limits(1):
        rng=np.random.default_rng(2238)
        gl=np.unique(label)
        held=rng.choice(gl, max(3,len(gl)//5),replace=False)
        H=np.isin(label,held)
        config={'external_pca':(True,False),'masked':(True,True),'unbalanced_masked':(False,True)}
        def fit(k,I):
            balanced,masked=config[k]
            q=unique_scales(label[I]) if balanced else np.ones(I.sum())
            return train_basis(m[I],q,masked)
        cv={k:fit(k,~H) for k in config}
        out['external_holdout']={'n_rows':int(H.sum()),'n_classes':len(held),'classes':sorted(held.tolist()),
                                  'metrics':diagnostics(m[H],w[mask],cv)}
        print(out['external_holdout'],flush=True)
        models={k:fit(k,np.ones(len(m),bool)) for k in config}
        latent={k:(X0-v[0])@v[1] for k,v in models.items()}
        support=np.max(X0@m.T/X0.shape[1],axis=1)
        print(out['corpus'],flush=True)
        for label,G in [('canonical',g),('chemical',cg)]:
            p,diag=evaluate(X,y,G,w,names,mods,prior,X0,latent,support)
            rr=original[label]['plot_inputs']
            assert np.array_equal(rr['id'],ids) and np.allclose(rr['y'],y)
            assert np.allclose(p['locked'],rr['prediction_by_seed']['blend_0.3'],rtol=1e-8,atol=1e-8)
            out[label]={'metrics':compare(p,y,G),'diagnostics':diag,
                        'matched':{k:compare({ref:p[ref],k:p[k]},y,G)[k]
                             for ref,k in [('bath_pca','masked'),('external_pca','masked'),('unbalanced_masked','masked')]}}
            dump(a.out,out)
if __name__=='__main__':
    main()
