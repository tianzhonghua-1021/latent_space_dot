"""Run from repo root: PYTHONPATH=../chemdeps python round15_band_shape/analyze.py --source ../source_latent."""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'round13_bath_case_study'))
from fine_features import d, raw_spectra

B=d.b
PRIMARY=[981,2761,6577,12031,84421]
ALT=[int.from_bytes(hashlib.sha256(f'r11-fixed-fold-sensitivity-{i}'.encode()).digest()[:4],'big') for i in range(5)]
MOD=('rdkit','polymer','chain')
ARMS=['missing','base','shape_only','real','proxy','residual','both','raw']
PAIRS={'base-missing':('base','missing'),'base-raw':('base','raw'),'real-base':('real','base'),'proxy-real':('proxy','real'),'proxy-base':('proxy','base'),
       'both-proxy':('both','proxy'),'residual-base':('residual','base'),
       'shape_only-base':('shape_only','base'),'both-real':('both','real')}
COVER=[1,.9,.8,.7,.6,.5]

def shape(A):
    f=np.linspace(0,1,A.shape[1])
    Z=A-((1-f)*A[:,[0]]+f*A[:,[-1]])
    mag=np.sqrt(np.mean(Z**2,axis=1))
    return Z/np.maximum(np.linalg.norm(Z,axis=1,keepdims=True),1e-9), np.column_stack(
        (A.mean(1),mag,np.maximum(Z.max(1),0)))

def kernel(X,t,v,kind,cov=.60):
    T,V,_=B.transform(X,t,v,mincov=cov)
    return B.kernel(T,V,kind)

def structure(X,t,v,extended):
    if not extended:
        D=[kernel(X[k],t,v,1 if k=='chain' else 'linear',.55 if k=='chain' else .60) for k in MOD]
        return tuple(np.mean(z,axis=0) for z in zip(*D))
    K=np.zeros((len(t),len(t))); J=np.zeros((len(v),len(t)))
    for k in MOD:
        T,V,_=B.transform(X[k],t,v,mincov=.55 if k=='chain' else .60)
        for kind in ('linear',1):
            A,C=B.kernel(T,V,kind);K+=A/6;J+=C/6
    return K,J

def solve_map(X,S,t,v):
    return d.fit(*structure(X,t,v,True),S[t],.25)

def crossfit(X,S,G,t,v):
    O=np.empty((len(t),S.shape[1]))
    for k in np.unique(G[t]):
        h=G[t]==k;O[h]=solve_map(X,S,t[~h],t[h])
    return O,solve_map(X,S,t,v)

def direct(T,V):
    return B.kernel(T-T.mean(0),V-T.mean(0),'linear')

def combine(wgt,t,v,X,S,M,F,G,y,D,chem):
    O,P=crossfit(X,S,G,t,v)
    base=kernel(X['full'][:,wgt],t,v,'linear')
    sk=structure(X,t,v,False)
    W,C=(a+.45*b for a,b in zip(base,sk))
    intensity=kernel(M,t,v,'linear')
    real=direct(S[t],S[v]); proxy=direct(O,P); residual=direct(S[t]-O,S[v]-P)
    raw=kernel(F,t,v,'linear')
    feats={'missing':[], 'base':[(.3,intensity)],'shape_only':[(.3,real)],
           'real':[(.3,intensity),(.3,real)],'proxy':[(.3,intensity),(.3,proxy)],
           'residual':[(.3,intensity),(.3,residual)],'both':[(.3,intensity),(.15,proxy),(.15,residual)],
           'raw':[(.3,intensity),(.3,raw)]}
    out={}; trainfit={}
    for nm,Z in feats.items():
        K=W.copy();J=C.copy()
        for weight,(A,B0) in Z:K+=weight*A;J+=weight*B0
        ft=d.fit(K/2.05,np.vstack((J,K))/2.05,y[t],.08)
        out[nm]=ft[:len(v)];trainfit[nm]=B.r2(y[t],ft[len(v):])
    # Fixed left-right axis (no Y selection); training-only strength removal for
    # chemical diagnostic, not the property arm. Predefined four motifs.
    R=S[t]-O; V=S[v]-P
    F0=np.r_[np.ones(S.shape[1]//2),-np.ones(S.shape[1]-S.shape[1]//2)]
    F0=F0-F0.mean();F0/=np.linalg.norm(F0)
    Ut,Uv,_=B.transform(M,t,v)
    kt,jt=B.kernel(Ut,Uv,'linear')
    ec=(V@F0)-d.fit(kt,jt,R@F0,.25)
    mt,mv,_=B.transform(chem,t,v,mincov=1)
    cm=mv-d.fit(kt,jt,mt,.25)
    # Independent of y: recoverability errors and leverage diagnostics.
    return out,np.sum((S[v]-P)**2,1),np.sum((S[v]-S[t].mean(0))**2,1),D[np.ix_(v,t)].min(1),ec,cm,V,trainfit

def summarize(G,y,P,E,F,AD):
    uq,inv=np.unique(G,return_inverse=True);ng=len(uq)
    group=lambda val: np.bincount(inv,weights=val,minlength=ng)
    N=group(np.ones(len(y)));sumY=group(y);sumY2=group(y*y)
    W=np.random.default_rng(21503).multinomial(ng,np.ones(ng)/ng,size=5000)
    nv=W@N;var=W@sumY2-(W@sumY)**2/nv
    var=np.maximum(var,1e-12)
    err={k:(v-y)**2 for k,v in P.items()}
    ae={k:np.abs(v-y) for k,v in P.items()}
    tot=np.sum((y-y.mean())**2)
    reps={k:1-(W@group(e.mean(0)))/var for k,e in err.items()}
    def ci(z):return np.quantile(z,[.025,.975])
    metrics={k:{'R2':1-e.mean(0).sum()/tot,'MAE':ae[k].mean(),'seed_R2':1-e.sum(1)/tot,
                'CI95_fixed_OOF':ci(reps[k])} for k,e in err.items()}
    def score(a,b):
        diff=err[b]-err[a]
        gg=group(diff.mean(0))
        pick=np.argmax(gg); keep=inv!=pick
        return {'delta_R2':diff.mean(0).sum()/tot,
                'CI95_fixed_OOF':ci(reps[a]-reps[b]),'seed_delta':diff.sum(1)/tot,
                'delta_MAE':(ae[a]-ae[b]).mean(), 'groups_helped':int((gg>0).sum()),
                'top_favorable_fraction':gg.max()/max(gg[gg>0].sum(),1e-15),
                'posthoc_without_top_favorable_cluster_delta':diff[:,keep].mean()/np.var(y[keep]),
                'group_SSE_delta_sorted':np.sort(gg)[::-1]}
    contrasts={k:score(a,b) for k,(a,b) in PAIRS.items()}
    sd=AD.mean(0); order=np.argsort(sd,kind='stable')
    cov=[]
    for r in COVER:
        j=order[:int(np.ceil(r*len(y)))]
        cov.append({'coverage':len(j)/len(y),'max_mean_distance':sd[j].max(),
                    'R2':{k:1-err[k][:,j].mean()/y[j].var() for k in ('base','real','proxy','both')},
                    'MAE':{k:ae[k][:,j].mean() for k in ('base','real','proxy','both')}})
    e=err['real'].mean(0);ext=np.abs(y-np.median(y))>=np.quantile(np.abs(y-np.median(y)),.9)
    top=np.argmax(group(e)); j=(inv!=top)
    return {'metrics':metrics,'contrasts':contrasts,'spectral':{'Q2':1-E.sum()/F.sum(),'seed_Q2':1-E.sum(1)/F.sum(1)},
            'AD':{'coverage':cov,'rank_distance_abs_error':spearmanr(sd,ae['real'].mean(0)).statistic,
                  'distance_quartile_MAE':[ae['real'][:,q].mean() for q in np.array_split(order,4)],
                  'extreme_target_count':int(ext.sum()),'extreme_target_fraction_real_SSE':e[ext].sum()/e.sum(),
                  'largest_cluster_real_SSE_fraction':group(e).max()/e.sum(),
                  'posthoc_real_R2_without_largest_error_cluster':1-err['real'][:,j].mean()/y[j].var()}}

def splits(X,G,y,S,M,F,mask,D,chem,seeds):
    P={k:np.zeros((len(seeds),len(y))) for k in ARMS}
    E=np.zeros_like(P['real']);Z=E.copy();AD=E.copy();C=E.copy()
    train={k:[] for k in ARMS}
    CM=np.zeros((len(seeds),len(y),chem.shape[1])); V=np.zeros((len(seeds),*S.shape))
    for i,s in enumerate(seeds):
        for t,v in B.split(G,5,s):
            preds,E[i,v],Z[i,v],AD[i,v],C[i,v],CM[i,v],V[i,v],T=combine(
                 mask,t,v,X,S,M,F,G,y,D,chem)
            for k in ARMS:
                P[k][i,v]=preds[k];train[k].append(T[k])
    r=summarize(G,y,P,E,Z,AD)
    for k in ARMS: r['metrics'][k]['in_sample_mean_R2']=np.mean(train[k])
    r['chemistry']={'strength_adjusted_residual_shape_rho_by_motif':[
        [spearmanr(C[i],CM[i,:,j]).statistic if np.ptp(CM[i,:,j])>0 else None for i in range(len(seeds))] for j in range(chem.shape[1])],
        'mean_OOF_residual_RMS_by_wavenumber':np.sqrt(np.mean(V**2,axis=(0,1)))}
    return r

def reps(A,row,n):
    a=[];b=[]
    for j in range(len(n)):
        q=A[row==j]
        if len(q)>1:a.append(q[::2].mean(0));b.append(q[1::2].mean(0))
    A,M=shape(np.array(a));B0,N=shape(np.array(b))
    z=np.sum((A-B0)**2,axis=1)
    dist=np.sum((A[:,None]-B0[None,:])**2,axis=2)
    zz=.5*np.mean(dist[~np.eye(len(A),dtype=bool)])
    return {'n_multi_spectrum_items':len(z),'median_split_half_cosine':np.median(np.sum(A*B0,axis=1)),
            'relative_split_half_disagreement_to_cross_item':z.mean()/(2*zz),
            'split_half_RMS_strength_spearman':spearmanr(M[:,1],N[:,1]).statistic}

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--source',type=Path,required=True)
    a.add_argument('--out',type=Path,default=Path(__file__).with_name('panel_data.json')); q=a.parse_args()
    d.RDLogger.DisableLog('rdApp.*')
    X,y,g,ids,w,_,audit=d.load(q.source)
    assert np.allclose(np.diff(w),np.diff(w)[0])
    S0,row,_,n,ra=raw_spectra(q.source,X,y,g,ids,w)
    cg,unresolved=d.neighborhood(g); assert unresolved==0 and len(y)==124 and len(set(cg))==88
    f=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp=[f.GetFingerprint(Chem.MolFromSmiles(s)) for s in g]
    D=1-np.array([DataStructs.BulkTanimotoSimilarity(p,fp) for p in fp])
    motifs,_=d.motif_density(g);mn=['ester','ether','siloxane','fluorinated']; H=np.column_stack([motifs[k] for k in mn])
    ix=np.flatnonzero((w>=1120)&(w<=1200)); c=np.flatnonzero(w>=2116)[0]
    ii={'1120':ix,'width_control':np.arange(c,c+len(ix)), '3200':np.flatnonzero((w>=3200)&(w<=3400))}
    out={'source':audit['commit'],'n_Items':len(y),'n_spectra':ra['n_spectra'],'n_canonical':len(set(g)),'n_chemical':len(set(cg)),
         'seeds':{'primary':PRIMARY,'alternate':ALT},'motif_order':mn,'motif_nonzero_Item_counts':np.count_nonzero(H,axis=0),'bands':{}}
    with d.threadpool_limits(1):
        for k,j in ii.items():
            F=X['full'][:,j];S,M=shape(F);mask=(w<w[j[0]]-28)|(w>w[j[-1]]+28)
            h={'grid':w[j],'repeatability':reps(S0[:,j],row,n)}
            for tag,G,seeds in [('strict',cg,PRIMARY),('strict_alternate',cg,ALT),('canonical',g,PRIMARY)]:
                if k!='1120' and tag=='canonical':continue
                h[tag]=splits(X,G,y,S,M,F,mask,D,H,seeds)
                print(k,tag,h[tag]['spectral']['Q2'],{a:round(z['delta_R2'],4) for a,z in h[tag]['contrasts'].items()},flush=True)
            out['bands'][k]=h
            d.dump(q.out,out)
    assert q.out.stat().st_size<=10_000_000

if __name__=='__main__':main()
