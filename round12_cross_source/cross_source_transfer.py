"""Cross-source invariant linear spectral metric, evaluated without external CO2 labels."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'round11_latent_directions'),str(ROOT/'round10_ftir_pretrain')]
import fixed_directions as f
import directions as d
from corpus import cells
from prepare import features

ARMS=['pca','identity','invariant']
W=.14

def groups(i,s,m):
    P=cells(i,s,m)
    return {k:C for k,C in P.items() if len({key.split(' | ')[0] for key in C})>=2}

def fit_basis(x,identity,src,mode,n=8):
    G=groups(identity,src,mode)
    assert len(G)>=n+1, (len(G),n)
    w=np.zeros(len(x)); k=len(G)
    for C in G.values():
        sources={key.split(' | ')[0] for key in C}
        for q,j in C.items():
            inst=q.split(' | ')[0]
            w[j]=1/k/len(sources)/sum(t.split(' | ')[0]==inst for t in C)/len(j)
    assert np.isclose(w.sum(),1)
    mu=w@x; X=x-mu; cov=(X*w[:,None]).T@X
    q=min(48,x.shape[1],int((w>0).sum())-1)
    L,U=eigh(cov,subset_by_index=(x.shape[1]-q,x.shape[1]-1))
    up=U[:,::-1]; std=np.sqrt(np.maximum(L[::-1]+.12*max(L),1e-9))
    P=up/std[None,:]
    Z=X@P
    B=np.zeros((q,q)); S=B.copy(); N=B.copy()
    for C in G.values():
        J={s:Z[a].mean(0) for s,a in C.items()}
        per_source={k:np.mean([v for s,v in J.items() if s.split(' | ')[0]==k],axis=0)
                    for k in {s.split(' | ')[0] for s in C}}
        center=np.mean(list(per_source.values()),axis=0)
        B+=np.outer(center,center)/len(G)
        m=len(per_source)
        for s,h in per_source.items():
            S+=np.outer(h-center,h-center)/len(G)/m
            parts=[a for label,a in C.items() if label.split(' | ')[0]==s]
            for a in parts:
                A=Z[a]-Z[a].mean(0)
                N+=(A.T@A)/len(a)/len(parts)/m/len(G)
    ridge=np.eye(q)*.30
    basis={'pca':up[:,:n]}
    for k,V in [('identity',N+ridge),('invariant',N+ridge+2*S)]:
        L,U=eigh(B,V,subset_by_index=(q-n,q-1))
        R=P@U[:,::-1];basis[k]=R
    return mu,basis,{'n_identity_with_multiple_libraries':len(G),'n_training_rows':int((w>0).sum()),
                     'effective_rows_for_squared_weights':float(1/(w@w))}

def evaluation_identity(A,i,s,m):
    """Hold out nominal identities completely, test distance to reference cell means of those identities from a different library."""
    G=groups(i,s,m);K=np.array(sorted(G));n=min(8,max(3,len(K)//2))
    folds=np.random.default_rng(8221).permutation(K)
    D={k:[] for k in ARMS}
    for test in np.array_split(folds,3):
        keep=~np.isin(i,test);query=np.isin(i,test)
        if len(groups(i[keep],s[keep],m[keep]))<n+1 or len(test)<2:continue
        mu,V,_=fit_basis(A[keep],i[keep],s[keep],m[keep],n)
        X=A[query];C=groups(i[query],s[query],m[query])
        units=[(name,tag.split(' | ')[0],X[j].mean(0)) for name,S in C.items() for tag,j in S.items()]
        id=np.array([v[0] for v in units]);src=np.array([v[1] for v in units]); Q=np.stack([v[2] for v in units])
        for k in ARMS:
            # Keep learned relative coordinate scaling; no validation rescaling.
            F=(Q-mu)@V[k]; M=cdist(F,F,'cosine')
            allowed=(src[:,None]!=src[None,:]); positive=(id[:,None]==id[None,:])&allowed
            negative=(id[:,None]!=id[None,:])&allowed
            has=positive.any(1)&negative.any(1)
            pred=np.argmin(np.where(allowed,M,np.inf),axis=1)
            D[k].append({'n_query_cells':int(has.sum()),'n_identities':int(len(set(id[has]))),
                         'macro_identity_top1':float(np.mean([np.mean(id[pred[has&(id==a)]]==a) for a in np.unique(id[has])])),
                         'median_same_distance':float(np.median(M[positive])),
                         'median_diff_distance':float(np.median(M[negative]))})
    return D

def evaluation_source(A,i,s,m):
    """Hold out an entire library; training snapshots only provide reference prototypes."""
    out=[]
    for source in sorted(set(s)):
        t=s!=source;v=~t
        G=groups(i[t],s[t],m[t]); N=min(8,len(G)-1)
        if N<4:continue
        common=sorted(k for k in G if np.sum(v&(i==k))>=3)
        if len(common)<3:continue
        mu,E,info=fit_basis(A[t],i[t],s[t],m[t],N)
        T=A[t]; X=np.array([np.mean([T[j].mean(0) for j in G[k].values()],axis=0) for k in common])
        Q=np.array([A[v&(i==k)].mean(0) for k in common])
        score={}
        for k,U in E.items():
            V=(Q-mu)@U; W=(X-mu)@U
            S=cdist(V,W,'cosine')
            score[k]=float(np.mean(S.argmin(axis=1)==np.arange(len(Q))))
        out.append({'source':source,'n_matched_identities':len(common),'top1':score})
    return out

def nested_with_separate(X,y,g,w,names,mods,prior):
    """Evaluate both replacement of the R11 branch and adding an independent
    candidate while retaining the original R11 branch."""
    names_r=['locked','axis_plus_tail','R11_separate_invariant']
    names_r += [k for k in f.SET if k.startswith(('R11_plus_','external_'))]
    original=d.b.batch
    p={k:[] for k in names_r}
    try:
        d.b.batch=f.restore(original,prior,g)
        for seed in d.ct.FRESH:
            R={k:np.full(len(y),np.nan) for k in p}
            for j,(t,v) in enumerate(d.b.split(g,5,seed)):
                si=seed+37*(j+1); I={}
                d.wf.PRESETS=d.OLD|f.SET
                for a,c in d.b.split(g[t],3,si+1009):
                    Z=d.wf.paths(X,y,g,w,names,t[a],t[c],mods,prior,si)
                    for k,M in Z.items():I.setdefault(k,np.zeros((len(M),len(t))))[:,c]=M
                Q=d.wf.paths(X,y,g,w,names,t,v,mods,prior,si)
                for k in R:
                    ex=[] if k=='locked' else (['axis_plus_tail','external_invariant'] if k=='R11_separate_invariant' else [k])
                    d.wf.PRESETS=d.OLD|{a:f.SET[a] for a in ex}
                    key=['ref',*d.wf.PRESETS]
                    out,_=d.wf.select({a:I[a] for a in key},{a:Q[a] for a in key},y[t],j)
                    R[k][v]=out['blend_0.3']
            for k,q in R.items():
                assert np.isfinite(q).all()
                p[k].append(q)
            print(seed,{k:round(d.b.r2(y,R[k]),5) for k in ('locked','axis_plus_tail','R11_separate_invariant')},flush=True)
    finally:
        d.b.batch=original;d.wf.PRESETS=d.OLD
    return {k:np.stack(V) for k,V in p.items()}

def run_bath(X,y,g,w,names,mods,prior,emb):
    # Same original R3, same R11 branch, plus isolated external ablations.
    origin=f.restore
    compat=f.SET.copy()
    f.SET={'axis_plus_tail':compat['axis_plus_tail']}
    for k in ARMS:
        f.SET['external_'+k]=[('fullW',1),('chain35',.15),('external_'+k,.28)]
        f.SET['R11_plus_'+k]=[('fullW',1),('chain35',.15),('full_co2_axis',W),('tail8',W),('external_'+k,.14)]
    def extended(original,prior,groups):
        reg=origin(original,prior,groups)
        def call(X,y,t,v,w,names):
            z=reg(X,y,t,v,w,names)
            for k,Z in emb.items():
                T,V,_=d.b.transform(Z,t,v)
                z['external_'+k]=d.b.kernel(T,V,'linear')
            return z
        return call
    f.restore=extended
    try:
        return nested_with_separate(X,y,g,w,names,mods,prior)
    finally:
        f.restore=origin;f.SET=compat

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['source','corpus','external','out']:p.add_argument('--'+key,required=True,type=Path)
    z=p.parse_args()
    d.RDLogger.DisableLog('rdApp.*')
    F=np.load(z.corpus,allow_pickle=False)
    A,i,s,m,wave=[F[k] for k in ['ftir','identity','source','mode','wave']]
    G=groups(i,s,m); support=sorted(G)
    audit=json.loads(str(F['audit']))
    n_sources=lambda k:len({t.split(' | ')[0] for t in G.get(k,{})})
    audit['validated_nominal_identity_source_counts']={k:n_sources(k) for k in support}
    audit['priority_nominal_identities_multisource_libraries']={k:n_sources(k) for k in ['PVA','PLA','PA6','PA66','PAN']}
    audit['n_cross_source_eligible_identity']=len(G)
    result={'audit':audit,'note':'Source alignment is by nominal repeat chemistry, not specimen ID, and sources include sample-state differences. Same old Bath outcome data.'}
    if len(G)<9:
        result['blocked']='Too few exact nominal material labels with at least two independent library labels and three rows per cell.'
        d.dump(z.out,result);return
    X,y,g,ids,w,names,_=d.load(z.source);bm=np.isin(w,wave)
    assert np.array_equal(w[bm],wave)
    assert d.pe.sha(z.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    R3=json.loads((ROOT/'round3/weighted_fusion_results.json').read_text())
    R11=json.loads((ROOT/'round11_latent_directions/fixed_final.json').read_text())
    with d.threadpool_limits(1):
        result['external_unseen_identity_cells']=evaluation_identity(A,i,s,m)
        result['external_held_library']=evaluation_source(A,i,s,m)
        mu,V,q=fit_basis(A,i,s,m);result['basis_audit']=q
        H=features(X['full'][:,bm]); emb={k:(H-mu)@V[k] for k in ARMS}
        subset=np.isin(i,support); pool=A[subset]
        neighbor=np.max(H@pool.T/H.shape[1],axis=1)
        result['Bath_external_spectral_cosine_quantiles']=np.quantile(neighbor,[0,.1,.5,.9,1])
        result['n_Bath_items_max_cosine_below_0_8']=int(np.sum(neighbor<.8))
        d.dump(z.out,result)
        print('corpus fit',q,'priority',audit['priority_nominal_identities_multisource_libraries'],flush=True)
        c,_=d.neighborhood(g);prior,_=d.tp.train_prior(d.ct.get_ext(z.external),g)
        mods=d.old_modules(z.source)
        for k,groups_ in [('canonical',g),('chemical',c)]:
            P=run_bath(X,y,groups_,w,names,mods,prior,emb)
            y0=R3[k]['plot_inputs']
            assert np.array_equal(y0['id'],ids) and np.allclose(y0['y'],y)
            assert np.allclose(P['locked'],y0['prediction_by_seed']['blend_0.3'],atol=1e-8,rtol=1e-8)
            assert np.allclose([d.b.r2(y,q) for q in P['axis_plus_tail']],R11[k]['arms']['axis_plus_tail']['by_seed_r2'],atol=1e-8)
            cmp={a:P[a] for a in ['locked','axis_plus_tail',*[f'external_{z}' for z in ARMS],*[f'R11_plus_{z}' for z in ARMS]]}
            comp={a:cmp[a] for a in ['axis_plus_tail',*[f'R11_plus_{z}' for z in ARMS]]}
            cmp['R11_separate_invariant']=P['R11_separate_invariant'];comp['R11_separate_invariant']=P['R11_separate_invariant']
            result[k]={'vs_R3':d.compare(cmp,y,groups_),'vs_R11':d.compare(comp,y,groups_),
                       'matched_R11_aligned_vs_PCA':d.compare({'R11_plus_pca':P['R11_plus_pca'],'R11_plus_invariant':P['R11_plus_invariant']},y,groups_)['R11_plus_invariant']}
            d.dump(z.out,result)
if __name__=='__main__':main()
