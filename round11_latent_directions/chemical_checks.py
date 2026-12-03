"""Check peak sign conventions, influence concentration and conditional rank."""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import directions as z

def band_signal(X,w,a,b,kind):
    I=(w>=a)&(w<=b);x=X[:,I];f=(w[I]-w[I][0])/(w[I][-1]-w[I][0])
    u=X[:,(w>=a-18)&(w<a)].mean(1)
    v=X[:,(w>b)&(w<=b+18)].mean(1)
    D=x-u[:,None]*(1-f)-v[:,None]*f
    if kind=='raw':return x.mean(1)
    if kind=='positive':return np.maximum(D,0).mean(1)
    return D.mean(1)

def chemical_check(X,w,M,g,G):
    S=X['full']; ester=M['ester']>0; amide=(M['amide']>0)&~ester; non=~ester&~amide
    # Aggregate equal chemical groups for a spectrum envelope, not raw rows
    I=(w>=1580)&(w<=1840)
    C={}
    for k,m in [('ester',ester),('amide_no_ester',amide),('non_ester_non_amide',non)]:
        U=np.array([S[(G==j)&m][:,I].mean(0) for j in np.unique(G[m])])
        C[k]={'n_items':int(m.sum()),'n_clusters':len(U),'quartiles':np.quantile(U,[.25,.50,.75],axis=0)}
    checks={}
    for a,b in [(1710,1785),(1720,1750),(1730,1790),(1740,1800),(1750,1810)]:
        r={}
        for mode in ['raw','positive','signed']:
            v=band_signal(S,w,a,b,mode)
            for k,x in [('ester',M['ester']),('amide',M['amide'])]:
                r[k+'_'+mode]=z.rank_group_ci(v,x,G)
        checks[f'{a}-{b}']=r
    return {'spectra':{'w':w[I],'curves':C},'carbonyl_variants':checks}

def residual_checks(X,y,g,w,names,E,H,prior):
    dest={k:[] for k in ['RDKit','Pretrained','Chain']}
    goal=['fingerprint_1120','carbonyl_1740','OH_NH_3200','Fine 1500-1800 Area','Fine 3100-3600 Area']
    Z={k:[] for k in goal}
    O=[]
    for seed in z.ct.FRESH:
        res={k:np.full(len(y),np.nan) for k in goal}; rs={k:np.zeros(len(y)) for k in dest}; qa=np.zeros(len(y))
        for t,v in z.b.split(g,5,seed):
            D=z.cached_views(X,t,v)
            A,B=z.b.transform(H,t,v)[:2]
            K,J=z.b.kernel(A,B,'linear')
            for j in goal:
                sig=E[j]; ix=np.flatnonzero(np.isfinite(sig[t]))
                res[j][v]=sig[v]-z.fit(K[np.ix_(ix,ix)],J[:,ix],sig[t][ix],.55)
            for j,view,mode in [('RDKit','rdkit','linear'),('Pretrained','polymer','linear'),('Chain','chain',1)]:
                U,V=D[view]; U,V=z.linear_basis(U,V,A,B)
                K0,J0=z.b.kernel(U,V,mode)
                # Fit to residual unexplained by explicit motifs using a training
                # group-deleted motif prediction on the same fixed kernel.
                pr0,pr1=z.fit_held_training_groups(K,J,(y-prior)[t],.55,g[t])
                rs[j][v]=z.fit(K0,J0,(y-prior)[t]-pr0,.55)
                qa[v]=(y-prior)[v]-pr1
        O.append(qa)
        for k in rs:dest[k].append(rs[k])
        for k in res:Z[k].append(res[k])
    p={}
    for k,r in dest.items():
        m=np.mean(r,axis=0)
        p[k]={j:z.rank_group_ci(m,np.mean(v,axis=0),g) for j,v in Z.items()}
        p[k]['unexplained_CO2']=z.rank_group_ci(m,np.mean(O,axis=0),g)
    return p

def concentration(X,y,g,w,names,E,tgt,view,mode):
    T=E[tgt];P=[];exclude=[]
    for seed in z.ct.FRESH:
        Q=np.zeros(len(y))
        for t,v in z.b.split(g,5,seed):
            Z,U=z.cached_views(X,t,v)[view];K,J=z.b.kernel(Z,U,mode)
            ok=np.flatnonzero(np.isfinite(T[t])); Q[v]=z.fit(K[np.ix_(ok,ok)],J[:,ok],T[t][ok],.55)
        P.append(Q)
    P=np.array(P)
    # Rank groups by how much of the endpoint's total variance they account for.
    finite=np.isfinite(T); mu=np.nanmean(T)
    clusters=sorted(np.unique(g[finite]),key=lambda k:-np.square(T[(g==k)&finite]-mu).sum())
    for n in [0,1,3]:
        keep=finite&~np.isin(g,clusters[:n])
        raw=z.q2(T[keep],P[:,keep],g[keep])
        exclude.append({'n_removed_in_diagnostic':n,'n_kept':int(keep.sum()),
                        'removed_fraction_of_full_endpoint_SS':np.square(T[finite&~keep]-mu).sum()/np.square(T[finite]-mu).sum(),
                        **raw})
    return exclude

def main():
    c=argparse.ArgumentParser(description=__doc__)
    for k in ['source','external','out']:c.add_argument('--'+k,required=True,type=Path)
    a=c.parse_args();z.RDLogger.DisableLog('rdApp.*')
    X,y,g,ids,w,names,_=z.load(a.source);E=z.all_endpoints(X,w,names);M,H=z.motif_density(g)
    assert z.pe.sha(a.external)==z.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    with z.threadpool_limits(1):
        cg,_=z.neighborhood(g);prior,_=z.tp.train_prior(z.ct.get_ext(a.external),g)
        o=chemical_check(X,w,M,g,cg)
        o['conditional_property_directions']=residual_checks(X,y,cg,w,names,E,H,prior)
        o['variance_concentration']={k:concentration(X,y,cg,w,names,E,k,v,1) for k,v in
           [('OH_NH_3200','rdkit'),('fingerprint_1120','chain'),('Fine 1500-1800 Area','structure')]}
        z.dump(a.out,o)
if __name__=='__main__':main()
