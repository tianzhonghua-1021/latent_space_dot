"""Prospective train-only maximin vs random coverage at the same group budget."""
from pathlib import Path
from collections import defaultdict
import argparse,json
import numpy as np
from experiment import HERE,d,b,q,geometry,kernels,predict,LEARN,DataStructs,Chem

FRACTIONS=(.4,.6,.8)
KINDS=('random','diverse')

def maximin(D,t,G,second):
    groups=np.unique(G[t]);idx=[t[G[t]==g] for g in groups]
    mat=np.array([[np.median(D[np.ix_(i,j)]) for j in idx] for i in idx])
    np.fill_diagonal(mat,0)
    k=np.argsort(mat.mean(0),kind='stable')[int(second)]
    chosen=[k];score=mat[k].copy()
    while len(chosen)<len(groups):
        score[chosen]=-np.inf
        k=int(np.argmax(score));chosen.append(k)
        score=np.minimum(score,mat[k])
    return groups[chosen]

def run(X,y,G,w,names,prior,D,seeds):
    out=defaultdict(list); M=defaultdict(list); ranstats=defaultdict(list)
    for seed in seeds:
        R=defaultdict(lambda:np.empty(len(y))); A=defaultdict(lambda:np.empty(len(y)))
        for j,(t,v) in enumerate(b.split(G,5,seed)):
            s=seed+37*(j+1); gs=np.unique(G[t])
            for rep in (0,1):
                order=[np.random.default_rng(s+rep*4957).permutation(gs),maximin(D,t,G,rep)]
                for z,z0 in zip(KINDS,order):
                    for f in FRACTIONS:
                        n=int(np.ceil(f*len(gs)));tr=t[np.isin(G[t],z0[:n])]
                        assert n==len(np.unique(G[tr])) and not set(G[tr])&set(G[v])
                        A[z,f,rep][v]=D[np.ix_(v,tr)].min(1)
                        ranstats[z,f].append(len(tr))
                        parts=geometry(X,y,G,w,names,tr,v,prior,compact=False,desc=False)['full']
                        for k,(K,J) in kernels(parts,LEARN,gammas=(1.,)):
                            R[z,k,f,rep][v]=predict(K,J,y[tr],prior[tr],prior[v],al=[.12],scale=[.75])[0]
        for k,r in R.items():out[k].append(r)
        for k,r in A.items():M[k].append(r)
    assert all(np.isfinite(x).all() for q in [out,M] for x in map(np.array,q.values()))
    return out,M,ranstats

def aggregate(h,y,G):
    O,M,N=h;_,ix=np.unique(G,return_inverse=True); n=len(set(ix))
    c=lambda x:np.bincount(ix,weights=x,minlength=n)
    w=np.random.default_rng(629572).multinomial(n,np.full(n,1/n),size=2000)
    bn=w@c(np.ones(len(y)));den=np.maximum(w@c(y*y)-(w@c(y))**2/bn,1e-12)
    def stat(d):
        v=float(d.mean());bs=(w@c(d))/bn
        return {'delta':v,'CI95':np.quantile(bs,[.025,.975])}
    out={}
    for f in FRACTIONS:
        key=f'{f:.1f}'
        D={k:np.concatenate([M[k,f,r] for r in (0,1)]).mean(0) for k in KINDS}
        Z=stat(D['diverse']-D['random'])
        out[key]={'mean_distance':{k:x.mean() for k,x in D.items()},'mean_distance_delta':Z,
                  'mean_train_records':{k:np.mean(N[k,f]) for k in KINDS},'models':{}}
        for m in LEARN:
            E={k:np.square(np.concatenate([O[k,m,f,r] for r in (0,1)])-y).mean(0) for k in KINDS}
            diff=E['random']-E['diverse'];z=w@c(diff)/den
            out[key]['models'][m]={'R2':{k:1-x.mean()/y.var() for k,x in E.items()},
                                   'delta_R2_diverse_minus_random':diff.mean()/y.var(),
                                   'delta_CI95':np.quantile(z,[.025,.975])}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','external','out'):p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    X,y,g,_,w,names,_=d.load(a.source); G,_=d.neighborhood(g)
    d.RDLogger.DisableLog('rdApp.*')
    assert len(y)==124 and len(set(G))==88 and d.pe.sha(a.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    fpgen=q.rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp=[fpgen.GetFingerprint(Chem.MolFromSmiles(z)) for z in g]
    D=1-np.array([DataStructs.BulkTanimotoSimilarity(z,fp) for z in fp])
    ref=json.loads((HERE.parent/'02_component_recovery'/'panel_data.json').read_text())['tests']
    with d.threadpool_limits(1):
        prior,_=d.tp.train_prior(d.ct.get_ext(a.external),g)
        result={}
        for mode in ('strict','strict_alt'):
            result[mode]=aggregate(run(X,y,G,w,names,prior,D,ref[mode]['seeds']),y,G)
            print(mode,result[mode],flush=True)
            d.dump(a.out,result)
if __name__=='__main__':main()
