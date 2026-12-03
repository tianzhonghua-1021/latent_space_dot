"""Separate test: choose a two-feature proxy for the lost CO2 signal, not for spectral reconstruction."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
import substitutes as s
from substitutes import d,BANDS,IN_FEAT

LAM=.10
PRIOR=.50
SHRINK=.75

def base(Z,prior,G,t,v,removed):
    X=Z['X']; w=Z['w']; mask=(w<BANDS[removed][0]-28)|(w>BANDS[removed][1]+28) if removed else np.ones(len(w),bool)
    # Identical outside spectral+structure kernel when fitting the pair or drop arm.
    A,B,_=s.transform(X['full'][:,mask],t,v)
    W,J=d.b.kernel(A,B,'linear')
    A,B=d.b.transform(X['chain'],t,v,mincov=.55)[:2];C,D=d.b.kernel(A,B,1)
    A,B=d.b.transform(X['rdkit'],t,v)[:2];R,S=d.b.kernel(A,B,'linear')
    target=Z['y'][t]-PRIOR*prior[t]
    p,q=d.fit_held_training_groups((W+.15*C+.10*R)/1.25,(J+.15*D+.10*S)/1.25,target,LAM,G[t])
    return p+PRIOR*prior[t],q+PRIOR*prior[v]

def select(Z,prior,G,F,S,t,ss,removed):
    J=[];ok1=[];ok2=[]
    for a,b in d.b.split(G[t],3,ss):
        tr=t[a];te=t[b]
        t0,t1=base(Z,prior,G,tr,te,removed)
        y=Z['y']; E=np.zeros(len(y)); E[tr]=y[tr]-t0; E[te]=y[te]-t1
        P,_,_,v,w=s.regression_errors(F,S,{'Y':E[:,None]},tr,te)
        J.append(P);ok1.append(v);ok2.append(w)
    A=np.mean(J,axis=0);A[~(np.all(ok1,axis=0)[:,None]&np.all(ok2,axis=0)[None,:])]=np.inf
    assert np.isfinite(A).any()
    i,j=np.unravel_index(A.argmin(),A.shape)
    return i,j

def evaluate(Z,prior,G):
    obs=Z['y']; n0=sum(not k.startswith('Chain:') for k in Z['sl'])
    S=Z['S'][:,:n0]
    p={k:[] for k in ['measured',*[b+'_'+z for b in BANDS for z in ['drop','exterior','interior']]]}
    pick={b:{z:Counter() for z in ['exterior','interior']} for b in BANDS}
    for seed in d.ct.FRESH:
        D={k:np.full(len(obs),np.nan) for k in p}
        for j,(t,v) in enumerate(d.b.split(G,5,seed)):
            _,D['measured'][v]=base(Z,prior,G,t,v,None)
            for b in BANDS:
                A,B=base(Z,prior,G,t,v,b);D[b+'_drop'][v]=B; residual=obs[t]-A
                for arm,F,names in [('exterior',Z['E'],Z['nl']),('interior',Z['I'][b],[b+':'+k for k in IN_FEAT])]:
                    l,k=select(Z,prior,G,F,S,t,seed+23*(j+1),b)
                    pick[b][arm].update([names[l]+' + '+Z['sl'][k]])
                    tr,te,_=s.transform(np.column_stack([F[:,l],S[:,k]]),t,v)
                    M=tr@tr.T;N=te@tr.T
                    _,pred=d.fit_held_training_groups(M,N,residual,s.MAP_PEN*len(t),G[t])
                    D[b+'_'+arm][v]=B+SHRINK*pred
        for k,V in D.items():
            assert np.isfinite(V).all();p[k].append(V)
        print(seed,d.b.r2(obs,D['1120_exterior']),flush=True)
    P={k:np.stack(V) for k,V in p.items()}
    out={}
    for b in BANDS:
        q={k:P[k] for k in [b+'_drop','measured',b+'_exterior',b+'_interior']}
        out[b]={'vs_drop':d.compare(q,obs,G),
                'vs_measured':d.compare({'measured':P['measured'],b+'_exterior':P[b+'_exterior'],b+'_interior':P[b+'_interior']},obs,G),
                'choices':{k:dict(v.most_common()) for k,v in pick[b].items()}}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','external','out']:p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();d.RDLogger.DisableLog('rdApp.*')
    assert d.pe.sha(a.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    with d.threadpool_limits(1):
        Z=s.row_data(s.get_spectral(a.source));g=Z['g'];c,_=d.neighborhood(g)
        prior,_=d.tp.train_prior(d.ct.get_ext(a.external),g)
        result={'method':'fixed Ridge with training-group-excluded baseline residual, two features selected against inner held-out residuals',
                'parameters':{'ridge':LAM,'prior':PRIOR,'shrinkage':SHRINK},'seeds':d.ct.FRESH}
        for k,G in [('canonical',g),('chemical',c)]:
            result[k]=evaluate(Z,prior,G)
            d.dump(a.out,result)
if __name__=='__main__':main()
