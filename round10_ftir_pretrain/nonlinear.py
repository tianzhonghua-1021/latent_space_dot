"""Nonlinear denoising pretraining, with an identical random-weight control."""
import argparse
import json
from pathlib import Path
import numpy as np
import transfer as t

SEED=8045
EPOCHS=30
BS=192

def params(d):
    rng=np.random.default_rng(SEED)
    sizes=(d,128,32,128,d)
    return [p for a,b in zip(sizes[:-1],sizes[1:]) for p in
            ((rng.standard_normal((a,b))/np.sqrt(a)).astype('float32'),np.zeros(b,'float32'))]

def forward(P,H,stop=4):
    h=[H]
    for j in range(stop):
        A=h[-1]@P[2*j]+P[2*j+1]
        h.append(np.tanh(A) if j in (0,2) else A)
    return h

def masked(rng,H):
    cut=rng.integers(0,H.shape[1]-31,(len(H),6))
    M=np.zeros_like(H,dtype=bool)
    for k in range(cut.shape[1]):
        M[np.arange(len(H))[:,None],cut[:,k,None]+np.arange(32)]=True
    return M

def fit(H,q):
    P=params(H.shape[1]); rng=np.random.default_rng(SEED+1)
    q=q/q.sum()
    mu=np.average(H,axis=0,weights=q).astype('float32')
    Z=(H-mu).astype('float32')
    m=[np.zeros_like(v) for v in P]; v=[np.zeros_like(a) for a in P]
    steps=min(80,int(np.ceil(len(Z)/BS))); lc=[]; count=0
    for i in range(EPOCHS):
        loss=[]
        for _ in range(steps):
            Q=Z[rng.choice(len(Z),BS,p=q)]
            M=masked(rng,Q)
            h=forward(P,np.where(M,0,Q))
            W=np.where(M,1.,.2).astype('float32')
            E=h[-1]-Q
            loss.append(float((W*E*E).sum()/W.sum()))
            d=2*W*E/W.sum()
            G=[None]*len(P)
            for j in reversed(range(4)):
                if j in (0,2):d=d*(1-h[j+1]**2)
                G[2*j]=h[j].T@d+1e-5*P[2*j];G[2*j+1]=d.sum(0)
                d=d@P[2*j].T
            count+=1
            for j in range(len(P)):
                m[j]=.9*m[j]+.1*G[j];v[j]=.999*v[j]+.001*G[j]**2
                P[j]-=(.0016*(.5 if i>=20 else 1))*(m[j]/(1-.9**count))/(np.sqrt(v[j]/(1-.999**count))+1e-7)
        lc.append(float(np.mean(loss)))
    return P,mu,lc

def holdout(P,mu,H,w):
    V=(H-mu).astype('float32')
    M=masked(np.random.default_rng(1001),V)
    pred=forward(P,np.where(M,0,V))[-1]
    E=(V-pred)**2
    ans={'overall':float(np.sqrt(E[M].mean()))}
    for a,b in [(1120,1200),(1740,1800),(3200,3400)]:
        q=M&((w>=a)&(w<=b))[None,:]
        ans[str(a)]=float(np.sqrt(E[q].mean())) if np.any(q) else None
    return ans

def main():
    q=argparse.ArgumentParser()
    for k in ('source','corpus','external','out'):q.add_argument('--'+k,type=Path,required=True)
    a=q.parse_args()
    X,y,g,ids,w,names,_=t.load(a.source)
    S=np.load(a.corpus,allow_pickle=False)
    W=S['w']; mask=np.isin(w,W)
    assert np.array_equal(w[mask],W)
    X0=t.features(X['full'][:,mask]); A=S['spectra']; l=S['labels']
    P0=params(len(W))
    t.RDLogger.DisableLog('rdApp.*')
    cg,_=t.neighborhood(g); mods=t.old_modules(a.source)
    assert t.pe.sha(a.external)==t.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    prior,_=t.tp.train_prior(t.ct.get_ext(a.external),g)
    keep=('bath_pca','random_network','neural_masked')
    t.ADDED={k:{f'{k}_{m}':[('fullW',1),('chain35',.15),(f'{k}_{m}',.28)] for m in ('linear','RBF')} for k in keep}
    t.ALL={p:x for k in keep for p,x in t.ADDED[k].items()}
    rng=np.random.default_rng(2238); labs=np.unique(l)
    H=np.isin(l,rng.choice(labs,max(3,len(labs)//5),replace=False))
    out={'corpus':json.loads(str(S['audit'])),'seed':SEED,'seed_order':t.ct.FRESH,'epochs':EPOCHS,
         'architecture':[len(W),128,32,128,len(W)],'held_class_spectra':int(H.sum())}
    ref=json.loads((t.ROOT/'round3/weighted_fusion_results.json').read_text())
    with t.threadpool_limits(2):
        P,mu,curve=fit(A[~H],t.unique_scales(l[~H]))
        out['external_validation']={'trained':holdout(P,mu,A[H],W),'random':holdout(P0,mu,A[H],W)}
        out['train_masked_objective_by_epoch']=curve
        print(out['external_validation'],flush=True)
        P,mu,curve=fit(A,t.unique_scales(l))
        F={'neural_masked':forward(P,(X0-mu).astype('float32'),2)[-1],
           'random_network':forward(P0,(X0-mu).astype('float32'),2)[-1]}
        support=np.max(X0@A.T/len(W),axis=1)
    with t.threadpool_limits(1):
        for k,G in [('canonical',g),('chemical',cg)]:
            p,diag=t.evaluate(X,y,G,w,names,mods,prior,X0,F,support)
            rr=ref[k]['plot_inputs']
            assert np.array_equal(rr['id'],ids) and np.allclose(rr['y'],y)
            assert np.allclose(p['locked'],rr['prediction_by_seed']['blend_0.3'],rtol=1e-8,atol=1e-8)
            out[k]={'metrics':t.compare(p,y,G),'diagnostics':diag,'vs_random':t.compare(
                {'random_network':p['random_network'],'neural_masked':p['neural_masked']},y,G)['neural_masked']}
            t.dump(a.out,out)

if __name__=='__main__':main()
