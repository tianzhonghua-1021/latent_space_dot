"""Exploratory continuous multiple-kernel learning by regularized GP evidence."""
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import benchmark as b
from data import load,neighborhood
from audits import dump
from extension import evaluate
KERNELS=('fullW','fullC','fullD','fineL','fineR','rdkitR','polymerR','chain35','chainT')
PRIOR=np.array([.4,.22,.15,.075,.075,.07,.07,.17,.12,.20])
def predict(B,y,strength):
    mats=np.stack([B[k][0] for k in KERNELS]+[np.eye(len(y))]); Q=np.stack([B[k][1] for k in KERNELS])
    y0=y.mean();ys=max(y.std(),1e-9);z=(y-y0)/ys
    x0=np.log(PRIOR)
    def fun(x):
        w=np.exp(x);M=np.einsum('k,kij->ij',w,mats)
        ch=cho_factor(M,lower=True,check_finite=False)
        a=cho_solve(ch,z,check_finite=False);Inv=cho_solve(ch,np.eye(len(y)),check_finite=False)
        G=.5*(Inv-np.outer(a,a));value=.5*(z@a)+np.log(ch[0].diagonal()).sum()+.5*strength*np.square(x-x0).sum()
        jac=w*np.einsum('kij,ij->k',mats,G)+strength*(x-x0)
        return value,jac
    res=minimize(fun,x0,jac=True,method='L-BFGS-B',bounds=[(-8,3)]*len(x0),options={'maxiter':100})
    if not np.isfinite(res.fun):raise RuntimeError('Invalid marginal likelihood solution')
    w=np.exp(res.x);C=np.einsum('k,kij->ij',w,mats)
    a=cho_solve(cho_factor(C,lower=True),z)
    return y0+ys*np.einsum('k,kij,j->i',w[:-1],Q,a),w,bool(res.success)
def run(X,y,g,w,names):
    s=[.3,2.,10.]; P={}
    weights=[]; state=[]
    for seed in b.SEEDS:
        pred={'anchor':np.zeros(len(y)),'learned_weights':np.zeros(len(y))}
        for f,(t,v) in enumerate(b.split(g,5,seed)):
            L=np.zeros((len(s),len(t))); LR=np.zeros((len(b.ALPHA),len(t)))
            for i,j in b.split(g[t],3,seed+1009*(f+1)):
                Q=b.batch(X,y,t[i],t[j],w,names)
                L[:,j]=np.stack([predict(Q,y[t[i]],q)[0] for q in s])
                LR[:,j]=b.paths(Q,y[t[i]])[b.LABELS.index('anchor')]
            q=s[np.argmin(np.square(L-y[t]).mean(1))]
            alpha=np.argmin(np.square(LR-y[t]).mean(1))
            D=b.batch(X,y,t,v,w,names)
            p,W,ok=predict(D,y[t],q);pred['learned_weights'][v]=p
            pred['anchor'][v]=b.paths(D,y[t])[b.LABELS.index('anchor'),alpha]
            weights.append(W.tolist());state.append(ok)
        P[seed]=pred
    return evaluate(P,y,g),{'columns':[*KERNELS,'noise'],'weights_by_fold':weights,'optimizer_success_count':sum(state),'n_folds':len(state)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args()
    X,y,g,ids,w,names,_=load(a.source);cg,_=neighborhood(g)
    with threadpool_limits(1):
        c,z=run(X,y,g,w,names);h,u=run(X,y,cg,w,names)
    dump(a.out/'continuous_weights.json',{'exploratory':True,'canonical':c,'chemical_blocks':h,'canonical_fold_models':z,'chemical_fold_models':u,
      'interpretation':'Relative weights learned within training only; correlated kernels make individual weights non-identifiable as causal or unique modality contributions.'})
if __name__=='__main__':main()
