"""Exploratory controls for the highlighted IR direction; not independent validation."""
from pathlib import Path
import argparse
import numpy as np
from threadpoolctl import threadpool_limits
import benchmark as b
import latent_analysis as la
from data import load,neighborhood
from audits import dump
from extension import fitpath,evaluate
def build(X,y,t,v,w,names):
    B=b.batch(X,y,t,v,w,names)
    T,V,j=b.transform(X['full'],t,v,mincov=.75); q=(w[j]>=3200)&(w[j]<=3400)
    actual=T[:,q]; other=V[:,q]
    if q.sum()>0:
        pc=np.linalg.svd(actual,full_matrices=False)[2][0]
        B['pc3200']=b.kernel(actual@pc[:,None],other@pc[:,None],'linear')
        for s in range(8):
            v0=np.random.default_rng(518+s).normal(size=q.sum())
            B[f'random{s}']=b.kernel(actual@v0[:,None],other@v0[:,None],'linear')
    else:
        for l in ['pc3200']+[f'random{s}' for s in range(8)]:B[l]=B['axis3200']
    return B
def directions(X,y,g,w,names,conditional=False):
    base=[('fullW' if conditional else 'omit3200',1),('chain35',.1)]
    D={'base':base,'ridge1':base+[('axis3200',.2)],'full_window':base+[('band3200',.2)],'pca1':base+[('pc3200',.2)]}
    D.update({f'random{s}':base+[(f'random{s}',.2)] for s in range(8)})
    P={}
    for seed in b.SEEDS:
        P[seed]={q:np.zeros(len(y)) for q in D}
        for f,(t,v) in enumerate(b.split(g,5,seed)):
            O=np.zeros((len(D),len(b.ALPHA),len(t)))
            for i,j in b.split(g[t],3,seed+1009*(f+1)):
                O[:,:,j]=fitpath(build(X,y,t[i],t[j],w,names),y[t[i]],D)
            alpha=np.argmin(np.square(O-y[t]).mean(2),axis=1)
            Q=fitpath(build(X,y,t,v,w,names),y[t],D)
            for i,k in enumerate(D):P[seed][k][v]=Q[i,alpha[i]]
    out=evaluate(P,y,g); out['ridge_vs_full_window']=evaluate({s:{'full':p['full_window'],'ridge':p['ridge1']} for s,p in P.items()},y,g)['ridge']
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args()
    X,y,g,ids,w,names,_=load(a.source); d=b.split(g,5,42);cg,_=neighborhood(g)
    with threadpool_limits(1):
        for guard in [False,True]:
            k='latent_analysis.json' if guard else 'latent_unclipped_sensitivity.json'
            dump(a.out/k,la.run(X,y,g,d,42,w,names,guard=guard))
        dump(a.out/'direction_controls.json',{'exploratory_only':True,'canonical':directions(X,y,g,w,names),
          'chemical_blocks':directions(X,y,cg,w,names),
          'intact_baseline_canonical':directions(X,y,g,w,names,conditional=True),
          'intact_baseline_chemical_blocks':directions(X,y,cg,w,names,conditional=True),
          'claim_limit':'Post-screening one-band audit on already-explored cohort. Affirms neither independent replication nor multiplicity-adjusted direction superiority.'})
if __name__=='__main__':main()
