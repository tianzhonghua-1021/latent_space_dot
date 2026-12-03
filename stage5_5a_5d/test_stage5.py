"""Gradient finite-difference validation and fold-safe statistic checks."""
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import core
import run

p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a=p.parse_args()
d=core.paths(a.source); j=run.loader_audit(a.source,d);assert j['matched_cohort']==124
with threadpool_limits(1):
    rng=np.random.default_rng(504);Z=rng.normal(size=(15,8));V=rng.normal(size=(3,8));y=rng.normal(size=15)
    K,J,g=core.e.rbf_matrices(Z,V,1.0)
    ref,dual=core.e.ridge_path(K,J,y,[.02])
    G=core.e.grad(Z,V,dual[:,0],g)
    np.testing.assert_allclose(core.krr(K,J,y)[:,2],core.e.ridge_path(K,J,y,[.1])[0][:,0],atol=1e-10)
    pd=lambda T:y.mean()+np.exp(-g*cdist(T,Z,'sqeuclidean'))@dual[:,0]
    m=np.stack([(pd(V+h)-pd(V-h))/(2e-6) for h in np.eye(8)*1e-6],axis=1)
    np.testing.assert_allclose(G,m,atol=5e-9)
    dx=rng.uniform(size=60);xx,yy=run.arr_rank(np.stack([dx,-dx],axis=1),dx,dx)
    assert np.max(abs(xx))<1e-12 and np.max(abs(yy))<1e-12
    assert core.route([.8,.9,.7,.1,.9])=='Ridge1'
    assert core.route([.3,.5,.6,.1,.6])=='HD RBF'
    assert core.route([.3,.5,.4,.3,.8])=='Active3'
    assert core.route([.3,.5,.4,.3,.6])=='HD Ridge'
    G=d['groups'];cg,n=core.neighborhood(G)
    assert n==0 and len(set(cg))==88
    for t,v in core.b.split(cg,5,981):
        assert not set(cg[t])&set(cg[v])
print('PASS: 4f4 source hashes/cohort, derivative finite differences, kernel equivalence, rank controls, router branches, strict split isolation')
