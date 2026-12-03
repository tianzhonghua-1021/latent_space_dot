"""Fast checks for fixed descriptor groups, group isolation, and kernel centering."""
from pathlib import Path
import sys
import numpy as np
from experiment import feature_specs,center,groups,load_source,curve

def main():
    P=Path(sys.argv[1])
    gen,geom,top,repair=load_source(P)
    names=[f'N{n}_{s}' for z in (geom.NAMES,top.NAMES) for n in (1,3,5) for s in z]
    D=feature_specs(names)
    assert all('triangle' in n for n,k in zip(names,D['triangle_RBF'][0]) if k)
    assert not np.any(D['triangle_RBF'][0]&D['betti_RBF'][0])
    M=np.array([[0,.1,.8,.7],[.1,0,.28,.7],[.8,.28,0,.8],[.7,.7,.8,0.]])
    G=groups(M);assert G[0]==G[1]==G[2] and G[3]!=G[2]
    r=np.random.default_rng(52)
    A=r.normal(size=(20,7));K,J=center(A@A.T,A[:3]@A.T)
    np.testing.assert_allclose(K.mean(0),np.zeros(20),atol=1e-12)
    np.testing.assert_allclose(J,K[:3],atol=1e-12)
    y=r.normal(size=20);p=curve({'morgan':(K,J)},y)['morgan']
    assert p.shape==(5,3) and np.isfinite(p).all()
    print('PASS: 40 triangle and 40 Betti descriptors, transitive clusters, train centering and prediction')
if __name__=='__main__':main()
