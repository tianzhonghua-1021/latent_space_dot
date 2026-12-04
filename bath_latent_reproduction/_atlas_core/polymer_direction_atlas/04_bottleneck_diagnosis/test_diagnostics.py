"""Checks for matched trace, kernel centering, smoothing, robust loss, and subset isolation."""
import numpy as np
from experiment import WEIGHTS,WS,READ,kernels,predict
from readout_stress import robust
from coverage_check import maximin

def main():
    rng=np.random.default_rng(1631)
    y=rng.normal(size=23);p=rng.normal(size=23)
    blocks=[]
    for w in WEIGHTS:
        T=rng.normal(size=(23,4));T-=T.mean(0)
        T*=np.sqrt(w/np.square(T).sum(axis=1).mean())
        blocks.append((T,T))
    for name,(K,J) in kernels(blocks,READ):
        np.testing.assert_allclose(K,J,atol=1e-10)
        np.testing.assert_allclose(K.mean(0),0,atol=1e-10)
        np.testing.assert_allclose(np.trace(K)/len(K),1,atol=1e-10)
        assert np.min(np.linalg.eigvalsh(K))>-1e-8
        P,T=predict(K,J,y,p,p,evaluate_fit=True)
        np.testing.assert_allclose(P,T,atol=1e-11)
        h=.12;s=.75
        expected=np.mean(y-s*p)+K@np.linalg.solve(K+h*np.eye(len(K)),y-s*p-np.mean(y-s*p))+s*p
        np.testing.assert_allclose(predict(K,J,y,p,p,al=[h],scale=[s])[0],expected,atol=1e-10)
    t=np.arange(21);x=np.arange(26.);D=abs(x[:,None]-x[None,:]);G=np.repeat(np.arange(13),2)
    D1=D.copy();D1[21:,:]=1e6;D1[:,21:]=1e6
    ord=maximin(D,t,G,False)
    assert set(ord)==set(G[t]) and len(set(ord))==len(ord)
    np.testing.assert_array_equal(ord,maximin(D1,t,G,False))
    h=np.linspace(-1,1,31)[:,None];y=2+0.5*h[:,0];y[-1]+=100
    assert abs(robust(h,[[0.]],y,.12)[0]-2)<.05
    print('PASS: kernel PSD and means, exact residual ridge, train-only subset coverage, robust loss')

if __name__=='__main__':main()
