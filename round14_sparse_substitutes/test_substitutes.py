import unittest
import numpy as np
from substitutes import EXT,BANDS,MAP_PEN,regression_errors,transform

class SubstituteTests(unittest.TestCase):
    def test_proxy_nominal_support_never_touches_targets(self):
        spacing=5.65;reach=26+2*spacing
        for lo,hi in EXT:
            self.assertTrue(all(hi+reach<a or lo-reach>b for a,b in BANDS.values()))

    def test_fast_pair_ranking_matches_explicit_ridge(self):
        rng=np.random.default_rng(915)
        F=rng.normal(size=(34,4));S=rng.normal(size=(34,5));Y=rng.normal(size=(34,3))
        t=np.arange(23);v=np.arange(23,34)
        L,U,_=transform(F,t,v);A,B,_=transform(S,t,v)
        score,*_=regression_errors(F,S,{'raw':Y},t,v)
        mu=Y[t].mean(0)
        norm=np.sqrt(Y[t].var(0).sum())
        for i in range(F.shape[1]):
            for j in range(S.shape[1]):
                T=np.column_stack([L[:,i],A[:,j]]);V=np.column_stack([U[:,i],B[:,j]])
                b=np.linalg.solve(T.T@T+len(t)*MAP_PEN*np.eye(2),T.T@(Y[t]-mu))
                loss=np.square(V@b+mu-Y[v]).sum()/len(v)/norm**2
                self.assertAlmostEqual(score[i,j],loss,places=11)

if __name__=='__main__':unittest.main()
