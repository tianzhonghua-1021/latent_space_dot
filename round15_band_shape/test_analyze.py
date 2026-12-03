"""Focused numerical smoke tests: amplitude invariance, no leakage, model contrasts."""
import unittest
import numpy as np
from analyze import shape, crossfit, summarize, ARMS

class Audit(unittest.TestCase):
    def test_shape(self):
        rng=np.random.default_rng(9)
        A=rng.normal(size=(12,16));k=np.linspace(0,1,16)
        p,_=shape(A)
        q,_=shape(A*np.arange(1,13)[:,None]+.4+k)
        np.testing.assert_allclose(p,q,atol=1e-12)
        self.assertTrue(np.all(np.isfinite(shape(np.zeros((2,16)))[0])))

    def test_map_excludes_group_and_outer_test(self):
        rng=np.random.default_rng(29)
        X={k:rng.normal(size=(16,6)) for k in ('rdkit','polymer','chain')}
        S=rng.normal(size=(16,4));G=np.repeat(np.arange(8),2)
        t=np.arange(12);v=np.arange(12,16)
        A,B=crossfit(X,S,G,t,v)
        S[v]+=50
        C,D=crossfit(X,S,G,t,v)
        np.testing.assert_allclose(A,C);np.testing.assert_allclose(B,D)
        S[:2]+=12
        E,_=crossfit(X,S,G,t,v)
        np.testing.assert_allclose(E[:2],A[:2])
        self.assertGreater(np.max(np.abs(E[2:]-A[2:])),.01)

    def test_score_sign(self):
        y=np.linspace(-2,1,16)
        P={k:np.tile(y+.1,(5,1)) for k in ARMS};P['base']+=.2
        e=np.ones((5,16));G=np.repeat(np.arange(8),2)
        r=summarize(G,y,P,e,e,e)
        c=r['contrasts']['real-base']
        self.assertGreater(c['CI95_fixed_OOF'][0],0)
        self.assertAlmostEqual(c['delta_R2'],r['metrics']['real']['R2']-r['metrics']['base']['R2'])
        self.assertEqual(r['spectral']['Q2'],0.)

if __name__=='__main__': unittest.main()
