import unittest
import numpy as np
from threadpoolctl import threadpool_limits
import benchmark as b
from audits import permute
class Tests(unittest.TestCase):
    def test_no_group_leakage(self):
        g=np.repeat(np.arange(19),[1,2,3,2,1,1,2,1,2,3,1,1,2,1,3,1,3,2,1])
        a=b.split(g,5,42)
        self.assertTrue(np.array_equal(np.sort(np.concatenate([s[1] for s in a])),np.arange(len(g))))
        for t,v in a:self.assertFalse(set(g[t]) & set(g[v]))
    def test_y_and_shape_isolation(self):
        rng=np.random.default_rng(9);X={k:rng.normal(size=(30,64)) for k in b.KEYS}
        X['fine'][0,0]=np.nan;X['chain'][:2]=np.nan;w=np.linspace(650,4000,64)
        y=rng.normal(size=30);Y=y.copy();Y[21:]+=99
        names={'chain':['N3_x']*64}
        t=np.arange(21);v=np.arange(21,30)
        with threadpool_limits(1):
            Z=b.paths(b.batch(X,y,t,v,w,names),y[t]);W=b.paths(b.batch(X,Y,t,v,w,names),Y[t])
        self.assertTrue(np.isfinite(Z).all())
        np.testing.assert_allclose(W,Z)
    def test_group_permutation_preserves_patterns(self):
        rng=np.random.default_rng(9);Y=np.arange(13.)**2;g=np.repeat(np.arange(7),[1,2,1,2,1,3,3])
        O=permute(Y,g,rng)
        for s in [1,2,3]:
            self.assertEqual(sorted(tuple(Y[g==j]) for j in np.unique(g) if (g==j).sum()==s),
                sorted(tuple(O[g==j]) for j in np.unique(g) if (g==j).sum()==s))
