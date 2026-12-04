import unittest
import numpy as np
from experiment import diagnose

class TestDecomposition(unittest.TestCase):
    def test_schur_sum_and_orthogonal_rotations(self):
        rng=np.random.default_rng(718)
        T=[rng.normal(size=(30,n)) for n in (4,8,3)]
        T=[v-v.mean(0) for v in T]
        V=[rng.normal(size=(9,z.shape[1])) for z in T]
        y=rng.normal(size=30);y-=y.mean()
        M=[np.linalg.qr(rng.normal(size=(z.shape[1],z.shape[1])))[0] for z in T]
        z,d=diagnose(list(zip(T,V)),y,.7)
        zz,dd=diagnose([(t@m,v@m) for t,v,m in zip(T,V,M)],y,.7)
        np.testing.assert_allclose(z,zz,atol=1e-11)
        for b,c in zip(d,dd):
            for key in b['values']: np.testing.assert_allclose(b['values'][key],c['values'][key],atol=1e-10)
            np.testing.assert_allclose(b['cos'],c['cos'],atol=1e-10)
            self.assertLess(b['exact'],1e-10)

    def test_suppressor_and_small_weight_counterexample(self):
        # B=C-D is marginally orthogonal to y=C+D, but adds the missing D given C.
        rng=np.random.default_rng(718)
        train=np.linalg.qr(np.column_stack((np.ones(40),rng.normal(size=(40,3)))))[0][:,1:]*np.sqrt(40)
        test=rng.normal(size=(11,3))
        def build(z,scale=1.):
            C,D,E=z.T
            y=C+D
            return np.column_stack((.01*y+E,C-D))*scale,C[:,None],y
        X,C,y=build(train)
        U,V,yy=build(test)
        p,m=diagnose([(X,U),(C,V)],y,.01)
        def err(q):return ((q-yy)**2).mean()
        self.assertLess(abs(m[0]['cos']),.1)
        self.assertLess(err(p),.01*err(m[0]['values']['marginal_rank1']))
        # With a vanishing scale, the same rotation remains but the practical
        # contribution to held-out prediction vanishes under ridge.
        p,m=diagnose([(X*1e-5,U*1e-5),(C,V)],y,.01)
        self.assertLess(abs(m[0]['cos']),.1)
        self.assertLess(abs(err(p)-err(m[0]['values']['no_block'])),1e-5)

if __name__=='__main__': unittest.main()
