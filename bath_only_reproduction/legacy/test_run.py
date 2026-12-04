"""Check that angle pairing is label-blind and kernel-grid predictions match direct Ridge."""
import sys
from pathlib import Path
import numpy as np
import unittest
import run


class Tests(unittest.TestCase):
    def test_fixed_axis(self):
        rng=np.random.default_rng(99)
        X=rng.normal(size=(48,2))
        X-=X.mean(0)
        # Orthogonalize columns to make a deterministic target direction.
        X[:,1]-=(X[:,0]@X[:,1])/(X[:,0]@X[:,0])*X[:,0]
        np.testing.assert_allclose(run.direction(X,X[:,0]),[1,0],atol=1e-12)

    def test_angle_uses_equal_distances_and_different_groups(self):
        z=np.array([[0.,0.],[1.,0.],[0.,1.],[0.,.3]])
        rows=run.angle_pairs(z,np.array([1.,0.]),np.array([0,1,2,3]),np.arange(4))
        target=next(q for q in rows if q[0]==0)
        self.assertEqual(target[1:3],(1,2))
        self.assertEqual(target[3:],(1.,0.))
        # Now the two usable neighbors belong to the same chemical cluster.
        self.assertFalse(any(q[0]==0 for q in run.angle_pairs(z,np.array([1.,0.]),np.array([0,1,1,3]),np.arange(4))))

    def test_grid_equals_direct_ridge(self):
        rng=np.random.default_rng(22)
        T=rng.normal(size=(16,5)); V=rng.normal(size=(5,5)); y=rng.normal(size=16)
        K=T@T.T; J=V@T.T
        actual=run.predict_grid(K,J,y)
        expected=np.column_stack([J@np.linalg.solve(K+np.eye(len(y))*a,y-y.mean())+y.mean() for a in run.ALPHAS])
        np.testing.assert_allclose(actual,expected,atol=1e-9)


if __name__=='__main__':unittest.main()
