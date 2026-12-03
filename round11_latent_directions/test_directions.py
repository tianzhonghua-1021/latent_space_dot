import unittest
import numpy as np
from directions import fit_held_training_groups,top_pcs

class DirectionTests(unittest.TestCase):
    def test_kernel_group_deletion_matches_direct_refit(self):
        rng=np.random.default_rng(5)
        Z=rng.normal(size=(15,3));K=Z@Z.T;g=np.arange(15)//3;Y=rng.normal(size=(15,2))
        fitted,_=fit_held_training_groups(K,K,Y,.4,g)
        for j in range(5):
            t=np.flatnonzero(g!=j);v=np.flatnonzero(g==j)
            A=np.block([[K[np.ix_(t,t)]+.4*np.eye(len(t)),np.ones((len(t),1))],
                        [np.ones((1,len(t))),np.zeros((1,1))]])
            c=np.linalg.solve(A,np.vstack([Y[t],[0,0]]))
            np.testing.assert_allclose(fitted[v],K[np.ix_(v,t)]@c[:-1]+c[-1],atol=1e-12)

    def test_retained_tail_orthogonal_to_removed_train_axes(self):
        rng=np.random.default_rng(31);T=rng.normal(size=(50,14));V=rng.normal(size=(9,14))
        H,_=top_pcs(T,V)
        U,W=top_pcs(T,V,tail=True)
        self.assertEqual(U.shape,T.shape); self.assertEqual(W.shape,V.shape)
        np.testing.assert_allclose(H.T@U,0,atol=1e-9)

if __name__=='__main__':unittest.main()
