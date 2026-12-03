import unittest
import numpy as np
from cross_source_transfer import fit_basis,groups

class AlignmentTests(unittest.TestCase):
    def test_reject_one_library_even_with_many_modes(self):
        identity=np.repeat(['test','single'],12)
        source=np.array(['a']*6+['b']*6+['c']*12)
        mode=np.tile(np.repeat(['atr','tr'],6),2)
        self.assertEqual(set(groups(identity,source,mode)),{'test'})

    def test_excluded_identity_does_not_change_projection(self):
        rng=np.random.default_rng(11)
        i=np.repeat(['a','b','c','d'],12);s=np.tile(np.repeat(['s1','s2'],6),4)
        m=np.repeat('atr',len(i));A=rng.normal(size=(len(i),12))
        i[-12:]='orphan';s[-12:]='s3'
        mu,V,a=fit_basis(A,i,s,m,2)
        self.assertEqual(a['n_identity_with_multiple_libraries'],3)
        X=A.copy();X[-12:]+=1000
        mu1,V1,a1=fit_basis(X,i,s,m,2)
        np.testing.assert_allclose(mu,mu1)
        for k in V:
            np.testing.assert_allclose(V[k]@V[k].T,V1[k]@V1[k].T,atol=1e-10)

if __name__=='__main__':unittest.main()
