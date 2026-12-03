import unittest
import numpy as np
from fine_features import feature_matrix,aggregate,FEATURES

class NarrowBandTests(unittest.TestCase):
    def test_linear_baseline_does_not_create_a_peak(self):
        w=np.arange(500,3900,5.65)
        v=feature_matrix((.1+w*.00008)[None,:],w,1120,1200)[0]
        self.assertAlmostEqual(v[FEATURES.index('signed_area')],0.,places=10)
        self.assertAlmostEqual(v[FEATURES.index('baseline_slope')],.008,places=10)
        self.assertTrue(np.isnan(v[FEATURES.index('apex_position')]))

    def test_truncated_peak_can_change_signed_area(self):
        w=np.arange(500,3900,5.65)
        X=np.exp(-.5*((w-1734)/11)**2)[None,:]
        full=feature_matrix(X,w,1710,1760)[0]
        tail=feature_matrix(X,w,1740,1800)[0]
        j=FEATURES.index('signed_area')
        self.assertGreater(full[j],0)
        self.assertLess(tail[j],0)

    def test_aggregation_does_not_use_imputed_missing_values(self):
        x=np.array([[0,2],[2,np.nan],[4,np.nan],[7,9.]])
        F,V=aggregate(x,np.array([0,0,0,1]),np.array([3,1]))
        np.testing.assert_allclose(F[:,0],[2,7])
        self.assertTrue(np.isnan(F[0,1]))
        self.assertTrue(np.isnan(V[1,0]))

if __name__=='__main__':unittest.main()
