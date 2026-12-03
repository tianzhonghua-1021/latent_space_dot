import unittest
import numpy as np
from experiment import make_views,summarize

class Tests(unittest.TestCase):
    def test_ablations_preserve_other_blocks_and_remove_masks(self):
        names={'fine':['1500-1800 Height','1120-1200 Area'],'chain':
              [f'N3_r{i}A_triangle' for i in range(40)]+[f'N5_r{i}A_beta0' for i in range(40)]+['N1_energy']}
        C=np.arange(162,dtype=float).reshape(2,81);C[0,13]=np.nan;C[0,43]=np.nan
        F=np.array([[np.nan,1],[3,4.]])
        X={'fine':F,'chain':C,'full':np.arange(8).reshape(2,4)}
        arms=make_views(X,names)
        for v in arms.values():self.assertIs(v['full'],X['full'])
        np.testing.assert_equal(arms['no_fine_1500']['fine'],[[0,1],[0,4]])
        np.testing.assert_equal(arms['no_chain']['chain'],np.zeros_like(C))
        np.testing.assert_equal(arms['triangles_only']['chain'][:,:40],C[:,:40])
        np.testing.assert_equal(arms['triangles_only']['chain'][:,40:],0)
        np.testing.assert_equal(arms['betti_only']['chain'][:,:40],0)
        np.testing.assert_equal(arms['betti_only']['chain'][:,40:80],C[:,40:80])
        np.testing.assert_equal(np.isfinite(arms['chain_masks_only']['chain']),np.isfinite(C))
        self.assertEqual(np.nansum(arms['chain_masks_only']['chain']),0)

    def test_sign_and_point_estimate(self):
        y=np.array([0,1,2,3.,5,6,7,8])
        P={'R11':np.array([y,y]),'no_chain':np.array([y+.5,y+.5])}
        s=summarize(P,y,np.arange(8))
        self.assertEqual(s['metrics']['R11']['r2'],1.)
        self.assertAlmostEqual(s['contrasts']['no_chain--R11']['delta_r2'],-.25/y.var())
        self.assertAlmostEqual(s['contrasts']['no_chain--R11']['delta_mae'],.5)

if __name__=='__main__':unittest.main()
