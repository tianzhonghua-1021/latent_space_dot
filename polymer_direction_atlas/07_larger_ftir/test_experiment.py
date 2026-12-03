import json
import unittest
import numpy as np
from rdkit import Chem
from generate import ir
import experiment as m

class Check(unittest.TestCase):
    def test_group_transitivity(self):
        D=np.array([[0,.2,.45],[.2,0,.21],[.45,.21,0]])
        g=m.groups(D,['a','b','c'])
        self.assertEqual(len(set(g)),1)
    def test_harmonic_signal(self):
        z=np.array(ir(Chem.MolFromSmiles('CC(=O)OC')))
        self.assertEqual(z.shape,m.GRID.shape)
        self.assertAlmostEqual(z.max(),1.)
        self.assertTrue((z>=0).all())
    def test_no_outer_target_and_frozen_training_gram(self):
        rng=np.random.default_rng(98); n=35; t=np.arange(28); v=np.arange(28,n); w=m.GRID
        X={'full':rng.normal(size=(n,len(w))),
           'fine':rng.normal(size=(n,16)), 'rdkit':rng.normal(size=(n,16)), 'chain':rng.normal(size=(n,20))}
        y=rng.normal(size=n);c=y.copy();c[v]+=20000
        names={'fine':['1500-1800 Area','1500-1800 FWHM']+[f'3100-3600 {j}' for j in range(14)],
               'chain':[f'N3_synthetic_{i}' for i in range(20)]}
        H,M=m.designs(X,y,t,v,w,names);I,_=m.designs(X,c,t,v,w,names)
        for key, (K,J) in H.items():
            np.testing.assert_allclose(K,I[key][0],atol=1e-11)
            np.testing.assert_allclose(J,I[key][1],atol=1e-11)
        K,J=H['late1']
        for key in X:
            R,S=H['frozen_drop_'+key];np.testing.assert_allclose(K,R,atol=1e-10)
            self.assertGreater(np.linalg.norm(J-S),1e-8)
if __name__=='__main__':unittest.main()
