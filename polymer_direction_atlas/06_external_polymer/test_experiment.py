from pathlib import Path
import unittest
import numpy as np
import experiment as ex


class RepeatGraphTests(unittest.TestCase):
    src=Path(__file__).resolve().parents[3]/'source_latent'

    @classmethod
    def setUpClass(cls):
        cls.g=ex.a5.load_source(cls.src)[0]

    def test_nonpolymer_fails(self):
        for s in ['CC','CCO*','*CC*.*C*','*C(*)*']:
            self.assertIsNone(ex.graph(s,self.g))

    def test_linear_polyethylene_all_link_path_no_carbonyl(self):
        fit=ex.graph('*CC*',self.g)
        D=ex.descriptors(fit)
        self.assertEqual(fit[3].GetNumHeavyAtoms(),6)
        self.assertAlmostEqual(D['link_graph'][0],1)
        self.assertEqual(D['link_graph'][3],0)
        self.assertEqual(D['motifs'][0],0)
        self.assertEqual(D['composition'][1],1)
        self.assertTrue(all(len(x)==8 for x in D.values()))

    def test_ether_canonical_reordering(self):
        a=ex.descriptors(ex.graph('*CCO*',self.g))
        c=ex.descriptors(ex.graph('*OCC*',self.g))
        np.testing.assert_allclose(a['link_graph'],c['link_graph'])
        self.assertAlmostEqual(c['link_graph'][3],1/3)
        self.assertLess(c['motifs'][4],.34)
        self.assertGreater(c['motifs'][4],.15)


if __name__=='__main__':
    unittest.main()
