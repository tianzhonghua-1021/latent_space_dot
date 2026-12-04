"""Fast unit tests for partition semantics and frozen RBF equivalence."""
import numpy as np
from experiment import PRIMARY, tags, chain_frozen, axes

def main():
    for k,fixtures in {
        'Fine': [('1500-1800 Area','Intensity'),('1500-1800 FWHM','Shape / position'),('1500-1800 Peak count','Peak count')],
        'Chain':[('N5_Rg_mass_A_sd','Global geometry'),('N3_backbone_torsion_cos_mean','Backbone conformation'),
                 ('N3_r3.0A_interrepeat_contact_fraction_mean','Contacts'),
                 ('N5_r3.0A_beta1_per_atom_sd','Topology'),('N5_energy_sd_per_repeat','Ensemble / energy')]
    }.items():
        for name,group in fixtures:
            assert tags(k,name).intersection(PRIMARY[k])=={group}
    gen=np.random.default_rng(321)
    T=gen.normal(size=(40,11));T-=T.mean(0);V=gen.normal(size=(19,11));r=gen.normal(size=40)
    masks={'nothing':np.zeros(11,bool),'everything':np.ones(11,bool)}
    a,b,z=chain_frozen(T,V,r,masks,.15)
    p,q=axes(T,V,r,1,.15)
    np.testing.assert_allclose(a,p,atol=2e-8);np.testing.assert_allclose(b,q,atol=2e-8)
    np.testing.assert_allclose(z['nothing'],b,atol=2e-8)
    np.testing.assert_allclose(z['everything'],0,atol=2e-8)
    print('PASS: disjoint physical groups, frozen RBF replay, no-op and zero-all')
if __name__=='__main__':main()
