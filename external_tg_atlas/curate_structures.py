"""Study-backed repeat units constructed from monomer graphs, with formula/valence QA."""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from rdkit import Chem

HERE=Path(__file__).resolve().parent
PH_A='O=C1OC(=O)c2cc('
PH_B='c3ccc4c(c3)C(=O)OC4=O'
BRIDGE={'ODPA':'O','BPDA':'','6FDA':'C(C(F)(F)F)(C(F)(F)F)',
        'BPADA':'Oc8ccc(C(C)(C)c9ccc(O{b})cc9)cc8'}
BIS_P='c5ccc(C(C)(C)c6ccc(C(C)(C)c7ccc({n})cc7)cc6)cc5'
ODA='c5ccc(Oc6ccc({n})cc6)cc5'
MPD='c5cccc({n})c5'
PYDPM='c5c(C)cc(C(c6ccncc6)c7cc(C)c({n})c(C)c7)cc5C'

def atoms(s):
    m=Chem.MolFromSmiles(s)
    if not m:raise ValueError(s)
    return Counter(a.GetSymbol() for a in Chem.AddHs(m).GetAtoms())
def make_imide(anhydride,diamine):
    def put(b):
        a=BRIDGE[anhydride]
        return a.format(b=b) if '{b}' in a else a+b
    mono1=PH_A+put(PH_B)+')ccc21'
    mono2='N'+diamine.format(n='N')
    repeat='*N1C(=O)c2cc('+put('c3ccc4c(c3)C(=O)N('+diamine.format(n='*')+')C4=O')+')ccc2C1=O'
    av=atoms(mono1)+atoms(mono2)
    av.subtract({'H':4,'O':2})
    bv=atoms(repeat); assert bv.pop('*')==2
    assert av==bv,(av,bv)
    m=Chem.MolFromSmiles(repeat)
    assert len(Chem.GetMolFrags(m))==1 and sum(a.GetAtomicNum()==0 and a.GetDegree()==1 for a in m.GetAtoms())==2
    assert sum(b.GetBondType()==Chem.BondType.DOUBLE and {b.GetBeginAtom().GetSymbol(),b.GetEndAtom().GetSymbol()}=={'C','O'} for b in m.GetBonds())==4
    return dict(repeat_psmiles=Chem.MolToSmiles(m),monomer_smiles=[Chem.CanonSmiles(mono1),Chem.CanonSmiles(mono2)],
                architecture='linear_two_ended',verification='RDKit valence, connected two single-bond endpoints, 4 imide carbonyls, molecular formula = dianhydride + diamine − 2 H2O; structure and positions checked against article.')

def inventory():
    assert atoms('N'+PYDPM.format(n='N'))=={'C':22,'H':25,'N':3}
    ret={
      'hubina_2024:DAP-0':dict(**make_imide('ODPA',BIS_P),evidence='https://doi.org/10.1039/D4RA06443G | Methods and Scheme 1, ODPA:BIS P:DAP=1:1:0, thermally imidized; ODPA PubChem CID 74574'),
      'hyperpi_2026:PI-L':dict(**make_imide('BPADA',ODA),evidence='https://doi.org/10.1038/s41467-026-74830-2 | linear PI-L, BPADA and 4,4′-oxydianiline (ODA); branch-containing PI-LB4 excluded'),
      'crosslink_pei_2026:PEI':dict(**make_imide('BPADA',MPD),evidence='https://doi.org/10.1038/s41467-026-78724-1 | pristine Ultem 1000; BPADA and meta-phenylenediamine identified in https://patents.google.com/patent/EP4444786B1/en Table 1. Not crosslinked xPEI.'),
    }
    for anhydride in ('BPDA','ODPA','6FDA'):
        ret['cheng_2019:PyDPM-'+anhydride]=dict(**make_imide(anhydride,PYDPM),evidence='https://doi.org/10.1098/rsos.190196 | §2.2, Scheme 2 and Scheme 3; PyDPM derived from 2,6-dimethylaniline and pyridine-4-carboxaldehyde; article C22H25N3 independently reproduced in RDKit.')
    return ret
if __name__=='__main__':
    p=HERE/'structure_overrides.json'
    p.write_text(json.dumps(inventory(),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
