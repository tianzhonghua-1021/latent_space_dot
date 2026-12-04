"""Load immutable target-independent feature artifacts, never learned Stage 3a coordinates."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
SOURCE='41a4f0f0be81e208abc978e8ede9af6dfb2fbdb6'
FILES=('5_latent_1a_outputs/5_latent_1a_data_space_audit.json',
       '5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json')
def load(root):
    root=Path(root)
    # The portable archive has a read-only, checksum-pinned subset, not a Git checkout.
    sha=SOURCE
    bs=[(root/f).read_bytes() for f in FILES]
    expected={'5_latent_1a_outputs/5_latent_1a_data_space_audit.json': '0112fd2a2bf2147749385e29cfbf1c8bdd8cee7b998f3d2e45dfb96a285155bc', '5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json': '8bc26096801c5f328463d235ebd6dbd68332cd5c83b217033e1eaf83baab9d7f'}
    for f,p in zip(FILES,bs):
        if hashlib.sha256(p).hexdigest()!=expected[f]:
            raise ValueError(f'Modified snapshot input {f}')
    a,h=[json.loads(b.decode('utf-8-sig')) for b in bs]
    assert h['source']['input_1a']['sha256']==hashlib.sha256(bs[0]).hexdigest()
    assert a['target']==h['target']=='CO2' and a['parameters']['preprocess']=='raw'
    c,hc=a['cohort'],h['cohort']
    ids=np.array(hc['item_ids'],str); groups=np.array(hc['canonical_groups'],str)
    y=np.array(hc['CO2_log10_barrer'],float); item={str(k):i for i,k in enumerate(c['item_ids'])}
    positions=[item[k] for k in ids]
    assert len(set(ids))==len(ids)==len(groups)==len(y) and np.isfinite(y).all()
    assert np.allclose(y,np.array(c['actual_log10_barrer'])[positions],atol=1e-10,rtol=0)
    src=a['source']; human={str(r['Item']):r['canonical_psmiles'] for r in src['chain']['Item_audit']}
    assert groups.tolist()==[human.get(i) or 'Item:'+i for i in ids]
    X={k:np.array(a['reconstructed_Item_blocks'][name],float)[positions]
       for k,name in [('full','FTIR'),('rdkit','RDKit'),('polymer','Polymer'),('chain','Chain')]}
    f=h['fine_audit']; fm=np.array(f['Item_features_matched'],float)[:,:,[f['features'].index(x) for x in f['full_features']]]
    X['fine']=fm.reshape(len(y),-1)
    w=np.array(a['FTIR_grid_cm1'],float)
    names={'chain':src['chain']['geometry_names']+src['chain']['topology_names'],'rdkit':src['RDKit_names'],
           'fine':[f'{lo}-{hi} {v}' for lo,hi in f['bands_cm1'] for v in f['full_features']]}
    assert X['full'].shape[1]==len(w) and all(np.isfinite(A).any() and not np.isinf(A).any() for A in X.values())
    audit={'commit':sha,'artifact_hashes':dict(zip(FILES,[hashlib.sha256(b).hexdigest() for b in bs])),
           'source_items':len(item),'source_spectra':c['n_spectra'],'retained_spectra':int(np.array(c['spectra_per_Item'])[positions].sum()),
           'model_items':len(ids),'canonical_groups':len(set(groups)),'unresolved_groups':int(sum(g.startswith('Item:') for g in groups)),
           'excluded_items':hc['excluded_item_ids']+list(set(c['item_ids'])-set(c['common_item_ids'])),
           'target_range_log10_barrer':[float(y.min()),float(y.max())],
           'modality_missingness':{k:{'columns':v.shape[1],'missing_fraction':float(np.isnan(v).mean()),
             'complete_rows':int(np.isfinite(v).all(1).sum())} for k,v in X.items()}}
    return X,y,groups,ids,w,names,audit
def neighborhood(groups, threshold=.70):
    from rdkit import Chem,DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    mols=[Chem.MolFromSmiles(g) if not g.startswith('Item:') else None for g in groups]
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp=[gen.GetFingerprint(x) if x is not None else None for x in mols]
    parent=list(range(len(groups)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,a in enumerate(fp):
        for j,b in enumerate(fp[:i]):
            if groups[i]==groups[j] or (a is not None and b is not None and DataStructs.TanimotoSimilarity(a,b)>=threshold):
                parent[root(i)]=root(j)
    return np.array([root(i) for i in range(len(groups))]),sum(f is None for f in fp)
