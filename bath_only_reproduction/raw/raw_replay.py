"""Rebuild and verify Bath Full FTIR, Fine FTIR and RDKit from the original CSVs."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import numpy as np
import spectral_methods as s

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('source','out'):p.add_argument('--'+field,type=Path,required=True)
    z=p.parse_args()
    root=z.source.resolve()
    old1=root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json'
    old3=root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json'
    a,j=(json.loads(x.read_text(encoding='utf-8-sig')) for x in (old1,old3))
    base=root/'2_spec_stage1_reproduction'
    ref=s._raw_helpers()
    meta,link,labels=ref.cohort(base,'CO2')
    ids,inv=np.unique([ref.group_id_string(i) for i in meta.Item],return_inverse=True)
    c=a['cohort']; expected=a['source']
    assert ids.tolist()==c['item_ids'] and meta.sid.tolist()==expected['spectrum_ids']
    rawfiles=list((base/'sources/ftir_prior/data').glob('*.csv'))
    for k,h in expected['spectra_sha256'].items():
        f=base/'sources/ftir_prior/data'/f'{k}.csv'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h,k
    F,w=ref.read_spectra(base,link,meta)
    R=s.pool(F,inv,len(ids))
    Y=s.pool(np.log10(meta.CO2.to_numpy())[:,None],inv,len(ids))[:,0]
    rd,stat=s._rdkit_helpers().chem_features(ref,labels,ids[inv],True)
    assert list(rd)==expected['RDKit_names']
    D=s.pool(np.column_stack(list(rd.values())),inv,len(ids))
    a0=SimpleNamespace(root=root,input_dir=base,input_1a=old1,target='CO2',baseline='endpoint',min_replicate_fraction=.5)
    match,_,_,_,_,rows,_,audit=s.load(a0)
    _,_,fine,_=s.fine_blocks(match,rows,a0)
    np.testing.assert_array_equal(match,j['cohort']['item_ids'])
    def compare(x,y):
        x=np.asarray(x,float);y=np.asarray(y,float)
        np.testing.assert_allclose(x,y,atol=1e-7,rtol=1e-9,equal_nan=True)
        return {'shape':list(x.shape),'max_abs_diff':float(np.nanmax(np.abs(x-y))), 'missing_values':int(np.isnan(x).sum())}
    output={'archive':{'label_rows':int(len(labels)),'link_rows':int(len(link)),'csv_files':len(rawfiles),
                      'csv_sha256_distinct':len({hashlib.sha256(p.read_bytes()).hexdigest() for p in rawfiles}),
                      'positive_co2_items':len(ids),'positive_co2_spectra':len(meta),
                      'atlas_matched_items':len(match),'fine_spectra_after_duplicate_removal':len(rows)},
            'replay':{'wavenumber_grid':compare(w,a['FTIR_grid_cm1']),
                      'CO2_log10_barrer':compare(Y,c['actual_log10_barrer']),
                      'full':compare(R,a['reconstructed_Item_blocks']['FTIR']),
                      'fine':compare(fine,j['fine_audit']['Item_features_matched']),
                      'rdkit':compare(D,a['reconstructed_Item_blocks']['RDKit'])}}
    output['checks_passed']=True
    z.out.parent.mkdir(parents=True,exist_ok=True)
    z.out.write_text(json.dumps(output,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(output)
if __name__=='__main__':main()
