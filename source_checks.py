"""Reconcile source spectral and label records, then stress test metadata families."""
import argparse,csv,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import benchmark as b
from data import load,FILES
from audits import dump,foldfit
def audit(root,X,y,g,ids):
    source_dir=root/'2_spec_stage1_reproduction';raw=source_dir/'data/bath1709'
    d=json.loads((root/FILES[0]).read_text(encoding='utf-8-sig')); s=d['source']
    checks={}
    for f,k in [('Dataset.csv','Dataset_sha256'),('graphs.csv','graphs_sha256')]:
        bb=(raw/f).read_bytes(); crlf=bb.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
        checks[f]='exact' if hashlib.sha256(bb).hexdigest()==s[k] else ('matches_after_CRLF_normalization' if hashlib.sha256(crlf).hexdigest()==s[k] else 'mismatch')
    n=sum(hashlib.sha256((source_dir/f'sources/ftir_prior/data/{i}.csv').read_bytes()).hexdigest()==h for i,h in s['spectra_sha256'].items())
    with (raw/'Dataset.csv').open(encoding='utf-8-sig',newline='') as h: rows={str(r['Item']):r for r in csv.DictReader(h)}
    rows=[rows[i] for i in ids]; meta=np.array([x['Chemical Family'].strip() for x in rows])
    assert 'mismatch' not in checks.values() and n==len(s['spectra_sha256'])
    assert np.allclose(y,np.log10([float(r['CO2']) for r in rows]),atol=1e-10,rtol=0)
    aliases=[len(set(r['Polymer'] for r,grp in zip(rows,g) if grp==v)) for v in set(g)]
    q=np.triu(g[:,None]!=g[None,:],k=1)
    collisions={}
    for k in ('full','rdkit','polymer','chain'):
        A=X[k]; B=np.nan_to_num(A,nan=1e100)
        exact=(B[:,None,:]==B[None,:,:]).all(axis=2)
        collisions[k]=int(np.sum(exact&q))
    d0=d['cohort']; count=dict(zip(map(str,d0['item_ids']),d0['spectra_per_Item']))
    c=np.array([count[i] for i in ids])
    from scipy.spatial.distance import squareform
    cor=1-squareform(pdist(X['full'],metric='correlation'))
    z=np.argmin(y)
    out={'raw_hash_matches':checks,'verified_original_FTIR_files':n,'raw_target_matches_all_items':True,
         'n_exact_cross_group_rows_by_modality':collisions,'n_cross_group_FTIR_pearson_gt_0p98':int(np.sum(q&(cor>.98))),
         'proxy_groups_with_distinct_source_names':int(np.sum(np.array(aliases)>1)),
         'spectra_count_target_spearman':float(spearmanr(c,y).statistic),'spectrum_count_used_as_feature':False,
         'min_target_polymer_public_source_name':rows[z]['Polymer'],'n_family_by_source_label':dict(Counter(meta))}
    return out,meta
def families(X,y,g,w,names,family):
    outs={}
    for name,n in Counter(family).items():
        if n<5 or name=='Other':continue
        te=np.flatnonzero(family==name); excluded=set(g[te]);tr=np.flatnonzero(~np.isin(g,list(excluded)))
        assert set(g[tr]).isdisjoint(g[te])
        o,m,a=foldfit(X,y,g,tr,te,w,names,807,b.MULTI)
        outs[name]={'n_test_items':len(te),'n_test_groups':len(excluded),'n_train_items':len(tr),'n_extra_rows_embargoed':len(y)-len(te)-len(tr),
            'mae':float(np.mean(abs(o-y[te]))),'r2_within_family_descriptive':b.r2(y[te],o),'model':m,'alpha':a}
    return outs
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args()
    X,y,g,ids,w,name,_=load(a.source)
    v,f=audit(a.source,X,y,g,ids)
    with threadpool_limits(1): v['named_family_holdout']=families(X,y,g,w,name,f)
    dump(a.out/'source_audit.json',v)
if __name__=='__main__':main()
