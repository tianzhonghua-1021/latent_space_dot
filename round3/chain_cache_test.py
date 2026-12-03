"""Check historical chain descriptor generation vs independent fresh-generation arrays."""
from pathlib import Path
import sys,argparse,json,hashlib
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'round2')]
from threadpoolctl import threadpool_limits
from data import load,neighborhood
from audits import old_modules,dump
import transfer_prior as tp
import confirm_transfer as ct
import weighted_fusion as wf
def main():
    a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--external',type=Path,required=True);a.add_argument('--out',type=Path,default=Path('round3'));z=a.parse_args()
    X,y,g,ids,w,names,_=load(z.source);mods=old_modules(z.source);cg,_=neighborhood(g)
    file=z.source/'4_latent_17e_outputs/4_latent_17e_recovered_chain_benchmark.json'; j=json.loads(file.read_bytes().decode('utf-8-sig'))
    assert j['target']=='CO2' and j['stability_revision']=='17e-scale-fix-v1'
    pool={str(k):i for i,k in enumerate(j['cohort']['Item'])};idx=[pool[i] for i in ids]
    assert np.allclose(np.array(j['cohort']['actual_log10'])[idx],y,rtol=0,atol=1e-7)
    cols=np.c_[j['descriptor_values']['G-Multi'],j['descriptor_values']['T-Multi']].astype(float)[idx]; orig=X['chain']
    assert cols.shape==orig.shape
    abs_diff=np.abs(orig-cols);diff=np.where(np.isfinite(abs_diff),abs_diff,np.nan);X['chain']=cols
    out={'archive_SHA256':hashlib.sha256(file.read_bytes()).hexdigest(),'matched_n':len(y),'matrix_shape':cols.shape,
         'fraction_missing_archive_fresh':[np.isnan(cols).mean(),np.isnan(orig).mean()],
         'median_absolute_difference_on_joint_finite_coefficients':np.nanmedian(diff),
         'scope':'Exploratory input reproducibility sensitivity. Restore historical conformer descriptors only, not historical row splits or outcomes.'}
    with threadpool_limits(1):
        prior,_=tp.train_prior(ct.get_ext(z.external),g)
        for label,h in [('canonical',g),('chemical',cg)]:
            r,_=ct.run(X,y,h,w,mods,prior,with_fine=True)
            pred,_=wf.run(X,y,h,w,names,mods,prior,ct.FRESH)
            nxt=wf.assess(pred,y,h,ids)
            out[label]={'transfer':r,'new_weighted_fusion':nxt['metrics']}
            print(label,[(k,round(v['mean_R2'],4)) for k,v in nxt['metrics'].items()],flush=True)
    dump(z.out/'chain_cache_results.json',out)
if __name__=='__main__':main()
