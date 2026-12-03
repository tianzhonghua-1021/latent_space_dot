"""Uncapped cutoff sensitivity and external-group stability of the non-linear prior."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from data import load,neighborhood
from audits import old_modules,dump
import transfer_prior as tp
import confirm_transfer as ct
def group_subsample(external,target,base,d):
    ext,y=external; N=len(ext);K,X=tp.feats([*ext,*target]); G,_=neighborhood(np.array(ext))
    near=K[N:,:N].max(1);g=np.unique(G); rng=np.random.default_rng(3001);scores=[]
    for i in range(96):
        t=np.flatnonzero(np.isin(G,rng.choice(g,size=int(.8*len(g)),replace=False)))
        a,z=tp.kern(K,X,t,np.arange(N,N+len(target)),d['external_mix_weight_chem_descriptors'])
        p=tp.forecast(a,z,y[t],d['regularization']);scores.append(spearmanr(p,base).statistic)
    cols=['log heavy atom count','C fraction','N fraction','O fraction','F fraction','Si fraction','S fraction','Cl fraction',
          'aromatic atom fraction','rotatable bond density','HBD density','HBA density','TPSA per heavy atom','fraction sp3',
          'ring density','aromatic ring density','MolLogP per heavy atom']
    def ss(z,q):return spearmanr(z,q).statistic if np.ptp(z)>1e-12 else None
    chemistry={k:ss(X[N:,i],base) for i,k in enumerate(cols)}
    return {'external_groups':len(g),'subsamples':len(scores),'rank_correlation_P05_median_P95':np.quantile(scores,[.05,.5,.95]),
            'support_median_Tanimoto':np.median(near),'descriptive_spearman_vs_chemistry':chemistry,
            'interpretation':'Perturb external training cohort with fixed hyperparameters; compare scores on fixed unlabeled Bath covariates. Associations are descriptive, correlated, and not causal.'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--external',type=Path,required=True);p.add_argument('--external_060',type=Path,required=True);p.add_argument('--external_050',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('round2'));a=p.parse_args()
    X,y,g,ids,w,names,_=load(a.source);m=old_modules(a.source);cg,_=neighborhood(g)
    out={}
    with threadpool_limits(1):
        ext=ct.get_ext(a.external); pr,d=tp.train_prior(ext,g);out['primary_direction_stability']=group_subsample(ext,g,pr,d)
        for label,p,cut in [('strict_060',a.external_060,.60),('strict_050',a.external_050,.50)]:
            Q,d=tp.train_prior(ct.get_ext(p),g);assert d['target_nearest_external_Tanimoto_min_median_max'][-1]<cut
            out[label]={'external_training':d,'rank_correlation_vs_primary':spearmanr(Q,pr).statistic}
            for k,h in [('canonical',g),('chemical_blocks',cg)]:
                ds,_=ct.run(X,y,h,w,m,Q);out[label][k]=ds['metrics']
    dump(a.out/'prior_stability_results.json',out)
if __name__=='__main__':main()
