"""Disentangle direct structure addition from encoding structure as recoverable fine bands."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from fine_features import data,d
from restore_case import setup,blend

def case(X,y,G,f,F,w):
    keys=['out_only','pca_structure','recoverable_Fine','measured_Fine','recoverable_and_residual',
          'direct_and_measured_Fine','direct_and_recoverable','direct_and_residual']
    O={k:[] for k in keys}
    for seed in d.ct.FRESH:
        R={k:np.full(len(y),np.nan) for k in keys}
        for t,v in d.b.split(G,5,seed):
            M,Z,_,_=setup(X,y,G,f,F,w,t,v,28)
            tr,te=d.cached_views(X,t,v)['structure']
            # Equal latent width to the cross-projected Fine block. Fixed train-only
            # PCA, no outcome or Fine labels used in the direct structure comparator.
            S=d.top_pcs(tr,te,Z['shared'][0].shape[1])
            arms={'out_only':[],'pca_structure':[S],'recoverable_Fine':[Z['shared']],
                  'measured_Fine':[Z['all']],'recoverable_and_residual':[Z['shared_private']],
                  'direct_and_measured_Fine':[S,Z['all']],'direct_and_recoverable':[S,Z['shared']],
                  'direct_and_residual':[S,Z['private']]}
            for k,user in arms.items():
                U,V=(blend([M[i],*[z[i] for z in user]]) for i in range(2))
                c=CatBoostRegressor(iterations=160,depth=4,learning_rate=.055,l2_leaf_reg=5,border_count=32,
                    loss_function='RMSE',random_seed=42,thread_count=1,verbose=False,allow_writing_files=False)
                R[k][v]=c.fit(U,y[t]).predict(V)
        for k,a in R.items():
            assert np.isfinite(a).all();O[k].append(a)
        print(seed,d.b.r2(y,R['direct_and_recoverable']),flush=True)
    return {k:np.stack(a) for k,a in O.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','out']:p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();d.RDLogger.DisableLog('rdApp.*')
    with d.threadpool_limits(1):
        X,y,g,ids,w,names,F,_,_=data(a.source);C,_=d.neighborhood(g)
        path=a.source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv'
        assert d.pe.sha(path)==d.pe.EXPECTED['bath']
        f=pd.read_csv(path,dtype={'Item':str}).set_index('Item',verify_integrity=True).loc[ids,'Chemical Family'].fillna('Unknown').str.strip().to_numpy()
        out={}
        for k,G in [('canonical',g),('chemical',C)]:
            P=case(X,y,G,f,F,w)
            out[k]={'vs_outside':d.compare(P,y,G),'vs_direct_structure':d.compare({z:P[z] for z in ['pca_structure','recoverable_Fine','recoverable_and_residual','direct_and_measured_Fine','direct_and_recoverable','direct_and_residual']},y,G)}
            d.dump(a.out,out)
if __name__=='__main__':main()
