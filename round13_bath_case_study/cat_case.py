"""Paper-style FTIR PCA + known polymer family CatBoost on the fixed Bath cohort."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from catboost import CatBoostRegressor,__version__
from fine_features import data,d,FEATURES,FAMILIES,BANDS,PRIMARY

def arrays(x,t,v,kind):
    T,V=d.b.transform(x,t,v,mode='center',mincov=.5)[:2]
    if kind=='PCA' and T.shape[1]>1 and np.any(T):
        p=PCA(n_components=.95,svd_solver='full').fit(T)
        T,V=p.transform(T),p.transform(V)
    return T,V

def blocks(fine,group,ids=PRIMARY):
    cols=range(len(FEATURES)) if group=='all' else [FEATURES.index(q) for q in FAMILIES[group]]
    return np.hstack([fine[k][:,cols] for k in ids])

def run(X,y,G,w,f,fine):
    keys=['Cat_locked','Cat_Fine_all','Cat_Fine_missing','Cat_in_only','Cat_out_only','Cat_out_plus_Fine','Cat_parent_1710',
          *['Cat_'+k for k in FAMILIES],
          *['Cat_no_'+k for k in PRIMARY]]
    P={k:[] for k in keys}; dimensions=[];tr={k:[] for k in keys}
    W=np.logical_or.reduce([(w>=BANDS[k][0])&(w<=BANDS[k][1]) for k in PRIMARY])
    for seed in d.ct.FRESH:
        R={k:np.full(len(y),np.nan) for k in keys}
        for t,v in d.b.split(G,5,seed):
            Ft=blocks(fine,'all')
            full=arrays(X['full'],t,v,'PCA')
            out=arrays(X['full'][:,~W],t,v,'PCA')
            inner=arrays(X['full'][:,W],t,v,'PCA')
            labels=np.unique(f[t]);family=(f[t,None]==labels).astype(float),(f[v,None]==labels).astype(float)
            add=lambda *z:tuple(np.column_stack([T[i] for T in z]) for i in range(2))
            Z={k:arrays(blocks(fine,k),t,v,'fine') for k in ['all',*FAMILIES]}
            parent=arrays(fine['parent_CO'],t,v,'fine')
            missing=arrays(np.isfinite(Ft).astype(float),t,v,'fine')
            slices={k:arrays(blocks(fine,'all',[b for b in PRIMARY if b!=k]),t,v,'fine') for k in PRIMARY}
            model={'Cat_locked':add(full,family),'Cat_Fine_all':add(full,family,Z['all']),
                   'Cat_Fine_missing':add(full,family,missing),'Cat_in_only':add(inner,family),
                   'Cat_out_only':add(out,family),'Cat_out_plus_Fine':add(out,family,Z['all']),
                   'Cat_parent_1710':add(full,family,parent)}
            model.update({'Cat_'+k:add(full,family,Z[k]) for k in FAMILIES})
            model.update({'Cat_no_'+k:add(full,family,slices[k]) for k in PRIMARY})
            dimensions.append([full[0].shape[1],inner[0].shape[1],out[0].shape[1]])
            # Single frozen hyperparameter preset for every arm: no selection based on the test results.
            for k,(A,B) in model.items():
                c=CatBoostRegressor(iterations=160,depth=4,learning_rate=.055,l2_leaf_reg=5,border_count=32,
                    loss_function='RMSE',random_seed=42,thread_count=1,verbose=False,allow_writing_files=False)
                c.fit(A,y[t]);R[k][v]=c.predict(B)
                tr[k].append(np.sqrt(np.square(c.predict(A)-y[t]).mean()))
        for k in keys:
            assert np.isfinite(R[k]).all()
            P[k].append(R[k])
        print(seed,{k:round(d.b.r2(y,R[k]),4) for k in ('Cat_locked','Cat_Fine_all','Cat_out_plus_Fine')},flush=True)
    pp={k:np.stack(v) for k,v in P.items()}
    domains=d.compare({k:pp[k] for k in ['Cat_out_only','Cat_out_plus_Fine','Cat_in_only']},y,G)
    return {'vs_Cat_full':d.compare(pp,y,G),'vs_Cat_outside':domains,
            'increment_of_each_window_with_fine_joint':{k:d.compare({'Cat_no_'+k:pp['Cat_no_'+k],'Cat_Fine_all':pp['Cat_Fine_all']},y,G)['Cat_Fine_all'] for k in PRIMARY},
            'mean_training_RMSE':{k:np.mean(v) for k,v in tr.items()},
            'median_PCA_dimensions_full_three_outside':np.median(dimensions,axis=0)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();d.RDLogger.DisableLog('rdApp.*')
    with d.threadpool_limits(1):
        X,y,g,ids,w,names,F,_,diag=data(a.source);C,_=d.neighborhood(g)
        path=a.source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv'
        assert d.pe.sha(path)==d.pe.EXPECTED['bath']
        f=pd.read_csv(path,dtype={'Item':str}).set_index('Item',verify_integrity=True).loc[ids,'Chemical Family'].fillna('Unknown').str.strip().to_numpy()
        result={'CatBoost':__version__,'n_families':len(set(f)),'seeds':d.ct.FRESH,'replicate_fine_diagnostics':diag}
        for k,G in [('canonical',g),('chemical',C)]:
            result[k]=run(X,y,G,w,f,F)
            d.dump(a.out,result)

if __name__=='__main__':main()
