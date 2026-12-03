"""Frozen cohort comparison of published feature idea and thermal-morphology kernels."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from catboost import CatBoostRegressor, __version__ as catboost_version
from paper_transfer import b,ct,dump,load,old_modules,neighborhood,pe,compare,tp,wf,threadpool_limits

def indicators(v,t,u):
    labels=np.unique(v[t])
    return (v[t,None]==labels[None,:]).astype(float),(v[u,None]==labels[None,:]).astype(float)

def cat_predictions(x,y,f,g):
    P={'catboost_ftir_pca':[],'catboost_ftir_pca_family':[]}
    for seed in ct.FRESH:
        o={key:np.zeros(len(y)) for key in P}
        for t,v in b.split(g,5,seed):
            T,V,_=b.transform(x,t,v,mode='center')
            m=PCA(n_components=.95,svd_solver='full').fit(T)
            T,V=m.transform(T),m.transform(V)
            Ft,Fv=indicators(f,t,v)
            for k,A,B in [('catboost_ftir_pca',T,V),
                          ('catboost_ftir_pca_family',np.hstack([T,Ft]),np.hstack([V,Fv]))]:
                cb=CatBoostRegressor(iterations=400,learning_rate=.05,depth=6,l2_leaf_reg=5,
                    loss_function='RMSE',random_seed=42,thread_count=1,verbose=False,allow_writing_files=False)
                o[k][v]=cb.fit(A,y[t]).predict(B)
        for k,z in o.items():P[k].append(z)
    return {k:np.stack(z) for k,z in P.items()}

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--external',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    z=a.parse_args()
    X,y,g,ids,w,names,_=load(z.source)
    m=z.source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv'
    assert pe.sha(m)==pe.EXPECTED['bath']
    df=pd.read_csv(m,dtype={'Item':str}).set_index('Item',verify_integrity=True).loc[ids]
    f=df['Chemical Family'].fillna('Unknown').str.strip().to_numpy()
    c=df['Category'].fillna('Unknown').str.strip().to_numpy()
    thermal=df[['Tg (K)','Tm (K)']].apply(pd.to_numeric,errors='coerce').to_numpy()
    thermal[thermal<=0]=np.nan
    meta={'thermal_nonmissing':np.isfinite(thermal).sum(0), 'thermal_labels':['Tg K','Tm K'],
          'n_family':len(set(f)),'category_counts':pd.Series(c).value_counts().to_dict(),
          'source_sha256':pe.sha(m),'catboost_version':catboost_version}
    raw_batch=b.batch
    original=wf.PRESETS.copy()
    def augmented_batch(X,y,t,v,w,names):
        B=raw_batch(X,y,t,v,w,names)
        Ft,Fv=indicators(f,t,v);Ct,Cv=indicators(c,t,v)
        B['Family']=b.kernel(Ft,Fv,'linear')
        T,V,j=b.transform(thermal,t,v,mincov=.4)
        A,Q=np.hstack([Ct,T]),np.hstack([Cv,V])
        B['Morph']=b.kernel(A,Q,1)
        return B
    with threadpool_limits(1):
        cg,_=neighborhood(g)
        mods=old_modules(z.source)
        prior,_=tp.train_prior(ct.get_ext(z.external),g)
        out={'metadata':meta,
             'protocol':'Exploratory. Same cohort and seeds, no outlier deletion. CatBoost is an Item-level adaptation, not a full paper reproduction. Metadata are required at prediction for models that use them; Tg/Tm are not known film-specific.'}
        for label,h in [('canonical',g),('chemical',cg)]:
            frozen=json.loads((Path(__file__).resolve().parents[1]/'round3/weighted_fusion_results.json').read_text())[label]
            assert np.array_equal(frozen['plot_inputs']['id'],ids) and np.allclose(frozen['plot_inputs']['y'],y)
            ref=np.array(frozen['plot_inputs']['prediction_by_seed']['blend_0.3'])
            assert np.allclose([b.r2(y,p) for p in ref],frozen['metrics']['blend_0.3']['by_seed'])
            try:
                b.batch=augmented_batch
                wf.PRESETS=original|{'family_kernel':[('fullW',1),('chain35',.10),('Family',.3)],
                   'thermal_morphology_kernel':[('fullW',1),('chain35',.10),('Morph',.33)],
                   'family_and_morphology_kernel':[('fullW',1),('chain35',.10),('Morph',.25),('Family',.25)]}
                Q,sel=wf.run(X,y,h,w,names,mods,prior,ct.FRESH)
            finally:
                b.batch=raw_batch
                wf.PRESETS=original
            pred={'locked_round3':ref,'plus_metadata_committee':np.stack([Q[s]['blend_0.3'] for s in ct.FRESH])}
            pred.update(cat_predictions(X['full'],y,f,h))
            out[label]=compare(pred,y,h)
            out[label+'_mean_added_committee_weights']={key:np.mean([fold['blend_0.3'][key] for by_seed in sel.values() for fold in by_seed])
                for key in ['family_kernel','thermal_morphology_kernel','family_and_morphology_kernel']}
            print(label,{k:round(v['mean_r2'],4) for k,v in out[label].items()},flush=True)
        dump(z.out,out)
if __name__=='__main__':
    main()
