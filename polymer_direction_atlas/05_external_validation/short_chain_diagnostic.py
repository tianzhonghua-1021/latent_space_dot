"""Exploratory N3-only sensitivity after the frozen N3/N5 test; no external tuning."""
from pathlib import Path
import argparse,json
import numpy as np
from threadpoolctl import threadpool_limits
from experiment import (bath,FP,dist,mol,POLY_SHA,LOCK,AL,SEEDS,setup,curve,b,sha,dump,pd,
                        RDLogger,load_source,feature_specs,spearmanr)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','polyverse','cohort','descriptors','predictions','frozen-short','out']:
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();RDLogger.DisableLog('rdApp.*')
    assert sha(a.polyverse)==POLY_SHA
    J=json.loads(a.cohort.read_text());D=json.loads(a.descriptors.read_text());P=json.loads(a.predictions.read_text())
    assert J['lock']==D['lock']==P['lock']==LOCK and sha(a.cohort)==D['cohort_sha']==P['cohort_sha'] and P['descriptor_sha']==sha(a.descriptors)
    report=json.loads(a.out.read_text());assert report['prediction_sha']==sha(a.predictions)
    X,y,g,_,_,names,_=bath.load(a.source);cg,_=bath.neighborhood(g);assert len(set(cg))==88
    rows=J['selected'];N=len(y);ref=np.arange(N);test=N+np.arange(len(rows))
    cols=names['chain'];raw=np.vstack([X['chain'],np.array([[z['features'].get(c) for c in cols] for z in D['data']],float)])
    spec=feature_specs(cols);mask=np.array([n.startswith('N3_') for n in cols])
    reduced={k:(m&mask,c) for k,(m,c) in spec.items()};assert reduced['triangle_RBF'][0].sum()==20
    mols=[mol(z) for z in list(g)+[x['smiles'] for x in rows]]
    fp=[FP.GetFingerprint(m) for m in mols];M=1-dist(fp,fp)
    losses={k:[] for k in ['morgan',*reduced]}
    with threadpool_limits(1):
        for seed in SEEDS:
            cache={k:np.zeros((len(AL),N)) for k in losses}
            for a0,v in b.split(cg,5,seed):
                R=curve(setup(M,y,cg,raw,a0,v,reduced)[0],y[a0])
                for k,pred in R.items():cache[k][:,v]=pred
            for k,pred in cache.items():losses[k].append(np.square(pred-y).mean(1))
        al={k:int(np.argmin(np.mean(v,0))) for k,v in losses.items()}
        V=curve(setup(M,y,cg,raw,ref,test,reduced)[0],y)
        preds={k:p0[al[k]] for k,p0 in V.items()}
    np.testing.assert_allclose(preds['morgan'],P['values']['morgan'],atol=1e-8,rtol=0)
    # Serialize and lock before this diagnostic reads the external outcome.
    dump(a.frozen_short,dict(pred={k:z.tolist() for k,z in preds.items()},alpha={k:float(AL[i]) for k,i in al.items()}))
    count=np.array([z['count'] for z in D['data']]);grp=np.array([z['group'] for z in rows])
    novel=(np.array(P['periodic_similarity'])<.70)&(~np.array(P['periodic_exact']))
    masks=dict(N3_expanded=novel&(count[:,0]>=3),N3_matched=novel&(count.min(1)>=3))
    df=pd.read_csv(a.polyverse,usecols=['value','unscaled_value','property'])
    tgt=np.array([df.loc[z['rows'],'value'].median()+10. for z in rows])
    result={}
    for name,z in masks.items():
        ok=z&np.isfinite(tgt);truth=tgt[ok]
        _,ix=np.unique(grp[ok],return_inverse=True);ng=len(set(ix))
        rng=np.random.default_rng(50554);W=rng.multinomial(ng,np.full(ng,1/ng),2500)
        c=lambda a:np.bincount(ix,weights=a,minlength=ng)
        w=W@c(np.ones(len(ix)));den=np.maximum(W@c(truth**2)-(W@c(truth))**2/w,1e-12)
        eb=np.square(preds['morgan'][ok]-truth)
        metrics={}
        for k,p0 in preds.items():
            e=p0[ok]-truth;g0=eb-e**2;b0=(W@c(g0))/den
            metrics[k]=dict(R2=float(1-np.mean(e**2)/truth.var()),MAE=float(np.mean(abs(e))),
                            mean_bias=float(np.mean(e)),spearman=float(spearmanr(truth,p0[ok]).statistic),
                            delta_R2=float(g0.mean()/truth.var()),delta_R2_CI95=np.quantile(b0,[.025,.975]).tolist())
        result[name]=dict(n=int(ok.sum()),groups=ng,metrics=metrics)
    ext_heavy=np.array([m.GetNumHeavyAtoms() for m in mols[N:]])
    train_heavy=np.array([m.GetNumHeavyAtoms() for m in mols[:N]])
    summary=dict(N3_ge3=int((count[:,0]>=3).sum()),N5_ge3=int((count[:,1]>=3).sum()),
                 train_repeat_unit_heavy_median=float(np.median(train_heavy)),
                 ext_repeat_unit_heavy_median=float(np.median(ext_heavy)),
                 ext_repeat_unit_heavy_N5_success_median=float(np.median(ext_heavy[count[:,1]>=3])),
                 ext_repeat_unit_heavy_N5_failure_median=float(np.median(ext_heavy[count[:,1]<3])))
    report['n3_exploratory']=dict(frozen_prediction_sha=sha(a.frozen_short),eligibility=summary,**result)
    dump(a.out,report)
    print(summary,json.dumps({k:{'n':v['n'],'triangle_RBF':v['metrics']['triangle_RBF'],'morgan':v['metrics']['morgan']} for k,v in result.items()}))
if __name__=='__main__':main()
