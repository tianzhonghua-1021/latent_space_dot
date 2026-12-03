"""Matched, equal-Item repeated-spectrum kernel experiment on fixed R3 folds."""
from pathlib import Path
import argparse
import importlib.util
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'round6')]
import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from paper_transfer import b,ct,dump,load,old_modules,neighborhood,compare,tp,wf,threadpool_limits
from data import FILES
from source_checks import audit as audit_source

PEN = .3
OLD = wf.PRESETS.copy()
ADD = {
    'mean': {'mean_raw': 'meanR', 'mean_slope':'meanD'},
    'repeat': {'repeat_raw': 'repR', 'repeat_slope':'repD'},
    'count': {'count_only_branch': 'count'},
    'spread': {'within_spectrum_spread': 'spread'},
}
for name, arms in ADD.items():
    ADD[name] = {a:[('fullW',1.),('chain35',.10),(key,.35)] for a,key in arms.items()}
ADD['joint'] = ADD['repeat'] | ADD['spread']
ALL = OLD | {key:parts for tag in ADD.values() for key,parts in tag.items()}

def raw_spectra(source,X,y,g,ids,w):
    audit,_=audit_source(source,X,y,g,ids)
    source_script=next(source.glob('5_latent_1a_*.py'))
    spec=importlib.util.spec_from_file_location('frozen_1a_raw_reader',source_script)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    r=mod._raw_helpers()
    sourcepath=r.locate_source(source,None)
    meta,link,_=r.cohort(sourcepath,'CO2')
    spectra,grid=r.read_spectra(sourcepath,link,meta)
    source_audit=json.loads((source/FILES[0]).read_text(encoding='utf-8-sig'))
    assert meta.sid.tolist()==source_audit['source']['spectrum_ids']
    assert np.allclose(grid,w,atol=1e-9,rtol=0)
    idx={k:i for i,k in enumerate(ids)}
    item_name=np.array([r.group_id_string(z) for z in meta.Item])
    mask=np.isin(item_name,ids); row=np.array([idx[k] for k in item_name[mask]])
    assert np.allclose(np.log10(meta.CO2.to_numpy()[mask]),y[row],atol=1e-10,rtol=0)
    spectra=spectra[mask]
    n=np.bincount(row,minlength=len(ids));assert n.min()>=1
    H=(np.arange(len(ids))[:,None]==row[None,:]) / n[:,None]
    raw_mean=H@spectra
    err=np.max(np.abs(raw_mean-X['full']));assert err<1e-8,err
    same_rows=(row[:,None]!=row[None,:])
    distances=squareform(pdist(spectra,'sqeuclidean'))
    audit.update({'n_spectra':len(spectra),'n_items_one_spectrum':int((n==1).sum()),
                  'spectra_per_item_quantiles':np.quantile(n,[0,.25,.5,.75,1]),
                  'maximum_mean_spectrum_discrepancy':err,
                  'processed_exact_cross_item_pairs':int(np.triu((distances==0)&same_rows,1).sum())})
    return spectra,row,H,n,audit

def normalized(K,J):
    m=K.mean(0);z=m.mean()
    A=K-K.mean(1)[:,None]-m[None,:]+z
    B=J-J.mean(1)[:,None]-m[None,:]+z
    scale=max(A.trace()/len(A),1e-10)
    return A/scale,B/scale

def distance(A,B):
    norms=np.square(A).sum(1)
    return np.maximum(np.square(B).sum(1)[:,None]+norms[None,:]-2*B@A.T,0)

def pooled_kernels(S,row,H,n,w,t,v,mode):
    r=np.isin(row,t);s=np.isin(row,v)
    train_mean=H[t]@S
    mu=train_mean.mean(0);scale=np.maximum(train_mean.std(0),np.maximum(np.abs(train_mean).max(0)*.001,1e-8))
    Ts=np.clip((S[r]-mu)/scale,-6,6)
    Vs=np.clip((S[s]-mu)/scale,-6,6)
    wt=np.ones(len(w))
    wt[(w>=1120)&(w<=1200)]=np.sqrt(8)
    wt[(w>=3200)&(w<=3400)]=2
    Ts*=wt;Vs*=wt
    T=H[t][:,r];V=H[v][:,s]
    X,Y=T@Ts,V@Vs
    D=pdist(X,'sqeuclidean');den=np.median(D[D>1e-12])
    assert np.isfinite(den) and den>0
    Km,Jm=np.exp(-distance(X,X)/den),np.exp(-distance(X,Y)/den)
    Kr=T@np.exp(-distance(Ts,Ts)/den)@T.T
    Jr=V@np.exp(-distance(Ts,Vs)/den)@T.T
    # Local spread shrunk to multi-spectrum training Items. Single spectra give
    # no estimate and are assigned the train mean in this branch.
    def within(A,B,C):
        var=np.maximum(A@np.square(B)-np.square(C),0.)
        return np.stack([q.mean(1) for q in np.array_split(var,12,axis=1)],axis=1)
    tr,va=within(T,Ts,X),within(V,Vs,Y)
    ref=np.mean(tr[n[t]>1],axis=0) if np.any(n[t]>1) else tr.mean(0)
    weight=lambda m: (m-1)[:,None]/(m+3)[:,None]
    spread_t=weight(n[t])*(tr-ref);spread_v=weight(n[v])*(va-ref)
    diag=np.diag(Kr)
    record={'mean':normalized(Km,Jm),'repeat':normalized(Kr,Jr),'closest':Jm.max(1),
            'RBF_kernel_alignment_train':float(np.corrcoef(Km[np.triu_indices(len(Km),1)],Kr[np.triu_indices(len(Kr),1)])[0,1])}
    if mode=='raw':
        record['spread']=(spread_t,spread_v)
        record['spectral_coherence_train_item_median']=np.median((diag*n[t]-1)[n[t]>1]/(n[t]-1)[n[t]>1])
    return record

def run(X,y,g,w,names,mods,prior,spectra,row,H,n):
    modes=['locked',*ADD]
    preds={k:[] for k in modes}
    weights={k:[] for k in ADD}
    slopes=np.gradient(spectra,w,axis=1)
    keep_batch=b.batch
    support=[]; align=[]; coherence=[]
    current={}
    def batch(X,y,t,v,w,names):
        B=keep_batch(X,y,t,v,w,names)
        raw=pooled_kernels(spectra,row,H,n,w,t,v,'raw')
        slope=pooled_kernels(slopes,row,H,n,w,t,v,'slope')
        for key,Z in [('R',raw),('D',slope)]:
            B['mean'+key]=Z['mean']; B['rep'+key]=Z['repeat']
        # Do not give the regression any test labels, even for the diagnostic kernels.
        count=np.log1p(n[:,None])
        C,D,_=b.transform(count,t,v)
        B['count']=b.kernel(C,D,1)
        M,Q=raw['spread'];stack=np.concatenate((M,Q))
        M,Q,_=b.transform(stack,np.arange(len(M)),np.arange(len(M),len(stack)))
        B['spread']=b.kernel(M,Q,1)
        current.update(raw)
        return B
    try:
        b.batch=batch
        for seed in ct.FRESH:
            res={k:np.zeros(len(y)) for k in modes}
            ad=np.zeros(len(y))
            for i,(t,v) in enumerate(b.split(g,5,seed)):
                s=seed+37*(i+1)
                wf.PRESETS=ALL
                I={}
                for u,h in b.split(g[t],3,s+1009):
                    ps=wf.paths(X,y,g,w,names,t[u],t[h],mods,prior,s)
                    for name,z in ps.items():I.setdefault(name,np.zeros((len(z),len(t))))[:,h]=z
                Q=wf.paths(X,y,g,w,names,t,v,mods,prior,s)
                ad[v]=current['closest'];align.append(current['RBF_kernel_alignment_train'])
                coherence.append(current['spectral_coherence_train_item_median'])
                for k in modes:
                    extras=ADD.get(k,{})
                    wf.PRESETS=OLD | extras
                    use=['ref',*wf.PRESETS]
                    val,selection=wf.select({j:I[j] for j in use},{j:Q[j] for j in use},y[t],i)
                    key=f'blend_{PEN}'
                    res[k][v]=val[key]
                    if extras: weights[k].append(sum(selection[key][j] for j in extras))
            support.append(ad)
            for k in modes:preds[k].append(res[k])
            print('seed',seed,{k:round(b.r2(y,res[k]),4) for k in modes},flush=True)
    finally:
        b.batch=keep_batch
        wf.PRESETS=OLD
    P={k:np.array(p) for k,p in preds.items()}
    S=np.array(support)
    diag={'mean_extra_arm_weight':{k:float(np.mean(x)) for k,x in weights.items()},
          'repeat_raw_mean_raw_kernel_alignment_median':np.median(align),
          'distinct_replicate_RBF_similarity_median_of_fold_medians':np.median(coherence),
          'nearest_training_support_error':{},
          'by_replicate_count':{}}
    e0=np.abs(P['locked']-y);e1=np.abs(P['repeat']-y)
    q=np.quantile(S,[1./3,2./3])
    for tag,z in [('lower',S<=q[0]),('middle',(S>q[0])&(S<=q[1])),('higher',S>q[1])]:
        diag['nearest_training_support_error'][tag]={'n_seed_items':int(z.sum()),'locked_mae':e0[z].mean(),'repeat_mae':e1[z].mean()}
    for tag,z in [('1',n==1),('2-4',(n>=2)&(n<=4)),('5+',n>=5)]:
        diag['by_replicate_count'][tag]={'n_items':int(z.sum()),'locked_mae':e0[:,z].mean(),'repeat_mae':e1[:,z].mean()}
    return P,diag

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--external',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    z=a.parse_args()
    X,y,g,ids,w,names,_=load(z.source)
    with threadpool_limits(1):
        spectra,row,H,n,aud=raw_spectra(z.source,X,y,g,ids,w)
        cg,_=neighborhood(g)
        prior,_=tp.train_prior(ct.get_ext(z.external),g)
        mods=old_modules(z.source)
        old=json.loads((ROOT/'round3/weighted_fusion_results.json').read_text())
        result={'interpretation':'Same fixed full cohort as R3. Predictions are per Item; replicate count cannot become more labels or raise the weight of an Item.',
                'cohort_audit':aud,'seed_order':ct.FRESH}
        for tag,G in [('canonical',g),('chemical',cg)]:
            p,diag=run(X,y,G,w,names,mods,prior,spectra,row,H,n)
            base=np.array(old[tag]['plot_inputs']['prediction_by_seed']['blend_0.3'])
            assert np.allclose(p['locked'],base,rtol=1e-8,atol=1e-8),np.max(np.abs(p['locked']-base))
            result[tag]={'against_locked':compare(p,y,G),
                         'repeat_vs_matched_mean':compare({k:p[k] for k in ['mean','repeat']},y,G)['repeat'],
                         'diagnostics':diag}
            print(tag,{k:round(v['mean_r2'],4) for k,v in result[tag]['against_locked'].items()},flush=True)
            dump(z.out,result)
if __name__=='__main__':
    main()
