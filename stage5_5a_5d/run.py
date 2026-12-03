"""Nested, shared-fold Stage 5 experiments. See PROTOCOL.md."""
import argparse, hashlib, json, sys, subprocess
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import core as c
from core import b
from audits import dump
EPS=1e-12
ANGLES=['ridge','active','pca','local','shuffled']
NAMES=['5a','5b','5c','5d']
def arr_rank(x,y,d):
    u=np.column_stack([rankdata(x[:,j]) for j in range(x.shape[1])]).astype(float)
    v=rankdata(y); z=rankdata(d); z=z-z.mean()
    u=(u-u.mean(0));v=v-v.mean()
    den=max(z@z,EPS)
    return (u-np.outer(z,z@u/den))/len(z),(v-z*(z@v/den))/len(z)
def weighted(Q,x,y):
    s=np.maximum(Q.sum(1),EPS); xx=Q@x;yy=Q@y
    den=np.sqrt(np.maximum((Q@(x*x)-xx*xx/s)*(Q@(y*y)-yy*yy/s),EPS))
    return (Q@(x*y)-xx*yy/s)/den
def row_pairs(Q,y,G,ad,rng):
    Z,T=Q['Z'],Q['T'];F=c.unit(Q['H']); n=len(T);i,j=np.triu_indices(n,1);mask=G[i]!=G[j];i,j=i[mask],j[mask]
    d=T[j]-T[i];dist=np.linalg.norm(d,axis=1);good=dist>1e-10;D=c.unit(d)
    global_angle=np.abs(D@np.stack([Q['w'],Q['u'],Q['pca'][0]]).T)
    local=lambda U:.5*(abs(np.sum(D*U[i],axis=1))+abs(np.sum(D*U[j],axis=1)))
    corr=local(F)
    v=np.linalg.norm(Q['H'],axis=1);valid0=v>=np.quantile(np.linalg.norm(Q['G'],axis=1),.10)
    shuffled=np.zeros((len(i),24))
    for k in range(24):
        h=np.arange(n)
        order0=np.argsort(ad[valid0]);eligible=np.flatnonzero(valid0)
        for r in np.array_split(eligible[order0],2):h[r]=rng.permutation(r)
        shuffled[:,k]=local(F[h])
    pair=np.column_stack([global_angle,corr,shuffled])
    A=dict(i=i,j=j,dist=dist,gap=abs(y[j]-y[i]),X=pair,valid=valid0[i]&valid0[j]&good,coherence=np.sum(F[i]*F[j],axis=1),
           pair_AD=np.maximum(ad[i],ad[j]),tested_items=int(valid0.sum()),all_test_items=len(T),gradient_valid=valid0,
           gradient_norm=v,align=F@Q['w'])
    return A
def residuals(A,allowed,global_id,raw_y,low_threshold):
    m=A['valid']&allowed; ix=np.flatnonzero(m)
    if len(ix)<12:return None
    d=A['dist'][ix];X=A['X'][ix];y=A['gap'][ix]
    bb=np.searchsorted(np.unique(np.quantile(d,[.25,.5,.75])),d,side='right')
    for k in np.unique(bb):
        q=(bb==k)
        if q.sum()<6:return None # common exact rows needed for paired interaction
    x=np.empty_like(X);z=np.empty(len(y))
    for k in np.unique(bb):
        q=(bb==k);x[q],z[q]=arr_rank(X[q],y[q],d[q])
    gi,gj=global_id[A['i'][ix]],global_id[A['j'][ix]]
    ends=np.stack([gi,gj],axis=1)
    # Same test pair membership across A/B/C/D and every permutation.
    ad=A['pair_AD'][ix]
    low=(np.minimum(raw_y[gi],raw_y[gj])<=low_threshold)
    keep=abs(y)>0  # tie outcomes are retained; also report low-tail sensitivity.
    return x,z,ends,ad,low
def concatenate(P):
    return tuple(np.concatenate(z,axis=0) for z in zip(*[v for v in P if v is not None]))
def make_weights(W,ends,idg,batch=80):
    gi,gj=idg[ends].T
    for a in np.array_split(W,max(1,int(np.ceil(len(W)/batch)))):
        yield a[:,gi]*a[:,gj]
def xcorr(x,y):
    return weighted(np.ones((1,len(y))),x,y)[0]
def pair_summary(rows,G):
    if not any(r is not None for r in rows):return None,None
    ix,W=c.bootstrap(G)
    X,y,end,ad,low=concatenate(rows)
    def metric(X,y,Q):
        k=[weighted(Q,X[:,i],y) for i in range(4)]
        ctl=np.mean([weighted(Q,X[:,i],y) for i in range(4,X.shape[1])],axis=0)
        return np.column_stack([*k,ctl])
    mean=metric(X,y,np.ones((1,len(y))))[0]
    # Keep the same eligibility and ranks in every bootstrap replicate.
    all0=np.concatenate([metric(X,y,q) for q in make_weights(W,end,ix)])
    z=np.column_stack((all0,all0[:,3]-all0[:,0],all0[:,3]-all0[:,1],all0[:,3]-all0[:,4]))
    C=np.quantile(z,[.025,.975],axis=0).T
    bs=[]
    for lo,hi in zip([0,.45,.55,.65,.75],[.45,.55,.65,.75,1.01]):
        q=(ad>=lo)&(ad<hi)
        bs.append({'lo':lo,'hi':hi,'n':int(q.sum()),'rho':metric(X[q],y[q],np.ones((1,q.sum())))[0] if q.sum()>20 else None})
    q=~low
    d={'rho':mean,'CI95':C[:5],'gain_local_ridge':mean[3]-mean[0], 'gain_local_active':mean[3]-mean[1],
       'gain_local_shuffle':mean[3]-mean[4],'gain_CI95':C[5:],'n_pairs':len(X),
       'unique_item_pairs':len(np.unique(np.sort(end,axis=1),axis=0)),
       'n_groups':len(np.unique(ix[end])),'AD_bins':bs,'exclude_low_tail_posthoc':metric(X[q],y[q],np.ones((1,q.sum())))[0] if q.sum()>20 else None}
    return d,z
def geom_diag(A,Q,refits,geo):
    v=A['valid'];d=A['dist'][v];ca=A['coherence'][v]
    if len(ca):
        e=np.unique(np.quantile(d,[.25,.5,.75]));g=np.searchsorted(e,d,side='right')
        y=[np.mean(ca[g==j]) if np.any(g==j) else None for j in range(4)]
        a=[np.mean(abs(ca[g==j])) if np.any(g==j) else None for j in range(4)]
    else:a=y=[None]*4
    gn=A['gradient_valid']; ad=Q['AD_points'];
    return {'train_geometry':geo,'signed_by_distance_quartile':y,'axial_by_distance_quartile':a,
            'test_axis_cosine':np.mean(abs(A['align'][gn])) if gn.any() else None,
            'test_gradient_eligibility':gn.mean(),'test_gradient_norm_median':np.median(A['gradient_norm']),
            'refit_stability':np.mean(refits[gn]) if gn.any() else None,
            'refit_stability_by_AD':[np.mean(refits[gn&(ad>=lo)&(ad<hi)]) if np.any(gn&(ad>=lo)&(ad<hi)) else None
                                    for lo,hi in zip([0,.45,.55,.65,.75],[.45,.55,.65,.75,1.01])],
            'gradient_energy':np.cumsum(Q['ageom'])[np.minimum(len(Q['ageom']),c.KSET)-1],
            'unit_gradient_energy':np.cumsum(Q['unit_energy'])[np.minimum(len(Q['unit_energy']),c.KSET)-1],
            'effective_rank_raw':c.ent_rank(Q['ageom']),'effective_rank_unit':c.ent_rank(Q['unit_energy'])}
def loader_audit(source,d):
    pin=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    q=next((source/'5_latent_4f4_outputs').glob('*.json'));j=json.loads(q.read_text(encoding='utf-8-sig'))
    h=next((source/'5_latent_4f3_outputs').glob('*.json'))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert j['reference_4f3']['sha256']==sha(h)
    for k in ('1a','3a'):
        assert j['source'][k]['sha256']==d['source'][k]['sha256']
    co=j['cohort'];assert np.array_equal(co['item_ids'],d['ids']) and np.array_equal(co['canonical_groups'],d['groups'])
    np.testing.assert_allclose(co['CO2_log10_barrer'],d['y'],atol=1e-10,rtol=0)
    return {'commit':pin,'4f4_SHA256':sha(q),'4f3_SHA256':sha(h),'matched_cohort':len(co['item_ids']),
            'raw_reference_metrics':{n:{'partial_rank_rho':v['partial_rank_rho'],'partial_rank_CI':v['partial_rank_CI']}
                                     for n,v in zip(j['panel_data']['spaces'],j['panel_data']['summary'])},
            'reference_prediction_metrics':j['panel_data']['prediction_metrics']}
def loadings(d,spaces):
    out={}
    for j,n in enumerate(c.SP):
        names=np.asarray(d['names'][j],str);Q=spaces[n];M=np.stack(Q)
        count=np.sum(np.isfinite(M),axis=0)
        Z=np.nan_to_num(M)
        signed=Z.sum(0)/np.maximum(count,1);absolute=abs(Z).sum(0)/np.maximum(count,1)
        agreement=np.abs(np.sum(np.sign(Z),0))/np.maximum(count,1)
        q=np.argsort(-absolute,kind='stable')[:12]
        arms=c.optional_masks(names,n)
        out[n]={'top_features':[{'feature':names[k],'mean_signed_loading':signed[k],'mean_abs_loading':absolute[k],
                                   'abs_sign_agreement':agreement[k],'n_folds_with_feature':count[k]} for k in q],
                'group_weight_energy':{k:float(np.mean(np.sum(Z[:,v]**2,axis=1))) for k,v in arms.items()},
                'cross_fold_axis_cosine_approx':float(np.mean((c.unit(Z)@c.unit(Z).T)[np.triu_indices(len(Z),1)]))}
    return out
def point_ad(P,y,AD,G):
    order=np.argsort(AD.mean(0),kind='stable');e=(P['HD RBF']-y)**2
    cov=[]
    for ca in [.5,.6,.7,.8,.9,1.]:
        j=order[:int(np.ceil(ca*len(y)))]
        cov.append({'coverage':len(j)/len(y), 'R2':{k:1-np.mean((P[k][:,j]-y[j])**2)/y[j].var()
                        for k in ['HD RBF','HD Ridge','Router','CV selector','Ridge1']},
                    'MAE':{k:np.mean(abs(P[k][:,j]-y[j])) for k in ['HD RBF','HD Ridge','Router','CV selector','Ridge1']}})
    _,gg=np.unique(G,return_inverse=True);loss=np.bincount(gg,weights=e.mean(0));j=gg!=np.argmax(loss)
    return {'coverage':cov,'extreme_share_SSE':e[:,abs(y-np.median(y))>=np.quantile(abs(y-np.median(y)),.9)].sum()/e.sum(),
            'max_cluster_share_SSE':loss.max()/loss.sum(),'posthoc_R2_rm_max_error_cluster':1-np.mean(e[:,j])/y[j].var(),
            'nearest_vs_farthest_quartile_MAE':[np.mean(abs(P['HD RBF'][:,q]-y[q])) for q in np.array_split(order,4)]}
def run(d,G,seeds,mode,D):
    y=d['y'];n=len(y)
    AD=np.zeros((len(seeds),n)); pp=defaultdict(dict)
    summaries=defaultdict(list);angles=defaultdict(list);matches=defaultdict(list); L=defaultdict(list)
    routing=defaultdict(Counter); winners=defaultdict(Counter)
    for si,s in enumerate(seeds):
        splits=list(c.e.splits(G,np.arange(n),5,s)) if mode=='canonical' else b.split(G,5,s)
        for fi,(t,v) in enumerate(splits):
            rng=np.random.default_rng(int(s)+1789*(fi+1)); ad=D[np.ix_(v,t)].min(1);AD[si,v]=ad;low_threshold=np.quantile(y[t],.1)
            assert not set(G[t])&set(G[v])
            E={}
            for j,name in enumerate(c.SP):
                X=d['A'][j];cv=d['coverage'][j];seed=c.opt_seed(s,fi)
                Q=c.teacher(X,y,G,t,v,cv,seed);Q['AD_points']=ad
                geo=c.geometry(Q,G[t]);P,win=c.nested_outputs(X,y,G,t,v,cv,seed,Q,c.optional_masks(d['names'][j],name))
                arm=c.route(geo);routing[name][arm]+=1;winners[name][win]+=1
                P['Router']=P[arm];P['CV selector']=P[win]
                for k,z in P.items():pp[name].setdefault(k,np.full((len(seeds),n),np.nan))[si,v]=z
                F=row_pairs(Q,y[v],G[v],ad,rng)
                ref=c.gradient_refits(Q,y[t],G[t],rng)
                summaries[name].append(geom_diag(F,Q,ref,geo))
                angles[name].append(residuals(F,np.ones_like(F['valid']),v,y,low_threshold))
                E[name]=F
                co=c.e.prepare(X,t,v,cv,c.OPT);z=np.full(X.shape[1],np.nan);z[co['feature_indices']]=Q['w'];L[name].append(z)
            A=E['FTIR fine_full'];B=E['Chain']; assert np.array_equal(A['i'],B['i']) and np.array_equal(A['j'],B['j'])
            common=A['valid']&B['valid']
            ra,rb=residuals(A,common,v,y,low_threshold),residuals(B,common,v,y,low_threshold)
            if ra is not None and rb is not None:
                assert np.array_equal(ra[2],rb[2])
                matches['fine'].append(ra);matches['chain'].append(rb)
        print(mode,s,[(k,round(b.r2(y,pp[k]['HD RBF'][si]),3)) for k in ('FTIR fine_full','Chain')],flush=True)
    assert all(np.isfinite(v).all() for m in pp.values() for v in m.values())
    a={k:{'pairs':pair_summary(p,G)[0],'fold_diagnostics':summaries[k]} for k,p in angles.items()}
    u,uu=pair_summary(matches['fine'],G);v,vv=pair_summary(matches['chain'],G)
    # Same bootstrap count vector and exactly the same endpoint rows in each modality.
    contrast=vv[:,5]-uu[:,5]
    result={k:c.sse_summary(v,y,G)[0] for k,v in pp.items()}
    pred={n:{k:z for k,z in v.items() if not k.startswith('drop:')} for n,v in result.items()}
    bd={n:{'curves':z,'rank_marker':next(k for k in c.KSET if z[f'Active{k}']['R2']>=max(z[f'Active{a}']['R2'] for a in c.KSET)-.02),
           'noninferior_vs_HD_RBF': [k for k in c.KSET if z[f'Active{k}']['delta_HDRBF_CI95'][0]>=-.02],
           'noninferior_vs_HD_Ridge': [k for k in c.KSET if z[f'Active{k}']['delta_HDRidge_CI95'][0]>=-.02]}
        for n,z in pred.items()}
    ab={n:{k[5:]:z|{'point_delta_HDRidge':z['R2']-res['HD Ridge']['R2']} for k,z in res.items() if k.startswith('drop:')} for n,res in result.items()}
    rt={n:{'route_counts':routing[n],'CV_selector_counts':winners[n],'arms':{k:v[k] for k in ['Router','CV selector','HD Ridge','HD RBF','Ridge1','Active3']},
           'AD':point_ad(pp[n],y,AD,G)} for n,v in pred.items()}
    return [
        {'by_space':a,'common_endpoints':{'fine':u,'chain':v,'chain_minus_fine_gain_Ridge':v['gain_local_ridge']-u['gain_local_ridge'],
                                         'CI95_chain_minus_fine_gain_Ridge':np.quantile(contrast,[.025,.975])}},
        bd,{'loadings':loadings(d,L),'drop_controls':ab},rt]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--protocol',choices=['strict','strict_alt','canonical']);z=p.parse_args()
    z.out.mkdir(parents=True,exist_ok=True)
    d=c.paths(z.source);info=loader_audit(z.source,d);g=d['groups']; y=d['y']; cg,n=c.neighborhood(g)
    assert n==0 and len(y)==124 and len(set(g))==116 and len(set(cg))==88
    D=c.ad_morgan(g)
    result=[{'source':info,'spaces':c.SP,'cohort':{'Items':len(y),'canonical':116,'chemistry':88},'tests':{}} for _ in NAMES]
    with threadpool_limits(1):
        for name,G,seeds in [('strict',cg,c.PRI),('strict_alt',cg,c.ALT),('canonical',g,c.CAN)]:
            if z.protocol and z.protocol!=name:continue
            U=run(d,G,seeds,name,D)
            for i in range(len(NAMES)):
                result[i]['tests'][name]=U[i];dump(z.out/f'{NAMES[i]}_panel_data.json',result[i])
    assert all((z.out/f'{n}_panel_data.json').stat().st_size<10_000_000 for n in NAMES)
if __name__=='__main__':main()
