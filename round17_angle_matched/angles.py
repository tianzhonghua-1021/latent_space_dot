"""Matched equal-distance held-out test of directional amplification in polymer latent space."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data import load, neighborhood
from audits import dump
import benchmark as b

PRI=[981,2761,6577,12031,84421]
ALT=[int.from_bytes(hashlib.sha256(f'r11-fixed-fold-sensitivity-{i}'.encode()).digest()[:4],'big') for i in range(5)]
SP=['FTIR full','FTIR fine_full','RDKit','Polymer','Chain']
EPS=1e-10
CAL=[.05,.10,.15]
RNGSEED=160943
# Pair matrix holds distance, axial cosine and signed predicted direction.
def matrix(T,u,Z,G):
    d=cdist(T,T)
    u=np.asarray(u)/max(np.linalg.norm(u),EPS)
    p=T@u
    l=p[None,:]-p[:,None]
    cos=np.divide(abs(l),d,out=np.zeros_like(l),where=d>EPS).clip(0,1)
    i,j=np.triu_indices(len(Z),1); x=pdist(Z)[G[i]!=G[j]]
    sc=np.median(x[x>EPS]);assert sc>EPS
    return d/sc,cos,l

def make_matches(v,y,g,d,c,l,ad,tolf=.10,gap=.20,morgan=None):
    pk=[]
    for i in range(len(v)):
        elig=np.flatnonzero((g!=g[i])&(d[i]>EPS)&np.isfinite(d[i])&np.isfinite(c[i]))
        j,k=np.triu_indices(len(elig),1);j,k=elig[j],elig[k]
        dj,dk=d[i,j],d[i,k]; mean=(dj+dk)/2
        keep=(g[j]!=g[k])&(abs(dj-dk)<=tolf*mean)&(abs(c[i,j]-c[i,k])>=gap)
        if morgan is not None:keep&=abs(morgan[i,j]-morgan[i,k])<=.10
        j,k,mean=j[keep],k[keep],mean[keep]
        hi,lo=np.where(c[i,j]>c[i,k],j,k),np.where(c[i,j]>c[i,k],k,j)
        a=abs(y[lo]-y[i]);z=abs(y[hi]-y[i])
        dt=(d[i,hi]-d[i,lo])/mean
        delta=z-a
        score=lambda j: np.where((abs(y[j]-y[i])<EPS)|(abs(l[i,j])<EPS),.5,((y[j]-y[i])*l[i,j]>0).astype(float))
        pk.extend(zip(np.full(len(lo),v[i]),v[hi],v[lo],delta,(delta>EPS)+.5*(abs(delta)<=EPS),
                      z,a,dt,mean,c[i,hi],c[i,lo],np.maximum.reduce([np.full(len(lo),ad[i]),ad[hi],ad[lo]]),
                      score(hi),score(lo)))
    return np.array(pk).reshape(-1,14)

def safe_ratio(a,z):return np.divide(a,z,out=np.zeros_like(a,dtype=float),where=abs(z)>EPS)

def stats_by_group(records,G,extra=True):
    if not len(records):return None
    H=np.unique(G)[0:]; _,G=np.unique(G,return_inverse=True);ng=len(H)
    r=np.concatenate([np.column_stack((np.full(len(x),i),x)) for i,x in enumerate(records) if len(x)]) if any(map(len,records)) else np.empty((0,15))
    if not len(r):return None
    seeds=r[:,0].astype(int); t=r[:,1:4].astype(int); data=r[:,4:];delta,hit,hi,lo,rd,dist,ca,cb,AD,signH,signL=data.T
    per=np.bincount(seeds*len(G)+t[:,0]);w=1/per[seeds*len(G)+t[:,0]]
    w=w/np.bincount(seeds,weights=w)[seeds]  # equal seed totals, equal anchors within seed
    p=G[t]
    assert (p[:,0]!=p[:,1]).all() and (p[:,0]!=p[:,2]).all() and (p[:,1]!=p[:,2]).all()
    def est(w0):
        wb=w0/w0.sum(); x=wb@rd;z=wb@delta
        slope=safe_ratio(wb@(rd*delta)-x*z,wb@(rd*rd)-x*x)
        return np.array([z,wb@hit,wb@hi,wb@lo,x,z-slope*x])
    q=est(w)
    if extra:
        rng=np.random.default_rng(RNGSEED)
        W=rng.multinomial(ng,np.ones(ng)/ng,size=2000)
        boot=[]
        for m in np.array_split(W,20):
            c0,c1,c2=p.T
            a=m[:,c0]*m[:,c1]*m[:,c2]*w
            totals=a.sum(1)
            a=a[totals>EPS]/totals[totals>EPS,None]
            d0=a@delta;x=a@rd;sl=safe_ratio(a@(rd*delta)-x*d0,a@(rd*rd)-x*x)
            boot.append(np.column_stack((d0,a@hit,a@hi,a@lo,x,d0-sl*x)))
        bs=np.concatenate(boot)
        ci=np.quantile(bs,[.025,.975],axis=0).T;ci99=np.quantile(bs,[.005,.995],axis=0).T
    else:ci=None;ci99=None
    num=np.array([np.sum((p==k).any(1)*w*delta) for k in range(ng)])
    group_removed=np.array([est(w*(p!=k).all(1))[0] for k in range(ng) if np.sum(w*(p!=k).all(1))>EPS])
    return {'N_triplet_records':len(r),'unique_anchor_unordered_neighbors':len(np.unique(np.c_[t[:,0],np.sort(t[:,1:3],axis=1)],axis=0)),
            'n_anchors':len(set(t[:,0])),'n_groups':len(np.unique(p)),
            'delta':q[0],'hit':q[1],'high':q[2],'low':q[3],'distance_relative_diff':q[4],'distance_adjusted_delta':q[5],
            'conditional_CI95':ci,'conditional_CI99_sensitivity':ci99, 'seed_delta':[float(est(w*(seeds==j))[0]) if np.any(seeds==j) else None for j in range(len(records))],
            'signed_hit':[np.average(signH,weights=w),np.average(signL,weights=w)],
            'positive_group_removal_delta':est(w*(p!=np.argmax(num)).all(1))[0] if np.sum(w*(p!=np.argmax(num)).all(1))>EPS else None,
            'all_single_group_deletion_range':[group_removed.min(),group_removed.max()] if len(group_removed) else None,
            'cos_mean':[np.average(ca,weights=w),np.average(cb,weights=w)],
            'distance_quantiles':np.quantile(dist,[.1,.5,.9]),
            'mean_absolute_dist_noise':np.average(abs(rd),weights=w),
            'distance_bins':bins(dist,delta,hit,w,[0,.5,.85,1.15,1.6,np.inf]),
            'ad_bins':bins(AD,delta,hit,w,[0,.45,.55,.65,.75,1.01]),
            'cosine_gap_bins':bins(ca-cb,delta,hit,w,[.2,.3,.4,.5,1.01])}

def bins(x,delta,hit,w,edges):
    return [{'lo':lo,'hi':hi if np.isfinite(hi) else None,'N':int(j.sum()),
             'delta':np.average(delta[j],weights=w[j]) if j.any() else None,
             'hit':np.average(hit[j],weights=w[j]) if j.any() else None}
            for lo,hi in zip(edges[:-1],edges[1:]) for j in [(x>=lo-1e-12)&(x<hi-1e-12)]]

def read3f(source,ids,g,y):
    q=next((source/'5_latent_3f_outputs').glob('*.json'))
    j=json.loads(q.read_text(encoding='utf-8-sig'));c=j['cohort']
    assert np.array_equal(c['item_ids'],ids) and np.array_equal(c['canonical_groups'],g)
    np.testing.assert_allclose(c['CO2_log10_barrer'],y,atol=1e-10,rtol=0)
    X=j['panel_data'];assert X['space_order'][0]=='FTIR full'
    kd=X['pair_value_fields'].index('distance_over_train_median')
    ans=defaultdict(list)
    for rec in X['pairs_by_seed']:
        ij=np.array(rec['indices']);fi=np.array(rec['fold_id']);vv=np.array(rec['values'],float)
        for mode,jj,nm in [('ridge',0,'ridge'),('active',0,'active'),('ridge',2,'Fine 3f'),('ridge',3,'RDKit 3f')]:
            assert X['space_order'][2]=='FTIR fine_full' and X['space_order'][3]=='RDKit'
            kc=X['pair_value_fields'].index(mode+'_cosine')
            st=[]
            for f in np.unique(fi):
                sel=fi==f;a,c=ij[sel].T;v=np.unique([a,c]); aa=np.searchsorted(v,a);cc=np.searchsorted(v,c)
                D=np.full((len(v),len(v)),np.nan); C=D.copy();L=D.copy()
                D[aa,cc]=D[cc,aa]=vv[sel,jj,kd];cc0=vv[sel,jj,kc]
                C[aa,cc]=C[cc,aa]=abs(cc0);L[aa,cc]=cc0;L[cc,aa]=-cc0
                st.append(make_matches(v,y[v],g[v],D,C,L,np.zeros(len(v))))
            ans[nm].append(np.concatenate(st))
    return {k:stats_by_group(v,g) for k,v in ans.items()}

def run(e,d,G,y,seeds,info,D):
    opts=SimpleNamespace(scaling_mode='stable',scale_floor_relative=.001,z_limit=5.,
                         alphas=[.001,.01,.1,1.,10.,100.],gamma_factors=[.125,.5,1.,2.,8.])
    aggregate=defaultdict(list);hd3=[]; fine3=[];R=[]; allD=[]; allO=[]; allH=[]
    rng=np.random.default_rng(2861)
    for si,seed in enumerate(seeds):
        arm=defaultdict(list); O=np.empty(len(y)); H=np.empty(len(y));AD=np.empty(len(y))
        for fi,(t,v) in enumerate(b.split(G,5,seed)):
            assert not set(G[t]) & set(G[v])
            ad=D[np.ix_(v,t)].min(1);AD[v]=ad
            for name in SP:
                j=e.SPACES.index(name);X=d['A'][j];cov=d['coverage'][j]
                Z,T=e.prepare(X,t,v,cov,opts)['hd']
                g0,l,a,*_=e.tune_teacher(X,y,G,t,cov,opts,seed*1009+fi*37+17,3)
                q=e.coordinates(Z,T,y[t],opts.gamma_factors[g0],opts.alphas[l],opts.alphas[a])
                dd,cc,ll=matrix(T,q['w'],Z,G[t])
                arm[name].append(make_matches(v,y[v],G[v],dd,cc,ll,ad))
                if name=='FTIR fine_full':
                    ortho=Z-np.outer(Z@q['w'],q['w'])
                    W0=np.vstack([q['w'],e.basis(ortho)[0][:2]])
                    assert np.allclose(W0@W0.T,np.eye(3),atol=1e-8)
                    df3,cf3,lf3=matrix(T@W0.T,np.array([1.,0.,0.]),Z@W0.T,G[t])
                    i0,i1=np.triu_indices(len(v),1);ok=G[v[i0]]!=G[v[i1]]
                    fine3.append([spearmanr(dd[i0,i1][ok],df3[i0,i1][ok]).statistic,spearmanr(cc[i0,i1][ok],cf3[i0,i1][ok]).statistic,
                                  np.sum((Z@W0.T)**2)/np.sum(Z*Z)])
                    arm['Fine aligned 3D'].append(make_matches(v,y[v],G[v],df3,cf3,lf3,ad))
                    # Post-outcome sensitivity only: exclude incompleteness as
                    # a direct source and compare a mask-only negative control.
                    M=np.isfinite(X); alltrain=M[t].all(0)
                    vc=v[M[v][:,alltrain].all(1)]
                    for nm,Q0,v0,cv in [('Fine no-impute sensitivity',X[:,alltrain],vc,1.0),
                                        ('Fine missingness alone',M.astype(float),v,1.0)]:
                        if len(v0)<3 or Q0.shape[1]<3:continue
                        S,U=e.prepare(Q0,t,v0,cv,opts)['hd']
                        _,_,ab,*_=e.tune_teacher(Q0,y,G,t,cv,opts,seed*1009+fi*37+17,3)
                        _,lam=e.ridge_path(S@S.T,U@S.T,y[t],[opts.alphas[ab]])
                        sigma=S.T@lam[:,0]
                        dx=matrix(U,sigma,S,G[t])
                        arm[nm].append(make_matches(v0,y[v0],G[v0],*dx,D[np.ix_(v0,t)].min(1)))
                if name=='FTIR full':
                    O[v]=q['linear_pred']
                    z=Z-np.outer(Z@q['w'],q['w']);u=T-np.outer(T@q['w'],q['w'])
                    x,_=e.ridge_path(z@z.T,u@z.T,y[t],[opts.alphas[a]])
                    H[v]=x[:,0]
                    for cal in [.05,.15]:
                        arm[f'{cal:.2f}'].append(make_matches(v,y[v],G[v],dd,cc,ll,ad,cal))
                    arm['FTIR + Morgan distance matched'].append(make_matches(v,y[v],G[v],dd,cc,ll,ad,morgan=D[np.ix_(v,v)]))
                    _,null=e.ridge_path(Z@Z.T,T@Z.T,rng.permutation(y[t]),[opts.alphas[a]])
                    for mode,w0 in [('Active1',q['u']),('PC1',q['P'][0]),('Shuffled-label axis',Z.T@null[:,0])]:
                        ex=matrix(T,w0,Z,G[t])
                        arm[mode].append(make_matches(v,y[v],G[v],*ex,ad))
                    P=e.basis(z)[0][:2]; W=np.vstack([q['w'],P])
                    assert np.allclose(W@W.T,np.eye(3),atol=1e-8)
                    dd3,cc3,ll3=matrix(T@W.T,np.array([1.,0.,0.]),Z@W.T,G[t])
                    ij=np.triu_indices(len(v),1); ok=G[v[ij[0]]]!=G[v[ij[1]]]
                    hd3.append([spearmanr(dd[ij][ok],dd3[ij][ok]).statistic,
                                spearmanr(cc[ij][ok],cc3[ij][ok]).statistic,
                                np.sum((Z@W.T)**2)/np.sum(Z*Z)])
                    arm['Aligned 3D'].append(make_matches(v,y[v],G[v],dd3,cc3,ll3,ad))
        for key,a in arm.items():aggregate[key].append(np.concatenate(a))
        R.append([b.r2(y,O),b.r2(y,H)]);allD.append(AD);allO.append(O);allH.append(H)
        print(info,seed,len(aggregate['FTIR full'][-1]),R[-1],flush=True)
    out={k:stats_by_group(v,G) for k,v in aggregate.items()}
    AD=np.mean(allD,axis=0); P=np.stack([allO,allH]); err=(P-y)**2;ae=np.abs(P-y)
    order=np.argsort(AD,kind='stable'); cov=[]
    for f in [.5,.6,.7,.8,.9,1.]:
        ix=order[:int(np.ceil(f*len(y)))]
        cov.append({'coverage':len(ix)/len(y),'R2':1-err[:,:,ix].mean((1,2))/y[ix].var(),'MAE':ae[:,:,ix].mean((1,2))})
    ext=abs(y-np.median(y))>=np.quantile(abs(y-np.median(y)),.9)
    _,ig=np.unique(G,return_inverse=True)
    bg=np.bincount(ig,weights=err[0].mean(0)); t=ig!=np.argmax(bg)
    q={'coverage':cov,'distance_quartile_MAE':[ae[0][:,j].mean() for j in np.array_split(order,4)],
       'extreme_share_items':ext.mean(),'extreme_share_SSE':err[0][:,ext].sum()/err[0].sum(),
       'largest_cluster_share_SSE':bg.max()/bg.sum(),
       'R2_excluding_largest_error_group_posthoc':1-err[:,:,t].mean((1,2))/y[t].var()}
    return {'seeds':seeds,'summary':out,'HD_vs_3D':np.stack(hd3),'Fine_HD_vs_3D':np.stack(fine3),'HD_vs_orthogonal_R2':R,'AD':q}

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--source',type=Path,required=True)
    a.add_argument('--out',type=Path,default=Path(__file__).with_name('panel_data.json'));q=a.parse_args()
    _,y,g,ids,_,_,src=load(q.source)
    p=next(q.source.glob('5_latent_3e_*.py')); spec=importlib.util.spec_from_file_location('e3',p)
    e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
    d=e.load(SimpleNamespace(input_1a=next((q.source/'5_latent_1a_outputs').glob('*.json')),
                             input_3a=next((q.source/'5_latent_3a_outputs').glob('*.json')),target='CO2'))
    assert np.array_equal(d['ids'],ids) and np.array_equal(d['groups'],g)
    cg,n=neighborhood(g);assert n==0 and len(set(cg))==88
    f=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);fp=[f.GetFingerprint(Chem.MolFromSmiles(s)) for s in g]
    D=1-np.array([DataStructs.BulkTanimotoSimilarity(a,fp) for a in fp])
    out={'cohort':{'Items':len(y),'canonical_groups':len(set(g)),'chemistry_clusters':len(set(cg))},'source':src['commit'],
         'CI_columns':['delta','hit','high','low','distance_relative_diff','distance_adjusted_delta'],
         'reference_3f':read3f(q.source,ids,g,y),'tests':{}}
    with threadpool_limits(1):
        for k,seeds in [('strict',PRI),('strict_alt',ALT)]:
            out['tests'][k]=run(e,d,cg,y,seeds,k,D);dump(q.out,out)
    assert q.out.stat().st_size<=10_000_000

if __name__=='__main__':main()
