"""Same-capacity separate vs joint axes in the R11 component-kernel geometry."""
import argparse, hashlib, json, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.stats import spearmanr
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'round11_latent_directions'))
import fixed_directions as f
d=f.d; b=d.b; wf=d.wf
BUDGETS=(1,3,5,8,12)
FEAT=('FTIR','Fine','RDKit','Polymer','Chain')
WGT=np.array([1.14,.14,.10,.10,.15])
METHODS=tuple([f'{s}{k}' for s in ('joint','separate','pca') for k in BUDGETS]+
              ['five_full','drop_contrast','drop_matched','drop_fine','drop_ftir','drop_both','balanced5','lateR5to1']+[f'{s}{k}' for s in ('jointR','separateR') for k in BUDGETS])
EPS=1e-10

def coordinates(K,J):
    z,U=eigh((K+K.T)/2,check_finite=False)
    ok=z>max(EPS,z.max()*1e-11)
    L=z[ok];V=U[:,ok]
    T=V*np.sqrt(L);Q=J@V/np.sqrt(L)
    np.testing.assert_allclose(T@T.T,K,atol=2e-8,rtol=1e-8)
    # All training coordinates span the range; only null directions vanish.
    np.testing.assert_allclose(Q@T.T,J,atol=5e-7,rtol=1e-8)
    return T,Q
def normalize(T,V):
    m=T.mean(0);T=T-m;V=V-m
    c=np.sqrt(np.mean(np.sum(T*T,axis=1)))
    assert c>0
    return T/c,V/c
def pls_axes(X,y,k,shrink=None):
    # NIPALS X deflation; carry map from deflated inputs to initial features,
    # so the returned orthogonal span retains the same scores.
    A=X.copy();r=y-y.mean(); basis=[]
    for _ in range(k):
        v=A.T@r if shrink is None else A.T@np.linalg.solve(A@A.T+shrink*np.eye(len(A)),r)
        q=np.linalg.norm(v)
        if q<EPS:break
        v/=q;s=A@v;z=s@s
        if z<EPS:break
        p=A.T@s/z
        # Map the accumulated deflation pairs back to the original feature space below.
        basis.append((v,p))
        A-=np.outer(s,p);r-=s*(s@r/z)
    if not basis:raise ValueError('No PLS directions')
    M=[]
    for j,(v,_) in enumerate(basis):
        w=v.copy()
        for u,p in reversed(basis[:j]):w-=u*(p@w)
        M.append(w)
    Q=np.linalg.qr(np.stack(M,axis=1),mode='reduced')[0]
    if (X@Q[:,0])@(y-y.mean())<0:Q[:,0]*=-1
    return Q
def greedy(T,dirs,y,budget):
    mu=y-y.mean();n=len(T[0]);counts=np.zeros(len(T),dtype=int)
    Z=np.empty((n,0));choices=[]
    for _ in range(budget):
        scores=np.full(len(T),np.inf)
        for j in range(len(T)):
            k=counts[j]
            if k>=dirs[j].shape[1]:continue
            A=np.column_stack((Z,T[j]@dirs[j][:,k]))
            H=A.T@A;H.flat[::len(H)+1]+=.04
            err=mu-A@np.linalg.solve(H,A.T@mu)
            scores[j]=err@err
        q=int(np.argmin(scores));assert np.isfinite(scores[q])
        Z=np.column_stack((Z,T[q]@dirs[q][:,counts[q]]))
        choices.append((q,int(counts[q])));counts[q]+=1
    return counts,choices
def scale(T,V,w):return T*np.sqrt(w),V*np.sqrt(w)
def pair(T,V):return T@T.T,V@T.T
def join(A):return tuple(np.column_stack(z) for z in zip(*A))
def rm(T,V,u):return T-np.outer(T@u,u),V-np.outer(V@u,u)
def abs_cos(x,y):
    return float(abs(x@y)/max(np.linalg.norm(x)*np.linalg.norm(y),EPS))
def paired_spectrum(X,y,g,t,v,w,names,prior,B,raw_probe=None):
    spec,L,r=b.transform(X['full'],t,v);w0=w[r]
    m=np.sqrt(np.where((w0>=1120)&(w0<=1200),8.,np.where((w0>=3200)&(w0<=3400),4.,1.)))
    A,C=normalize(spec*m,L*m)
    u,j=d.fit_held_training_groups(*b.kernel(spec,L,'linear'),(y-prior)[t],.50,g[t])
    W,J=normalize(u[:,None],j[:,None])
    FTIR=join([scale(A,C,1.),scale(W,J,.14)])
    fine,F,z=b.transform(X['fine'],t,v,mincov=.55)
    u0=np.array(names['fine'])[z]
    # PLS axis in the same tail subspace as historical R11.
    U,V=d.top_pcs(fine,F,k=8,tail=True)
    fine0=np.where(np.isin(u0,['2800-3100 Area','2800-3100 Height']),1.,
             np.where(np.isin(u0,['3100-3600 Area','3100-3600 Height']),-1.,0.))
    assert np.count_nonzero(fine0)>=2
    # Orthogonal projection of the contrast into the exact tail feature span.
    _,E=np.linalg.eigh(fine.T@fine)
    full_pc=E[:,-8:]
    physical=fine0-full_pc@(full_pc.T@fine0);physical/=np.linalg.norm(physical)
    F0,F1=normalize(U,V);F0,F1=scale(F0,F1,.14)
    blocks=[FTIR,(F0,F1)]
    named=[None,u0]
    for key in ('rdkit','polymer'):
        let,letv,jj=b.transform(X[key],t,v,mincov=.75)
        a,c=normalize(let,letv);blocks.append(scale(a,c,.10));named.append(np.array(names[key] if key in names else [str(i) for i in range(X[key].shape[1])])[jj])
    a,c=coordinates(*B['chain35'])
    blocks.append(scale(a,c,.15));named.append(None)
    for k,(a,c),wt in [('fullW',scale(A,C,1.),1.),('full_co2_axis',scale(W,J,.14),.14),
                        ('tail8',(F0,F1),.14),('rdkitL',blocks[2],.1),('polymerL',blocks[3],.1),('chain35',blocks[4],.15)]:
        p,q=pair(a,c)
        np.testing.assert_allclose(p,B[k][0]*wt,atol=2e-8)
        np.testing.assert_allclose(q,B[k][1]*wt,atol=3e-7)
    Z,T=join(blocks);TZ,VZ=zip(*blocks);res=(y-prior)[t]
    M=pls_axes(Z,res,max(BUDGETS))
    separate=[pls_axes(a,res,max(BUDGETS)) for a in TZ]
    _,choices=greedy(TZ,separate,res,max(BUDGETS))
    _,_,J0=np.linalg.svd(Z,full_matrices=False);J0=J0.T
    A={}
    # Match dimensionality and full original kernel scale, not each reduced trace.
    den=sum(WGT)
    for k in BUDGETS:
        assert M.shape[1]>=k
        q=np.column_stack([TZ[i]@separate[i][:,j] for i,j in choices[:k]])
        r=np.column_stack([VZ[i]@separate[i][:,j] for i,j in choices[:k]])
        A['joint'+str(k)]=pair(Z@M[:,:k]/np.sqrt(den),T@M[:,:k]/np.sqrt(den))
        A['separate'+str(k)]=pair(q/np.sqrt(den),r/np.sqrt(den))
        A['pca'+str(k)]=pair(Z@J0[:,:k]/np.sqrt(den),T@J0[:,:k]/np.sqrt(den))
    Q0=np.column_stack([a@q[:,0] for a,q in zip(TZ,separate)])
    Q1=np.column_stack([a@q[:,0] for a,q in zip(VZ,separate)])
    A['balanced5']=pair(Q0/np.sqrt(den),Q1/np.sqrt(den))
    MR=pls_axes(Z,res,max(BUDGETS),shrink=.12)
    SR=[pls_axes(a,res,max(BUDGETS),shrink=.12) for a in TZ]
    _,cr=greedy(TZ,SR,res,max(BUDGETS))
    # Same final dimension, explicitly allowed 5 upstream single-view axes.
    VA=np.column_stack([z@u[:,0] for z,u in zip(TZ,SR)])
    VB=np.column_stack([z@u[:,0] for z,u in zip(VZ,SR)])
    VA1=pls_axes(VA,res,1,shrink=.12)
    A['lateR5to1']=pair(VA@VA1/np.sqrt(den),VB@VA1/np.sqrt(den))
    for k in BUDGETS:
        assert MR.shape[1]>=k
        aa=np.column_stack([TZ[i]@SR[i][:,j] for i,j in cr[:k]])
        bb=np.column_stack([VZ[i]@SR[i][:,j] for i,j in cr[:k]])
        A['jointR'+str(k)]=pair(Z@MR[:,:k]/np.sqrt(den),T@MR[:,:k]/np.sqrt(den))
        A['separateR'+str(k)]=pair(aa/np.sqrt(den),bb/np.sqrt(den))
    # Compare removal to a variance-matched direction orthogonal to the contrast.
    u,v=rm(F0,F1,physical);E,P=np.linalg.eigh(u.T@u);var=np.square(F0@physical).sum()
    j=int(np.argmin(np.where(E>EPS,abs(np.log(np.maximum(E,EPS)/max(var,EPS))),np.inf)))
    ctrl=P[:,j]; ratio=var/E[j]; c0,c1=rm(F0,F1,ctrl)
    late={'five_full':blocks,'drop_fine':[blocks[i] for i in [0,2,3,4]],
          'drop_ftir':blocks[1:],'drop_both':blocks[2:],
          'drop_contrast':[blocks[0],(u,v),*blocks[2:]],'drop_matched':[blocks[0],(c0,c1),*blocks[2:]]}
    for k,B0 in late.items():
        z,u=join(B0);A[k]=pair(z/np.sqrt(den),u/np.sqrt(den))
    diag=None
    if raw_probe is not None:
        cuts=np.cumsum([0]+[v.shape[1] for v in TZ]);s=np.split(M[:,0],cuts[1:-1]);r=np.split(M[:,1:5],cuts[1:-1])
        scores=np.stack([a@q for a,q in zip(VZ,s)],axis=1);tot=scores.sum(1)
        # Direct backprojection for linear Fine; aliases for other blocks
        # use held-out associations with observed raw descriptors.
        x,keys=raw_probe
        jparts=np.split(MR[:,0],cuts[1:-1])
        rscores=np.stack([a@q for a,q in zip(VZ,jparts)],axis=1)
        p=np.full((len(keys),len(FEAT)),np.nan)
        pr=p.copy()
        for i in range(len(keys)):
            mark=np.isfinite(x[:,i])  # x passed already test-aligned
            for j in range(len(FEAT)):
                if mark.sum()>=6 and np.ptp(x[mark,i])>EPS and np.ptp(scores[mark,j])>EPS:
                    p[i,j]=spearmanr(x[mark,i],scores[mark,j]).statistic
                if mark.sum()>=6 and np.ptp(x[mark,i])>EPS and np.ptp(rscores[mark,j])>EPS:
                    pr[i,j]=spearmanr(x[mark,i],rscores[mark,j]).statistic
        manual=[k for k in range(len(u0)) if '2800-3100' in u0[k] or '3100-3600' in u0[k]]
        diag={'axis1_energy':[q@q for q in s],
              'ridge_first_axis_energy':[q@q for q in jparts],
              'ridge_first_vs_own_first_cosine':[abs_cos(q,h[:,0]) for q,h in zip(jparts,SR)],
              'ridge_manual_fine_axis_cosine':abs_cos(jparts[1],physical),
              'ridge_first_heldout_component_correlation':[
                  np.corrcoef(a@q,T@MR[:,0])[0,1] for a,q in zip(VZ,np.split(MR[:,0],cuts[1:-1]))],
              'axis2_to5_energy':[np.mean(np.sum(q*q,axis=0)) for q in r],
              'own_joint_block_vs_own_first_cosine':[abs_cos(u,w0[:,0]) for u,w0 in zip(s,separate)],
              'standalone_component_correlation':[np.corrcoef(scores[:,i],tot)[0,1] for i in range(5)],
              'manual_fine_axis_cosine':abs_cos(s[1],physical),
              'fine_physical_to_matched_variance_ratio':ratio,
              'top_separate_allocation':[int(j) for j,r in choices],
              'fine_manual_loadings':{str(u0[i]):float(s[1][i]) for i in manual},
              'probe_rank_correlations':p,'ridge_probe_rank_correlations':pr}
    return A,diag

def probe_inputs(X,w,names,g):
    ranges=[(1120,1200),(1740,1800),(2800,3100),(3200,3400)]
    D=[X['full'][:,(w>=a)&(w<=e)].mean(1) for a,e in ranges]
    N=[f'raw FTIR mean {a}-{e}' for a,e in ranges]
    for key in ['fine','rdkit','chain']:
        name=names[key]
        for i,n in enumerate(name):
            sub=(key=='rdkit' or key=='fine' and n in ['2800-3100 Area','2800-3100 Height','3100-3600 Area','3100-3600 Height'] or
                 key=='chain' and n in ['N5_r3.0A_beta1_per_atom_sd','N5_backbone_torsion_cos_mean','N5_inter_repeat_contact_fraction_4A_mean','N3_Rg_heavy_A_mean'])
            if sub:D.append(X[key][:,i]);N.append(f'{key}: {n}')
    H,Q=d.motif_density(g)
    for i,k in enumerate(H):
        D.append(Q[:,i]);N.append('SMARTS: '+k)
    return np.column_stack(D),N

def get_paths(X,y,g,w,names,t,v,mods,prior,s,R=None):
    keep=b.batch;old=wf.PRESETS; diag=[]
    base=f.restore(keep,prior,g)
    def add(X,y,t,v,w,names):
        B=base(X,y,t,v,w,names)
        C,z=paired_spectrum(X,y,g,t,v,w,names,prior,B,R)
        B.update(C)
        if z is not None:diag.append(z)
        return B
    try:
        b.batch=add
        wf.PRESETS=d.OLD|{'axis_plus_tail':f.SET['axis_plus_tail']}|{x:[(x,1)] for x in METHODS}
        Z=wf.paths(X,y,g,w,names,t,v,mods,prior,s)
    finally:
        b.batch=keep;wf.PRESETS=old
    return Z, (diag[0] if diag else None)

def select(T,V,y,key,select_index):
    prev=wf.PRESETS; wf.PRESETS=d.OLD|{key:f.SET['axis_plus_tail'] if key=='axis_plus_tail' else [(key,1)]}
    A=['ref',*wf.PRESETS]
    try: C,z=wf.select({a:T[a] for a in A},{a:V[a] for a in A},y,select_index)
    finally:wf.PRESETS=prev
    return C['blend_0.3'],z['blend_0.3'][key]

def experiment(X,y,g,w,names,mods,prior,seeds,probe,Dmat):
    P={k:[] for k in ['r11','B','R3']+[s+'_'+k for s in ['branch','stack'] for k in METHODS]}
    WD=defaultdict(list);AD=[];meta=[]
    for s in seeds:
        R={k:np.full(len(y),np.nan) for k in P};aD=np.zeros(len(y))
        for j,(t,v) in enumerate(b.split(g,5,s)):
            fo=s+37*(j+1);I={}
            aD[v]=Dmat[np.ix_(v,t)].min(1)
            assert not set(g[t])&set(g[v])
            for a,c in b.split(g[t],3,fo+1009):
                A,_=get_paths(X,y,g,w,names,t[a],t[c],mods,prior,fo)
                for k,Z in A.items():I.setdefault(k,np.zeros((len(Z),len(t))))[:,c]=Z
            V,M=get_paths(X,y,g,w,names,t,v,mods,prior,fo,(probe[0][v],probe[1]))
            meta.append(M)
            R['r11'][v],w0=select(I,V,y[t],'axis_plus_tail',j);WD['r11'].append(w0)
            # Replay the R3 committee using identical I/V and only original paths.
            R['R3'][v]=wf.select({k:I[k] for k in ['ref',*d.OLD]}, {k:V[k] for k in ['ref',*d.OLD]},y[t],j)[0]['blend_0.3']
            m0,x0,z0,h0=mods
            old=h0.build(m0,x0,z0,{'FTIR':X['full'],'Chain':X['chain']},w,t,v)[0]['Model B']
            R['B'][v]=h0.fit(old,y[t],h0.MODELS['Model B'][1])[0]
            for k in METHODS:
                i0=np.argmin(np.square(I[k]-y[t]).mean(1))
                R['branch_'+k][v]=V[k][i0]
                R['stack_'+k][v],w0=select(I,V,y[t],k,j);WD[k].append(w0)
        for k,z in R.items():
            assert np.isfinite(z).all()
            P[k].append(z)
        AD.append(aD)
        print(s,{k:round(b.r2(y,R[k]),4) for k in ('B','R3','r11','branch_joint5','branch_separate5','stack_joint5','stack_separate5')},flush=True)
    return {k:np.stack(v) for k,v in P.items()},meta,WD,np.stack(AD)
def summarize(P,y,G):
    _,ix=np.unique(G,return_inverse=True);ng=len(set(ix))
    W=np.random.default_rng(64923).multinomial(ng,np.ones(ng)/ng,size=2000)
    c=lambda x:np.bincount(ix,weights=x,minlength=ng)
    N=W@c(np.ones(len(y)));V=(W@c(y*y)-(W@c(y))**2/N)
    err={k:(p-y)**2 for k,p in P.items()}
    boot={k:1-W@c(e.mean(0))/np.maximum(V,EPS) for k,e in err.items()}
    scores={k:{'R2':1-e.mean()/y.var(),'MAE':np.abs(P[k]-y).mean(),
               'seed_R2':1-e.mean(1)/y.var(),'CI95':np.quantile(boot[k],[.025,.975])} for k,e in err.items()}
    def cpair(a,b):
        h=boot[a]-boot[b]
        return {'delta':scores[a]['R2']-scores[b]['R2'],'CI95':np.quantile(h,[.025,.975]),
                'seed_delta':(err[b]-err[a]).mean(1)/y.var()}
    contrast={s:{str(k):cpair(f'{s}_joint{k}',f'{s}_separate{k}') for k in BUDGETS} for s in ['branch','stack']}
    for s in ('branch','stack'):
        contrast['ridge_directions_'+s]={str(k):cpair(f'{s}_jointR{k}',f'{s}_separateR{k}') for k in BUDGETS}
        contrast['vs_balanced5_'+s]=cpair(s+'_joint5',s+'_balanced5')
        contrast['vs_lateR5to1_'+s]=cpair(s+'_jointR1',s+'_lateR5to1')
        contrast['ridge_compression_vs_full_'+s]={str(k):cpair(s+'_jointR'+str(k),s+'_five_full') for k in BUDGETS}
        contrast['drop_controls_'+s]={k:cpair(s+'_'+k,s+'_five_full') for k in ('drop_contrast','drop_matched','drop_fine','drop_ftir','drop_both')}
        contrast['drop_controls_'+s]['contrast_vs_matched']=cpair(s+'_drop_contrast',s+'_drop_matched')
        contrast['compression_vs_full_'+s]={str(k):cpair(s+'_joint'+str(k),s+'_five_full') for k in BUDGETS}
    contrast['stack_vs_R11']={k:cpair('stack_'+k,'r11') for k in METHODS}
    return scores,contrast,err
def diag_result(M,WD,probe):
    count=Counter(row['top_separate_allocation'][i] for row in M for i in range(5))
    a={}
    for k in ('axis1_energy','axis2_to5_energy','own_joint_block_vs_own_first_cosine','standalone_component_correlation',
              'ridge_first_axis_energy','ridge_first_heldout_component_correlation','ridge_manual_fine_axis_cosine','ridge_first_vs_own_first_cosine','ridge_probe_rank_correlations',
              'manual_fine_axis_cosine','fine_physical_to_matched_variance_ratio','probe_rank_correlations'):
        A=np.asarray([m[k] for m in M],float)
        v=np.isfinite(A);R=np.divide(np.nansum(A,0),np.maximum(v.sum(0),1));a[k]=np.where(v.sum(0)>0,R,np.nan)
    a['first_five_separate_counts']={FEAT[k]:v for k,v in count.items()}
    a['probe_names']=probe[1]
    a['mean_committee_weights']={k:np.mean(z) for k,z in WD.items()}
    a['fold_fine_manual_loadings']={p:[x['fine_manual_loadings'].get(p,np.nan) for x in M] for p in sorted(set().union(*[x['fine_manual_loadings'] for x in M]))}
    return a
def ad_rows(P,y,G,D,err):
    order=np.argsort(D.mean(0),kind='stable'); ks=['r11','branch_joint5','branch_separate5','stack_joint5','stack_separate5']
    cv=[]
    for r in [.50,.60,.70,.80,.90,1.]:
        j=order[:int(np.ceil(r*len(y)))]
        cv.append({'coverage':len(j)/len(y),'R2':{k:1-err[k][:,j].mean()/y[j].var() for k in ks},
                   'MAE':{k:abs(P[k][:,j]-y[j]).mean() for k in ks}})
    e=err['r11'].mean(0);q=abs(y-np.median(y))>=np.quantile(abs(y-np.median(y)),.9)
    _,ix=np.unique(G,return_inverse=True);g=np.bincount(ix,weights=e);j=ix!=np.argmax(g)
    return {'coverage':cv,'max_group_error_share':g.max()/g.sum(),'extreme_error_share':e[q].sum()/e.sum(),'extreme_fraction':q.mean(),
            'r11_posthoc_without_worst_group_R2':1-e[j].mean()/y[j].var(),
            'r11_AD_quartile_MAE':[abs(P['r11'][:,q]-y[q]).mean() for q in np.array_split(order,4)]}
def plain(x):
    if isinstance(x,np.ndarray):return plain(x.tolist())
    if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','external'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['strict','strict_alt','canonical']);a=p.parse_args()
    X,y,g,ids,w,names,_=d.load(a.source)
    assert d.pe.sha(a.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    assert len(y)==124
    d.RDLogger.DisableLog('rdApp.*')
    cg,_=d.neighborhood(g);assert len(set(cg))==88
    ff=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp=[ff.GetFingerprint(Chem.MolFromSmiles(p)) for p in g]
    D=1-np.array([DataStructs.BulkTanimotoSimilarity(x,fp) for x in fp])
    probe=probe_inputs(X,w,names,g)
    mods=d.old_modules(a.source)
    R=json.loads((ROOT/'round3/weighted_fusion_results.json').read_text())
    F=json.loads((ROOT/'round11_latent_directions/fixed_final.json').read_text())
    Alt=json.loads((ROOT/'round11_latent_directions/alternate.json').read_text())
    info={'source_commit':subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip(),
          'cohort':{'items':124,'canonical':116,'chemical':88},'weights':dict(zip(FEAT,WGT)),'budgets':BUDGETS,'tests':{}}
    with d.threadpool_limits(1):
        prior,_=d.tp.train_prior(d.ct.get_ext(a.external),g)
        for nm,ref,nameset,G in [('strict',F,'chemical',cg),('strict_alt',Alt,'chemical',cg),('canonical',F,'canonical',g)]:
            if a.mode and a.mode!=nm:continue
            p,m,z,A=experiment(X,y,G,w,names,mods,prior,ref['seed_order'],probe,D)
            stored=ref[nameset]['arms']['axis_plus_tail']['by_seed_r2']
            np.testing.assert_allclose([b.r2(y,g0) for g0 in p['r11']],stored,atol=1e-7)
            if nm!='strict_alt':np.testing.assert_allclose(p['R3'],R[nameset]['plot_inputs']['prediction_by_seed']['blend_0.3'],atol=1e-8)
            S,C,E=summarize(p,y,G)
            info['tests'][nm]={'metrics':S,'contrasts':C,'decomposition':diag_result(m,z,probe),'AD':ad_rows(p,y,G,A,E),
                                'seeds':ref['seed_order'],'r11_replay_max_R2_error':max(np.abs(np.array([b.r2(y,g0) for g0 in p['r11']])-stored))}
            a.out.write_text(json.dumps(plain(info),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    assert a.out.stat().st_size<=10_000_000
if __name__=='__main__':main()
