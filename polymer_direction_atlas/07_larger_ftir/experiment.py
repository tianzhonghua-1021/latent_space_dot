"""Atlas 01–04 analogue for measured FTIR/Tg and computed IR proxy/experimental Tg."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.signal import find_peaks, peak_widths
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parents[1]))
import benchmark as b
import data as bath
from generate import GRID,RD2
P=HERE.parent/'01_joint_vs_separate'/'experiment.py'
spec=importlib.util.spec_from_file_location('atlas01',P);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
SEEDS={'A':(40,42,123,2025,2026),'B':(31,102,277,401,2908)}
AL=(.004,.02,.1,.5,2.5)
BANDS=((600,900),(900,1120),(1120,1200),(1200,1500),(1500,1800),(1800,2200),(2200,2800),(2800,3100),(3100,3600))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def distances(P):
    fps=[FP.GetFingerprint(Chem.MolFromSmiles(z)) for z in P]
    return 1-np.array([DataStructs.BulkTanimotoSimilarity(v,fps) for v in fps])
def groups(D,P):
    A=list(range(len(P)))
    def find(i):
        while A[i]!=i:A[i]=A[A[i]];i=A[i]
        return i
    for i,j in zip(*np.where(np.tril(D<=.3000000000001,-1))):A[find(i)]=find(j)
    return np.array([find(i) for i in range(len(P))])
def paired(source,thermal):
    X,_,g,i,w,nam,base=bath.load(source)
    g0=pd.read_csv(thermal/'graphs.csv',header=None);m=pd.read_csv(thermal/'meta.csv',header=None)
    b0=source/'2_spec_stage1_reproduction'/'sources'/'ftir_prior'
    hat=lambda root:{sha(f) for f in (root/'data').glob('*.csv')}
    x,y=hat(thermal),hat(b0)
    T=m.set_index(0)[1];T.index=T.index.astype(str)
    target=T.reindex(i).to_numpy(float)
    j=(target>0)&(target<1000)&np.array([not s.startswith('Item:') for s in g])
    audit={'atlas_Bath_n':int(len(i)),'n_real_Tg':int(j.sum()),'archived_spectra':int(len(g0)),'unique_item_labels':int(g0[1].nunique()),
           'thermal_distinct_spectrum_hashes':len(x),'shared_distinct_spectrum_hashes':len(x&y),'thermal_only_spectrum_hashes':len(x-y),
           'atlas_prior_only_spectrum_hashes':len(y-x),'identical_graph_mapping_bytes':sha(thermal/'graphs.csv')==sha(b0/'graphs.csv'),
           'identical_thermal_metadata_bytes':sha(thermal/'meta.csv')==sha(b0/'meta.csv'),'archive_meta_sha':sha(thermal/'meta.csv'),
           'archive_graphs_sha':sha(thermal/'graphs.csv'),'feature_source':base['commit']}
    return {k:v[j] for k,v in X.items()},target[j],g[j],w,nam,audit
def proxy_fine(x):
    out=[]
    for lo,hi in BANDS:
        z=x[(GRID>=lo)&(GRID<=hi)].copy();w=GRID[(GRID>=lo)&(GRID<=hi)]
        z-=np.linspace(z[0],z[-1],len(z));z=np.maximum(z,0.)
        p,_=find_peaks(z,prominence=.02)
        if len(p):j=p[np.argmax(z[p])];width=float(peak_widths(z,[int(j)],rel_height=.5)[0][0]*5)
        else:j=np.argmax(z);width=0.
        out.extend([float(np.trapezoid(z,x=w)),z[j],float(w[j]) if len(p) else np.nan,width,len(p)])
    return out
def proxy(inpath, generated, source):
    df=pd.read_csv(inpath,usecols=['labels.Exp_Tg(K)']);all_x=sorted((json.loads(l) for l in generated.read_text().splitlines()),key=lambda x:x[0])
    assert len({i for i,_ in all_x})==len(all_x)
    good=[(i,r) for i,r in all_x if r and r['spec'] is not None]
    ids,R=zip(*good);q=[v for _,v in all_x if v is not None]
    keys=sorted(set(k for r in R for k in r['chain']))
    s=np.asarray([r['spec'] for r in R],float);chain=np.asarray([[r['chain'].get(k) for k in keys] for r in R],float)
    y=df.iloc[list(ids),0].to_numpy(float);assert np.isfinite(y).all()
    X={'full':s,'fine':np.array([proxy_fine(x) for x in s]),'rdkit':np.array([r['rdkit'] for r in R]),'chain':chain}
    nam={'chain':keys,'rdkit':RD2,'fine':[f'{l}-{h} {n}' for l,h in BANDS for n in ['Area','Height','Position','FWHM','Peak count']]}
    assert all(len(v['counts'])==3 for v in q),'Expected one conformer count for each of N1, N3, N5'
    cov=np.asarray([v['counts'] for v in R])
    bath_x=pd.read_csv(source/'2_spec_stage1_reproduction'/'data'/'bath1709'/'Dataset.csv',usecols=['SMILES'])
    can=[]
    for val in bath_x.SMILES.dropna():
        z=Chem.MolFromSmiles(val)
        if z is None or len(Chem.GetMolFrags(z))!=1 or sum(at.GetAtomicNum()==0 for at in z.GetAtoms())!=2:continue
        for at in z.GetAtoms():
            at.SetAtomMapNum(0)
            if at.GetAtomicNum()==0:at.SetIsotope(0)
        can.append(Chem.MolToSmiles(z,isomericSmiles=False))
    bs=set(can);bp=[FP.GetFingerprint(Chem.MolFromSmiles(k)) for k in sorted(bs)]
    pp=[Chem.MolFromSmiles(z['psmiles']) for z in R]
    match=[max(DataStructs.BulkTanimotoSimilarity(FP.GetFingerprint(p),bp)) for p in pp]
    audit=dict(bath_exact_canonical_nonstereo_overlap=sum(Chem.MolToSmiles(k,isomericSmiles=False) in bs for k in pp),
               bath_morgan_ge_070=sum(sim>=.70 for sim in match),input_sha=sha(inpath),generation_sha=sha(generated),source_n=len(df),selected_n=len(all_x),spectra_available=len(R),
               chain_three_conformers_at_least=dict(zip(['N1','N3','N5'],(cov>=3).sum(0).tolist())),chain_all_lengths_complete=int((cov>=3).all(1).sum()))
    return X,y,np.array([r['psmiles'] for r in R]),GRID,nam,audit
def spectral_calibration(X, P, source):
    # Structure-matched, descriptive calibration only. No target values used.
    sx,_,B,_,w,_,_=bath.load(source)
    def key(x):
        z=Chem.MolFromSmiles(x)
        if z is None:return None
        for at in z.GetAtoms():
            at.SetAtomMapNum(0)
            if at.GetAtomicNum()==0:at.SetIsotope(0)
        return Chem.MolToSmiles(z,isomericSmiles=False)
    B=np.array([key(x) for x in B],dtype=object);P=np.array([key(x) for x in P],dtype=object)
    A=sorted(set(B)-{None});I=sorted(set(P)&set(A));order=np.argsort(w)
    if not I:return dict(n_same_nonstereo_repeat=0,n_reference_chemistries=len(A),metrics={})
    proxy=np.stack([X['full'][P==k].mean(0) for k in I]);real=np.stack([np.interp(GRID,w[order],sx['full'][B==k].mean(0)[order]) for k in A])
    compare=np.array([A.index(k) for k in I]);d={}
    for k,a0,b0 in [('intensity_shape',proxy,real),('first_derivative',np.diff(proxy,axis=1),np.diff(real,axis=1))]:
        a0=a0-a0.mean(1,keepdims=True);b0=b0-b0.mean(1,keepdims=True)
        nd=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True)
        cos=nd(a0)@nd(b0).T;good=cos[np.arange(len(I)),compare]
        rank=(cos>good[:,None]).sum(1)+1
        d[k]={'matched_median_cosine':float(np.median(good)),'matched_IQR':np.quantile(good,[.25,.75]).tolist(),
              'median_rank_among_Bath':float(np.median(rank)),'top_1_fraction':float(np.mean(rank==1)),
              'top_5_fraction':float(np.mean(rank<=5))}
    return dict(n_same_nonstereo_repeat=len(I),n_reference_chemistries=len(A),metrics=d)
def safe_norm(T,V,w=1.):
    s=np.mean(np.sum((T-T.mean(0))**2,axis=1))
    return a.scale(*a.normalize(T,V),w) if s>1e-12 else (np.zeros_like(T),np.zeros_like(V))
def trim(T,V,k,tail=False):
    if T.shape[1]<k and tail:return T,V
    u,s,v=np.linalg.svd(T,full_matrices=False);E=v[:k].T
    return (T-T@E@E.T,V-V@E@E.T) if tail else (T@E,V@E)
def kr(T,V,kind='linear'):
    if not T.shape[1]:return (np.zeros((len(T),len(T))),np.zeros((len(V),len(T))))
    wt=np.square(T).sum()/len(T)
    Q,J=b.kernel(T,V,kind)
    return Q*wt,J*wt
def designs(X,y,t,v,w,nam,learning_only=False):
    ks=list(X);W={'full':1.,'fine':.14,'rdkit':.10,'polymer':.10,'chain':.15}
    wp=sum(W[k] for k in ks)
    L={};F={};sub={}
    for k in ks:
        T,V,ok=b.transform(X[k],t,v,mincov=.55 if k=='fine' else .75)
        if k=='full':
            out=np.sqrt(np.where((w[ok]>=1120)&(w[ok]<=1200),8.,np.where((w[ok]>=3200)&(w[ok]<=3400),4.,1.)))
            T,V=T*out,V*out
        if k=='fine':
            L['not_band']=np.array([not z.startswith('1500-1800 ') for z in np.array(nam[k])[ok]])
            L['no_FWHM']=np.array(['FWHM' not in z for z in np.array(nam[k])[ok]])
            if not learning_only:
                for key,mask in L.items():sub[key]=safe_norm(*trim(T[:,mask],V[:,mask],8,tail=True),W[k])
            T,V=trim(T,V,8,tail=True)
        if k=='chain':
            N=np.array(nam[k])[ok];sel=np.array([n.startswith(('N3_','N5_')) for n in N]);T,V,N=T[:,sel],V[:,sel],N[sel]
            masks={'triangle':np.array([('triangles_per_atom_' in n or 'interrepeat_triangle_fraction_' in n) for n in N]),
                   'betti':np.array([('beta0_per_atom_' in n or 'beta1_per_atom_' in n) for n in N])}
            for key,mask in (masks.items() if not learning_only else []):
                for mode in ([1,'linear'] if key=='triangle' else [1]):
                    K,J=b.kernel(T[:,mask],V[:,mask],mode)
                    if np.trace(K)>1e-12: sub[key+('_linear' if mode=='linear' else '')]=safe_norm(*a.coordinates(K,J),W[k])
            K,J=b.kernel(T,V,1)
            T,V=a.coordinates(K,J)
        F[k]=safe_norm(T,V,W[k])
    r=y[t];m=len(ks)
    def jn(bs):return tuple(np.column_stack(z) for z in zip(*bs))
    def axis(T,V,n=1):
        E=a.pls_axes(T,r,n,shrink=.12)
        return T@E,V@E
    def late(F0):
        s=jn([axis(*z) for z in F0]); return axis(*s)
    def mt(T,V):return T@T.T/wp,V@T.T/wp
    Z,J=jn(F.values())
    arms={'full_linear':mt(Z,J),'joint_rbf':tuple(z/wp for z in kr(Z,J,1))}
    if learning_only:return arms,None
    S,U=axis(Z,J,40);PS,PU=trim(Z,J,40)
    for n in (5,15,40):arms[f'joint{n}']=mt(S[:,:n],U[:,:n])
    for n in (5,40):arms[f'pca{n}']=mt(PS[:,:n],PU[:,:n])
    arms.update(late1=mt(*late(F.values())),additive_rbf=tuple(sum(l) / wp for l in zip(*(kr(*z,1) for z in F.values()))))
    parts=[a.pls_axes(T,r,5,shrink=.12) for T,V in F.values()]
    _,choices=a.greedy([T for T,V in F.values()],parts,r,5); B=list(F.values())
    arms['separate5']=mt(*jn([(B[k][0]@parts[k][:,[j]],B[k][1]@parts[k][:,[j]]) for k,j in choices]))
    for k in ks:
        arms['without_'+k]=mt(*late([z for l,z in F.items() if l!=k]))
    for nm,z in sub.items():
        k='fine' if nm.startswith('no') else 'chain'
        arms[nm]=mt(*late([z if l==k else v for l,v in F.items()]))
    # Quantify recoverability of each modality's actual late score from other modality scores.
    Q,M=jn([axis(*z) for z in F.values()]);L={}
    E=a.pls_axes(Q,r,1,shrink=.12)
    for j,k in enumerate(ks):
        v_alt=M@E-M[:,[j]]*E[j,0]
        arms['frozen_drop_'+k]=mt(Q@E,v_alt)
        cc=np.arange(m)!=j;z=Q[:,cc];w0=Q[:,j]
        coef=np.linalg.solve(z.T@z+.12*np.eye(m-1),z.T@w0)
        L[k]=(M[:,j],M[:,cc]@coef,float(np.mean(np.square(w0))))
    return arms,L
def predict(K,J,y):
    z,V=eigh((K+K.T)/2,check_finite=False);R=V.T@(y-y.mean())
    return ((J@V)@(R[:,None]/(np.maximum(z[:,None],0.)+AL))).T+y.mean()
def eval_group(X,y,g,w,names,D,seeds):
    P=defaultdict(list); distance=[]; R=defaultdict(list);errors=defaultdict(list);cur=defaultdict(list)
    for seed in seeds:
        pred={};ds=np.zeros(len(y));r2probe={};fit={}
        for k,(t,v) in enumerate(b.split(g,5,seed)):
            from scipy.linalg import solve
            ds[v]=D[np.ix_(v,t)].min(1)
            inner={}
            for i,j in b.split(g[t],3,seed+100*k+1009):
                A,_=designs(X,y,t[i],t[j],w,names)
                for arm,(K,J) in A.items():inner.setdefault(arm,np.zeros((len(AL),len(t))))[:,j]=predict(K,J,y[t[i]])
            A,M=designs(X,y,t,v,w,names)
            for arm,(K,J) in A.items():
                arm_select='late1' if arm.startswith('frozen_drop') else arm
                l=int(np.argmin(np.square(inner[arm_select]-y[t]).mean(1)))
                pred.setdefault(arm,np.zeros(len(y)))[v]=predict(K,J,y[t])[l]
                H=K.copy();H.flat[::len(H)+1]+=AL[l]
                Z=K@solve(H,y[t]-y[t].mean(),assume_a='pos')+y[t].mean()
                fit.setdefault(arm,[]).append(np.sqrt(np.square(Z-y[t]).mean()))
            order=np.random.default_rng(seed+100*k+101).permutation(np.unique(g[t]))
            for f in (.4,.7,1.):
                sub=t[np.isin(g[t],order[:max(6,int(np.ceil(f*len(order))))])]
                A1,_=designs(X,y,sub,v,w,names,learning_only=True)
                for arm in ('full_linear','joint_rbf'):
                    key=f'learning_{arm}_{f}'
                    # Fixed regularization for this diagnostic, not a separately tuned learning curve.
                    pred.setdefault(key,np.zeros(len(y)))[v]=predict(*A1[arm],y[sub])[2]
            for j,(o,p,u) in M.items():
                z=r2probe.setdefault(j,np.zeros((2,len(y))))
                z[0,v]=np.square(p-o);z[1,v]=np.square(o)
        for arm,p in pred.items():P[arm].append(p)
        for j,r in r2probe.items():R[j].append(r)
        for arm,z in fit.items():errors[arm].extend(z)
        distance.append(ds)
        print(seed,{k:round(float(1-np.mean(np.square(y-P[k][-1]))/y.var()),3) for k in ('late1','joint5','separate5','full_linear','joint_rbf')},flush=True)
    return {k:np.array(z) for k,z in P.items()},np.stack(distance),R,errors
def summarize(P,y,g,dist,probes,fit):
    labels,ix=np.unique(g,return_inverse=True);ng=len(labels)
    W=np.random.default_rng(89751).multinomial(ng,np.ones(ng)/ng,size=2500)
    c=lambda x:np.bincount(ix,weights=x,minlength=ng)
    n=W@c(np.ones(len(y)));v=W@c(y*y)-(W@c(y))**2/n
    err={k:np.square(p-y) for k,p in P.items()}
    bb={k:1-W@c(e.mean(0))/np.maximum(v,1e-12) for k,e in err.items()}
    S={k:dict(R2=float(1-e.mean()/y.var()),CI95=np.quantile(bb[k],[.025,.975]).tolist(),
          MAE=float(np.abs(P[k]-y).mean()),seed_R2=(1-e.mean(1)/y.var()).tolist()) for k,e in err.items()}
    checks=[('joint5','separate5'),('joint5','pca5'),('joint15','joint5'),('joint40','joint5'),('full_linear','joint5'),
            ('joint_rbf','full_linear'),('joint_rbf','additive_rbf'),('joint40','pca40'),
            *[(k,'late1') for k in S if k.startswith(('without_','not_band','no_FWHM','frozen_drop_'))],
            *[(k,'without_chain') for k in ('triangle','triangle_linear','betti') if k in S]]
    dlt=np.stack([bb[l]-bb[r] for l,r in checks]);mu=np.array([S[l]['R2']-S[r]['R2'] for l,r in checks]);sd=np.maximum(dlt.std(1),1e-9)
    width=np.quantile(np.max(np.abs(dlt-mu[:,None])/sd[:,None],0),.95)
    C={f'{l} minus {r}':dict(delta=float(x),CI95=np.quantile(d,[.025,.975]).tolist(),simul_CI95=[float(x-width*s),float(x+width*s)])
       for (l,r),d,x,s in zip(checks,dlt,mu,sd)}
    D={};inds=np.argsort(dist.ravel(),kind='stable')
    for q,h in enumerate(np.array_split(inds,4)):
        D[str(q)]=dict(n=len(h),distance_mean=float(dist.ravel()[h].mean()),MAE=float(np.abs(P['late1']-y).ravel()[h].mean()))
    return dict(scores=S,contrasts=C,applicability_distance_quartiles=D,
                score_recovery_Q2={j:float(1-np.asarray(z)[:,0].sum()/np.asarray(z)[:,1].sum()) for j,z in probes.items()},
                in_sample_RMSE={k:float(np.mean(z)) for k,z in fit.items()})
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['measured','proxy'])
    for n in ('source','thermal','input','generated','out'):p.add_argument('--'+n,type=Path)
    u=p.parse_args();RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(1):
        X,y,P,w,n,audit=paired(u.source,u.thermal) if u.mode=='measured' else proxy(u.input,u.generated,u.source)
        D=distances(P);g=groups(D,P)
        assert len(set(g))>5
        audit.update(n=int(len(y)),unique_psmiles=len(set(P)),morgan70_groups=len(set(g)),max_group=int(np.unique(g,return_counts=True)[1].max()),target_range=[float(y.min()),float(y.max())],
              target_std=float(y.std()),mode=u.mode,feature_missing={k:float(np.isnan(z).mean()) for k,z in X.items()})
        if u.mode=='proxy':audit['measured_spectrum_calibration']=spectral_calibration(X,P,u.source)
        print('audit',audit,flush=True)
        out={'audit':audit,'schedules':{}}
        for k,seeds in SEEDS.items():
            pp,ds,r,fit=eval_group(X,y,g,w,n,D,seeds)
            out['schedules'][k]=summarize(pp,y,g,ds,r,fit)
        u.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
if __name__=='__main__':main()
