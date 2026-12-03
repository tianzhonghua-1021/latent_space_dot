from pathlib import Path
from types import SimpleNamespace
import hashlib, importlib.util, sys, json
import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.linalg import eigh
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data import neighborhood
import benchmark as b
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
e=None
SP=['FTIR full','FTIR fine_core','FTIR fine_full','RDKit','Polymer','Chain']
AL=np.array([.001,.01,.1,1.,10.,100.])
GA=[.125,.5,1.,2.,8.]
OPT=SimpleNamespace(scaling_mode='stable',scale_floor_relative=.001,z_limit=5.,alphas=AL,gamma_factors=GA)
PRI=[981,2761,6577,12031,84421]
ALT=[int.from_bytes(hashlib.sha256(f'r11-fixed-fold-sensitivity-{i}'.encode()).digest()[:4],'big') for i in range(5)]
CAN=[40,42,123,2025,2026]
KSET=[1,3,5,10,20]
MODELS=['Ridge1','HD Ridge','HD RBF','Orthogonal']+[f'{tag}{k}' for tag in ('Active','PCA') for k in KSET]
ROUTES=['Ridge1','HD Ridge','HD RBF','Active3']
EPS=1e-12
def paths(source):
    global e
    p=next(source.glob('5_latent_3e_*.py'));s=importlib.util.spec_from_file_location('source3e',p);e=importlib.util.module_from_spec(s);s.loader.exec_module(e)
    d=e.load(SimpleNamespace(input_1a=next((source/'5_latent_1a_outputs').glob('*.json')),
                             input_3a=next((source/'5_latent_3a_outputs').glob('*.json')),target='CO2'))
    return d
def opt_seed(sc,fi):return int(sc)*1009+fi*37+17
def center(K,J):
    mu=K.mean(0);return K-K.mean(1)[:,None]-mu[None,:]+mu.mean(),J-J.mean(1)[:,None]-mu[None,:]+mu.mean()
def krr(K,J,y):
    vals,V=eigh(K,check_finite=False);beta=(V.T@(y-y.mean()))[:,None]/(np.maximum(vals,0)[:,None]+AL)
    return y.mean()+J@V@beta
def path_by_space(T,V,y,kind):
    if kind=='linear':return krr(T@T.T,V@T.T,y)
    k,j,_=e.rbf_matrices(T,V,kind);return krr(k,j,y)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),EPS)
def teacher(X,y,G,t,v,cv,seed):
    Z,T=e.prepare(X,t,v,cv,OPT)['hd']
    gi,aa,ar,*_=e.tune_teacher(X,y,G,t,cv,OPT,seed,3)
    q=e.coordinates(Z,T,y[t],GA[gi],AL[aa],AL[ar])
    basis,energy=e.basis(q['G'])
    pc=e.basis(Z)[0]
    Q=dict(q,Z=Z,T=T,pca=pc,active=basis,ageom=energy/energy.sum(),best_rbf=GA[gi],rbf_alpha=AL[aa],ridge_alpha=AL[ar])
    _,unit_eng=e.basis(unit(q['G']));Q['unit_energy']=unit_eng/unit_eng.sum()
    return Q
def augment(Q,y):
    Z,T,w=Q['Z'],Q['T'],Q['w']
    A={'Ridge1':(Z@w[:,None],T@w[:,None]),'HD Ridge':(Z,T),'Orthogonal':(Z-np.outer(Z@w,w),T-np.outer(T@w,w))}
    for tag,nm in [('Active','active'),('PCA','pca')]:
        for k in KSET:
            W=Q[nm][:k];A[f'{tag}{k}']=(Z@W.T,T@W.T)
    return {k:path_by_space(*v,y,'linear')[None,:,:] for k,v in A.items()} | {
        'HD RBF':np.stack([path_by_space(Z,T,y,g) for g in GA])}

def optional_masks(names,key):
    if key=='FTIR fine_full':
        S=np.array(names,str);n=np.char.lower(S)
        a=np.array([s.endswith((' area',' height')) and 'left area fraction' not in s for s in n])
        c=np.array([('width' in s or 'centroid' in s or 'position' in s or 'asymmetry' in s or 'ratio' in s or 'left area fraction' in s) for s in n])&~a
        masks={'intensity':a,'shape':c,'other':~(a|c)}
        masks.update({z:np.char.startswith(S,z+' |') for z in sorted({k.split(' |')[0] for k in names})})
        return {s:v for s,v in masks.items() if v.any() and not v.all()}
    if key=='Chain':
        return {k:np.char.startswith(np.array(names,str),k+'_') for k in ('N1','N3','N5')}
    return {}
def ablation(X,y,t,v,cv,masks):
    return {k:path_by_space(*e.prepare(X[:,~m],t,v,cv,OPT)['hd'],y[t],'linear')[None,:,:] for k,m in masks.items()}
def nested_outputs(X,y,G,t,v,cv,seed,Q,masks):
    s={}
    for k,(T,V) in enumerate(b.split(G[t],3,seed+1009)):
        a,c=t[T],t[V]
        Q2=teacher(X,y,G,a,c,cv,seed+991*(k+1))
        R=augment(Q2,y[a])|{'drop:'+j:p for j,p in ablation(X,y,a,c,cv,masks).items()}
        for j,p in R.items():s[j]=s.get(j,0)+np.sum((p-y[c][None,:,None])**2,axis=1)
    out=augment(Q,y[t])|{'drop:'+j:p for j,p in ablation(X,y,t,v,cv,masks).items()}
    select={k:np.unravel_index(np.argmin(s[k]),s[k].shape) for k in out}
    P={k:v0[g,:,a] for k,v0 in out.items() for g,a in [select[k]]}
    win=min(MODELS,key=lambda k:s[k][select[k]])
    return P,win
def geometry(Q,G):
    Z,U=Q['Z'],unit(Q['G']); ii,jj=np.triu_indices(len(Z),1); ok=G[ii]!=G[jj]
    i,j=ii[ok],jj[ok];dd=np.linalg.norm(Z[j]-Z[i],axis=1);lo,hi=np.quantile(dd,[.25,.75]); c=np.sum(U[i]*U[j],axis=1)
    ang=U@Q['w']; a=float(np.mean(abs(ang))); frac=float(np.mean(ang>0))
    near=c[dd<=lo].mean();far=c[dd>=hi].mean()
    return a,frac,near,far,float(Q['unit_energy'][:3].sum())
def route(f):
    a,p,near,far,k=f
    if a>=.65 and p>=.80:return 'Ridge1'
    if near>=.35 and near-far>=.15:return 'HD RBF'
    if k>=.70:return 'Active3'
    return 'HD Ridge'
def gradient_refits(Q,y,G,rng):
    Z,T=Q['Z'],Q['T'];gg=np.unique(G)
    ref=unit(Q['H']);ans=[]
    for k in range(12):
        m=np.isin(G,rng.choice(gg,size=int(np.ceil(.8*len(gg))),replace=False))
        # Keep original preprocessed coordinates and RBF gamma; only refit dual and offset.
        A=Z[m];D=cdist(A,A,'sqeuclidean');V=cdist(T,A,'sqeuclidean');K,J=np.exp(-Q['gamma']*D),np.exp(-Q['gamma']*V)
        _,dual=e.ridge_path(K,J,y[m],[Q['rbf_alpha']])
        H=e.grad(A,T,dual[:,0],Q['gamma'])
        ans.append(np.sum(ref*unit(H),axis=1))
    return np.mean(ans,axis=0)
def ent_rank(p):return float(np.exp(-np.sum(p*np.log(np.maximum(p,EPS)))))
def ad_morgan(g):
    f=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp=[f.GetFingerprint(Chem.MolFromSmiles(p)) for p in g]
    return 1-np.array([DataStructs.BulkTanimotoSimilarity(p,fp) for p in fp])
def bootstrap(G,n=2000):
    _,x=np.unique(G,return_inverse=True);k=len(set(x))
    return x,np.random.default_rng(19421).multinomial(k,np.ones(k)/k,size=n)
def sse_summary(P,y,G):
    x,W=bootstrap(G)
    gn=lambda z:np.bincount(x,weights=z,minlength=W.shape[1])
    count=W@gn(np.ones(len(y)));var=W@gn(y*y)-(W@gn(y))**2/count
    var=np.maximum(var,EPS)
    er={k:(v-y)**2 for k,v in P.items()}
    s={k:1-(W@gn(v.mean(0)))/var for k,v in er.items()}
    ci=lambda v:np.quantile(v,[.025,.975])
    out={k:{'R2':1-v.mean()/y.var(),'seed_R2':1-v.mean(1)/y.var(),'MAE':np.abs(P[k]-y).mean(),'CI95':ci(s[k]),
            'delta_HDRidge_CI95':ci(s[k]-s['HD Ridge']),'delta_HDRBF_CI95':ci(s[k]-s['HD RBF']),
            'delta_inner_select_CI95':ci(s[k]-s['CV selector'])} for k,v in er.items()}
    return out,er
