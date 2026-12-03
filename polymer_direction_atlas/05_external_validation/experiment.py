"""Frozen structure-only external check for the Atlas triangle direction."""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from collections import Counter, defaultdict
import argparse, importlib.util, hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
import benchmark as b
import data as bath
POLY_SHA='546c6120713c737a1b0b93a7558ef2e745fb0a44ca5498473532b7077955e7f3'
YANG_SHA='496df857061e09dcaee50c1aaeae931635cc53fe631ae1e040035569df0195b8'
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
ARMS=['morgan','triangle_RBF','triangle_linear','betti_RBF','full_chain_RBF']
SEEDS=[981,2761,6577,12031,84421]
AL=np.array([.012,.04,.12,.4,1.2])
LOCK='atlas05-2026-12-03-v1'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,o):
    Path(path).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def mol(s):
    if not isinstance(s,str):return None
    m=Chem.MolFromSmiles(s)
    if m is None or len(Chem.GetMolFrags(m))!=1:return None
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
        if a.GetAtomicNum()==0:a.SetIsotope(0)
    return m
def cap(m):
    r=Chem.RWMol(m)
    for i in reversed([a.GetIdx() for a in r.GetAtoms() if a.GetAtomicNum()==0]):r.RemoveAtom(i)
    try:
        z=r.GetMol();Chem.SanitizeMol(z)
        return z if z.GetNumAtoms() else None
    except (RuntimeError,ValueError):return None
def key(m,stereo=False):
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=stereo)
def dist(fps,refs):
    return 1-np.array([DataStructs.BulkTanimotoSimilarity(p,refs) for p in fps])
def load_source(source):
    spec=importlib.util.spec_from_file_location("embedded_1a",next(source.glob("5_latent_1a_*.py")))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return tuple(getattr(m,"_chain_"+k+"_helpers")() for k in ['generation','geometry','topology','recovery'])

def groups(M,threshold=.70):
    roots=list(range(len(M)))
    def find(i):
        while i!=roots[i]:
            roots[i]=roots[roots[i]];i=roots[i]
        return i
    for i,j in zip(*np.where(np.tril(M<=1-threshold+1e-12,-1))):
        roots[find(i)]=find(j)
    return np.array([find(i) for i in range(len(M))])

def screen(source,poly,yang,path):
    assert sha(poly)==POLY_SHA and sha(yang)==YANG_SHA
    _,_,bt,_,_,_,_=bath.load(source)
    raw=source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv'
    meta=pd.read_csv(raw,usecols=['SMILES']);allb=list(bt)+meta.SMILES.tolist()
    bm=[m for s in allb if (m:=mol(s)) is not None]
    bc=[m for x in bm if (m:=cap(x)) is not None]
    bf=[FP.GetFingerprint(m) for m in bm];cf=[FP.GetFingerprint(m) for m in bc]
    bk={key(m) for m in bm};bck={key(m) for m in bc}
    ym=[m for z in pd.read_csv(yang,usecols=['Smiles']).Smiles if (m:=mol(z)) is not None]
    yk={key(m) for m in ym};yc={key(m) for z in ym if (m:=cap(z)) is not None}
    stage,*_=load_source(source)
    # Never read external target values during candidate eligibility.
    df=pd.read_csv(poly,usecols=['property','smiles_string','p_csmiles','source'])
    df=df[df.property=='p_exp_CO2'];states=Counter();bycap={}
    for row,r in df.iterrows():
        k,why=stage.audit(r.smiles_string)
        if not k:states['no valid two-ended pSMILES']+=1;continue
        m=mol(k);c=cap(m);p=mol(r.p_csmiles);cp=cap(p) if p is not None else None
        if c is None:states['invalid H-capped graph']+=1;continue
        ks={key(m)}|({key(p)} if p is not None else set())
        cs={key(c)}|({key(cp)} if cp is not None else set())
        if ks&bk or cs&bck:states['exact Bath overlap']+=1;continue
        if ks&yk or cs&yc:states['exact Yang overlap']+=1;continue
        fp,fc=FP.GetFingerprint(m),FP.GetFingerprint(c)
        sim=max(max(DataStructs.BulkTanimotoSimilarity(v,bf)) for v in [fp]+([FP.GetFingerprint(p)] if p is not None else []))
        sim=max(sim,max(max(DataStructs.BulkTanimotoSimilarity(v,cf)) for v in [fc]+([FP.GetFingerprint(cp)] if cp is not None else [])))
        if sim>=.70:states['near Bath overlap']+=1;continue
        try:
            z,_=stage.construct(k,5)
            if z.GetNumAtoms()>600:raise ValueError("atom limit")
        except (ValueError,RuntimeError):
            states['N5 not constructible / atom limit']+=1;continue
        states['eligible raw rows']+=1
        bycap.setdefault(key(c),[]).append(dict(row=int(row),key=k,similarity=sim,source=r.source))
    ordered=[]
    for capkey,l in bycap.items():
        z=min(l,key=lambda v:(v['key'],v['row']))
        ordered.append(dict(smiles=z['key'],capkey=capkey,rows=sorted(v['row'] for v in l),
                           similarity=max(v['similarity'] for v in l),sources=sorted(set(v['source'] for v in l))))
    order=lambda x:hashlib.sha256((LOCK+'|'+x).encode()).hexdigest()
    ordered.sort(key=lambda v:order(v['capkey']))
    P=[FP.GetFingerprint(mol(z['smiles'])) for z in ordered]
    C=[FP.GetFingerprint(mol(z['capkey'])) for z in ordered]
    G=groups(np.minimum(dist(P,P),dist(C,C)))
    buckets=defaultdict(list)
    for group,z in zip(G,ordered):
        z['group']=int(group);buckets[group].append(z)
    selected=[]
    for j in range(max(map(len,buckets.values()))):
        for a in buckets.values():
            if j<len(a):selected.append(a[j])
    selected=selected[:60]
    out=dict(lock=LOCK,polyverse_sha=sha(poly),yang_sha=sha(yang),p_exp_rows=len(df),audit=dict(states),eligible_unique=len(ordered),
             eligible_groups=len(buckets),selected=selected)
    dump(path,out)
    print({k:v for k,v in out.items() if k!='selected'},'selected',len(selected),flush=True)
    return out

STAGE=None
def initialize(source):
    global STAGE
    RDLogger.DisableLog('rdApp.*')
    STAGE=load_source(Path(source))
def make_one(z):
    generation,geom,top,repair=STAGE
    a=SimpleNamespace(n_conformers=10,threads=1,seed=40,max_iters=2000,embed_attempts=100,embed_timeout=20,max_atoms=600,coord_step=.01,retry_rounds=2)
    k=z['smiles'];features={};count=[]
    for n in (3,5):
        r=generation.calculate(k,n,a)
        if r.get('converged',0)<10 and r.get('finite',0)>0:
            r=repair.repair(k,n,r,a,generation)
        elif r.get('converged',0)<10:
            r=repair.repair(k,n,r,a,generation)
        count.append(int(r.get('converged',0)))
        g=geom.one(r,1);t,nt,_=top.one(geom,r,False,1)
        for ns,ff in [(geom.NAMES,g),(top.NAMES,t)]:
            for i,name in enumerate(ns):features[f'N{n}_'+name]=float(ff[i]) if ff is not None and np.isfinite(ff[i]) else None
    return dict(count=count,features=features)

def generate(source,cohort,path,jobs):
    J=json.loads(Path(cohort).read_text());assert J['lock']==LOCK
    rows=J['selected'];Z=[]
    with ProcessPoolExecutor(max_workers=jobs,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(str(source),)) as e:
        for i,rec in enumerate(e.map(make_one,rows),1):
            Z.append(rec)
            if i%5==0: print('conformer progress',i,'of',len(rows),flush=True)
    dump(path,dict(lock=LOCK,cohort_sha=sha(cohort),rdkit=rdBase.rdkitVersion,data=Z))

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['screen','generate','predict','evaluate'])
    p.add_argument('--source',type=Path,required=True);p.add_argument('--polyverse',type=Path)
    p.add_argument('--yang',type=Path);p.add_argument('--cohort',type=Path)
    p.add_argument('--descriptors',type=Path);p.add_argument('--predictions',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--jobs',type=int,default=6)
    a=p.parse_args();RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(1):
        if a.phase=='screen':screen(a.source,a.polyverse,a.yang,a.out)
        elif a.phase=='generate':generate(a.source,a.cohort,a.out,a.jobs)
        elif a.phase=='predict':predict_phase(a.source,a.cohort,a.descriptors,a.out)
        elif a.phase=='evaluate':evaluate_phase(a.polyverse,a.cohort,a.descriptors,a.predictions,a.out)

def center(K,J):
    mu=K.mean(0);bias=mu.mean()
    A=K-K.mean(1)[:,None]-mu+bias;B=J-J.mean(1)[:,None]-mu+bias
    s=max(np.trace(A)/len(A),1e-12)
    return A/s,B/s

def cross_fit_resid(K,y,g):
    z=np.full(len(y),np.nan)
    for t,v in b.split(g,5,918):
        Q=K[np.ix_(t,t)];J=K[np.ix_(v,t)]
        # Recenter the already formed similarity kernel on the auxiliary train fold.
        T,V=center(Q,J);m=y[t].mean()
        z[v]=m+V@solve(T+.4*np.eye(len(t)),y[t]-m,assume_a='pos')
    assert np.isfinite(z).all()
    return y-z

def feature_specs(cols):
    pre=np.array([k.startswith(('N3_','N5_')) for k in cols])
    tri=np.array([(('_triangles_per_atom_' in k) or ('_interrepeat_triangle_fraction_' in k)) for k in cols])&pre
    bet=np.array([('_beta0_per_atom_' in k) or ('_beta1_per_atom_' in k) for k in cols])&pre
    assert [pre.sum(),tri.sum(),bet.sum()]==[194,40,40]
    return {'triangle_RBF':(tri,1),'triangle_linear':(tri,'linear'),'betti_RBF':(bet,1),'full_chain_RBF':(pre,1)}

def setup(M,y,G,chain,t,v,spec):
    T,V=center(M[np.ix_(t,t)],M[np.ix_(v,t)])
    paths={'morgan':(T,V)};score={}
    residual=cross_fit_resid(T,y[t],G[t])
    for name,(k,ker) in spec.items():
        A,C,keep=b.transform(chain[:,k],t,v,mincov=.75)
        K,J=b.kernel(A,C,ker)
        dual=solve(K+.12*np.eye(len(K)),residual-residual.mean(),assume_a='pos')
        x=K@dual;z=J@dual
        phi=(x-x.mean())/max(x.std(),1e-10);zi=(z-x.mean())/max(x.std(),1e-10)
        score[name]=zi
        paths[name]=((T+.15*np.outer(phi,phi))/1.15,(V+.15*np.outer(zi,phi))/1.15)
    return paths,score

def curve(paths,y):
    mean=y.mean()
    return {k:np.stack([mean+J@solve(K+a*np.eye(len(K)),y-mean,assume_a='pos') for a in AL])
            for k,(K,J) in paths.items()}

def periodic(source,rows,canon):
    generation,*_=load_source(source)
    raw=source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv'
    meta=pd.read_csv(raw,usecols=['SMILES'])
    def make(s):
        try:
            z,why=generation.audit(s)
            if not z:return None
            m,_=generation.construct(z,3)
            return Chem.RemoveHs(m)
        except (ValueError,RuntimeError):return None
    ref=[m for s in sorted(set(list(canon)+meta.SMILES.astype(str).tolist())) if (m:=make(s)) is not None]
    RF=[FP.GetFingerprint(m) for m in ref];ks={key(m) for m in ref}
    score=[];exact=[]
    for row in rows:
        m=make(row['smiles']);assert m is not None
        score.append(max(DataStructs.BulkTanimotoSimilarity(FP.GetFingerprint(m),RF)))
        exact.append(key(m) in ks)
    return score,exact

def predict_phase(source,cohort,descriptors,out):
    J=json.loads(Path(cohort).read_text());D=json.loads(Path(descriptors).read_text())
    assert J['lock']==D['lock']==LOCK and sha(cohort)==D['cohort_sha']
    X,Y,g,_,_,names,_=bath.load(source)
    rows=J['selected']; ext=list(z['smiles'] for z in rows)
    ckeys=list(names['chain']);F=np.array([[z['features'].get(k) for k in ckeys] for z in D['data']],dtype=float)
    A=np.vstack([X['chain'],F])
    mols=[mol(s) for s in list(g)+ext];assert all(m is not None for m in mols)
    P=[FP.GetFingerprint(m) for m in mols]
    M=1-dist(P,P)
    G0,_=bath.neighborhood(g);assert len(set(G0))==88
    n=len(Y);t=np.arange(n);v=n+np.arange(len(rows))
    spec=feature_specs(ckeys)
    pos=[];oo=defaultdict(list); gridloss=defaultdict(list)
    for seed in SEEDS:
        accum={k:np.zeros((len(AL),n)) for k in ARMS}
        nested={k:np.zeros(n) for k in ARMS}
        for j,(a,e) in enumerate(b.split(G0,5,seed)):
            d=curve(setup(M,Y,G0,A,a,e,spec)[0],Y[a])
            subs={k:np.zeros((len(AL),len(a))) for k in ARMS}
            for i,q0 in b.split(G0[a],3,seed+1009+37*(j+1)):
                Q=curve(setup(M,Y,G0,A,a[i],a[q0],spec)[0],Y[a[i]])
                for k,z in Q.items():subs[k][:,q0]=z
            for k,z in d.items():
                accum[k][:,e]=z
                nested[k][e]=z[np.argmin(np.square(subs[k]-Y[a]).mean(1))]
        for k in ARMS:
            gridloss[k].append(np.square(accum[k]-Y).mean(1))
            oo[k].append(float(b.r2(Y,nested[k])))
    P,S=setup(M,Y,G0,A,t,v,spec);C=curve(P,Y)
    best={k:int(np.argmin(np.mean(gridloss[k],axis=0))) for k in ARMS}
    N,ex=periodic(source,rows,g)
    pred={k:C[k][i].tolist() for k,i in best.items()}
    dump(out,dict(lock=LOCK,cohort_sha=sha(cohort),descriptor_sha=sha(descriptors),model_code_sha=sha(__file__),
             train_rows=n,bath_nested_seed_R2=dict(oo),alpha={k:float(AL[i]) for k,i in best.items()},
             values=pred,scores={k:s.tolist() for k,s in S.items()},periodic_similarity=N,periodic_exact=ex,
             train_only_mean=float(Y.mean())))
    print("Predictions locked",sha(out),"Bath CV",{k:round(np.mean(z),4) for k,z in oo.items()},
          "periodic overlaps",int(np.sum(np.array(N)>=.70)),flush=True)

def evaluate_phase(poly,cohort,descriptors,predictions,out):
    J=json.loads(Path(cohort).read_text());D=json.loads(Path(descriptors).read_text());P=json.loads(Path(predictions).read_text())
    assert J['lock']==D['lock']==P['lock']==LOCK and sha(poly)==POLY_SHA and P['cohort_sha']==sha(cohort) and P['descriptor_sha']==sha(descriptors)
    assert P['model_code_sha']==sha(__file__)
    rows=J['selected'];n=len(rows);converged=np.array([r['count'] for r in D['data']])
    novel=(np.array(P['periodic_similarity'])<.70)&(~np.array(P['periodic_exact']))
    masks=dict(primary=novel&(converged.min(1)>=3),one_conformer=novel&(converged.min(1)>=1),
               original_screen=(converged.min(1)>=3))
    # Read target fields only after external predictions and the code hash are frozen.
    df=pd.read_csv(poly,usecols=['property','value','unscaled_value'])
    targets=np.full(n,np.nan);ties=0
    for i,row in enumerate(rows):
        m=df.loc[row['rows']]; assert (m.property=='p_exp_CO2').all()
        a=pd.to_numeric(m.value,errors='coerce');raw=pd.to_numeric(m.unscaled_value,errors='coerce')
        ok=np.isfinite(a)&np.isfinite(raw)&(raw>0)
        if ok.any():
            np.testing.assert_allclose(a[ok],np.log10(raw[ok]),atol=2e-5,rtol=0)
            targets[i]=float(np.median(a[ok]))+10.
            ties+=len(a[ok])-1
    allpred={k:np.array(z) for k,z in P['values'].items()}
    agg={}
    grp=np.array([z['group'] for z in rows]);similarity=np.array([r['similarity'] for r in rows])
    for name,q0 in masks.items():
        keep=q0&np.isfinite(targets);y=targets[keep];g=grp[keep]
        if len(y)<10 or len(set(g))<10:agg[name]={'n':len(y),'groups':len(set(g)),'decision':'insufficient external sample'};continue
        _,gi=np.unique(g,return_inverse=True);ng=len(set(g))
        W=np.random.default_rng(50504).multinomial(ng,np.ones(ng)/ng,2500)
        c=lambda e:np.bincount(gi,weights=e,minlength=ng)
        N=W@c(np.ones(len(y)));den=np.maximum(W@c(y*y)-(W@c(y))**2/N,1e-12)
        err={k:pp[keep]-y for k,pp in allpred.items()};base=err['morgan']
        def stat(k,e):
            r=float(1-np.mean(e**2)/y.var());b0=1-(W@c(e**2))/den
            gain=base**2-e**2;cil=(W@c(gain))/den
            return dict(R2=r,R2_CI95=np.quantile(b0,[.025,.975]).tolist(),MAE=float(np.mean(abs(e))),
                    mean_bias=float(np.mean(e)),spearman=float(spearmanr(allpred[k][keep],y).statistic),
                    delta_R2=float(gain.mean()/y.var()),delta_R2_CI95=np.quantile(cil,[.025,.975]).tolist(),
                    delta_MAE=float((abs(e)-abs(base)).mean()),
                    delta_MAE_CI95=np.quantile((W@c(abs(e)-abs(base)))/N,[.025,.975]).tolist())
        metrics={k:stat(k,e) for k,e in err.items()}
        ss={k:float(spearmanr(np.array(z)[keep],(y-allpred['morgan'][keep])).statistic) for k,z in P['scores'].items()}
        C={}
        for kk in ('triangle_linear','betti_RBF','full_chain_RBF'):
            z=err[kk]**2-err['triangle_RBF']**2
            C[kk]=dict(delta_R2=float(z.mean()/y.var()),CI95=np.quantile((W@c(z))/den,[.025,.975]).tolist())
        p=metrics['triangle_RBF'];lo,hi=p['delta_R2_CI95']
        decision='positive' if lo>0 else ('negative' if hi<0 else 'not resolved')
        # Bin by frozen Bath chemistry proximity; not a label-based filter.
        qs=np.array_split(np.argsort(-similarity[keep],kind='stable'),3)
        bins=[dict(n=len(i),mean_similarity=float(similarity[keep][i].mean()),MAE={k:float(abs(e[i]).mean()) for k,e in err.items()}) for i in qs]
        agg[name]=dict(n=len(y),groups=ng,decision=decision,metrics=metrics,residual_spearman=ss,triangle_pairwise=C,
                       y_range=[float(y.min()),float(y.max())],AD=bins)
    counts=dict(J['audit']);counts.update(selected=n,periodic_exclusions=int(np.sum(~novel)),
           periodic_exacts=int(np.sum(P['periodic_exact'])),selected_groups=len(set(grp)),
           less_than_three_either_length=int(np.sum(converged.min(1)<3)),
           no_valid_either_length=int(np.sum(converged.min(1)<1)),available_measured_labels=int(np.sum(np.isfinite(targets))),
           duplicate_label_rows_collapsed=ties)
    result=dict(lock=LOCK,polyverse_sha=POLY_SHA,cohort_sha=sha(cohort),prediction_sha=sha(predictions),external_input_audit=counts,
           eligible_unique=J['eligible_unique'],eligible_groups=J['eligible_groups'],conformer_RDKit=D['rdkit'],
           bath_fit=dict(train_rows=P['train_rows'],alpha=P['alpha'],nested_seed_R2=P['bath_nested_seed_R2']),tests=agg)
    dump(out,result)
    print(json.dumps({k:v.get('metrics',{}) for k,v in agg.items()}),flush=True)

if __name__=="__main__":parser()
