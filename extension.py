"""Exploratory chemistry-enriched and auxiliary-gas supervised kernels.
Feature assembly uses no permeability or outcome at inference. Gas labels
other than CO2 are available only for the training rows of each fold.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
import benchmark as b
from data import load,neighborhood
from audits import dump
def extras(g,ids,source):
    from rdkit import Chem,DataStructs
    from rdkit.Chem import rdFingerprintGenerator,Descriptors
    fn=('oxygen','nitrogen','halogen','aromatic','carbonyl','hydroxyl','ether','amide','ester','shared ring','Hbond donor','Hbond acceptor','TPSA','fraction sp3','rings','rotatable','sulfone')
    sma=['[OX2H]','[OD2]([#6])[#6]','[NX3][CX3](=[OX1])','[CX3](=[OX1])[OX2][#6]','[OX1]=[CX3]','[SX4](=O)(=O)']
    pat=[Chem.MolFromSmarts(s) for s in sma]; gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    C=np.full((len(g),len(fn)),np.nan); F=np.zeros((len(g),2048));mask=np.zeros(len(g),bool)
    for i,s in enumerate(g):
        m=Chem.MolFromSmiles(s) if not s.startswith('Item:') else None
        if m is None:continue
        Chem.SanitizeMol(m)
        a=[x for x in m.GetAtoms() if x.GetAtomicNum()>1]; n=max(len(a),1)
        cnt=lambda p:len(m.GetSubstructMatches(p))
        C[i]=np.array([sum(z.GetAtomicNum()==8 for z in a),sum(z.GetAtomicNum()==7 for z in a),
          sum(z.GetAtomicNum() in (9,17,35,53) for z in a),sum(z.GetIsAromatic() for z in a),cnt(pat[4]),cnt(pat[0]),
          cnt(pat[1]),cnt(pat[2]),cnt(pat[3]),sum(z.IsInRing() for z in a),Descriptors.NumHDonors(m),Descriptors.NumHAcceptors(m),
          Descriptors.TPSA(m),Descriptors.FractionCSP3(m)*n,Descriptors.RingCount(m),Descriptors.NumRotatableBonds(m),cnt(pat[5])])/n
        F[i]=gen.GetFingerprintAsNumPy(m);mask[i]=True
    with (source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv').open(encoding='utf-8-sig',newline='') as f:tab={r['Item']:r for r in csv.DictReader(f)}
    aliases=['He (Barrer)','H2','O2','N2','CH4']; Y=np.full((len(ids),len(aliases)),np.nan)
    for i,id in enumerate(ids):
        for j,a in enumerate(aliases):
            try:
                x=float(tab[id][a]);Y[i,j]=np.log10(x) if x>0 else np.nan
            except (ValueError,TypeError):pass
    inter=F@F.T; d=F.sum(1); den=d[:,None]+d[None,:]-inter; Q=np.divide(inter,den,out=np.zeros_like(inter),where=den>0)
    return C,Q,Y,fn,mask
def norm(K,Q):
    m=K.mean(0);z=m.mean()
    K=K-K.mean(1)[:,None]-m[None,:]+z; Q=Q-Q.mean(1)[:,None]-m[None,:]+z
    d=max(np.trace(K)/len(K),1e-10);return K/d,Q/d
def build(X,y,t,v,w,names,C,F,Y):
    old=b.batch(X,y,t,v,w,names)
    A,Z,k=b.transform(C,t,v,mincov=.85)
    old['chemL']=b.kernel(A,Z,'linear');old['chemR']=b.kernel(A,Z,1)
    old['fp']=norm(F[np.ix_(t,t)],F[np.ix_(v,t)])
    for key in ('full','chain','fine','polymer','rdkit'):
        T,V,ki=b.transform(X[key],t,v,mincov=.55)
        score=[]; pred=[]
        for j in range(Y.shape[1]):
            keep=np.isfinite(Y[t,j])
            if keep.sum()<15 or not T.shape[1]:continue
            ty=Y[t[keep],j]
            if ty.std()<1e-8:continue
            U=T[keep].copy();mu=U.mean(0);U-=mu
            coef=U.T@np.linalg.solve(U@U.T+np.eye(len(U))*(.3*np.square(U).sum()/len(U)+1e-6),(ty-ty.mean())/ty.std())
            score.append((T-mu)@coef);pred.append((V-mu)@coef)
        old[key+'aux']=b.kernel(np.array(score).T,np.array(pred).T,'linear') if score else old[key+'L']
    for f,c in [('fullW','chain35'),('fullW','fp'),('fullR','chemR'),('fullW','chainT')]:
        K,J=old[f];A,C=old[c];old['x'+f+c]=norm(K*A,J*C)
    return old
def candidates():
    D={}
    def add(k,*p):D[k]=p
    add('fixed_anchor',('fullW',1),('chain35',.1))
    for c in ('chemL','chemR','fp','fullaux','chainaux','fineaux','polymeraux','rdkitaux'):
        for t in (.08,.3,1.):
            add(f'{c}_{t}',('fullW',1),('chain35',.15),(c,t))
    for name in ('xfullWchain35','xfullWfp','xfullRchemR','xfullWchainT'):
        for v in (.12,.45):add(f'{name}_{v}',('fullW',1),('chain35',.15),(name,v))
    add('chem_all',('fullW',1),('chain35',.2),('chemR',.2),('fp',.2))
    add('aux_all',('fullW',1),('chain35',.2), *((k+'aux',.12) for k in b.KEYS))
    add('all_5',('fullW',1),('chain35',.25),('fineR',.2),('polymerR',.2),('rdkitR',.2),('fp',.2))
    return D
def fitpath(B,y,D):
    p=np.empty((len(D),len(b.ALPHA),len(next(iter(B.values()))[1])))
    mu=y.mean();c=y-mu
    for i,ps in enumerate(D.values()):
        total=sum(s for _,s in ps);K=sum(B[k][0]*s for k,s in ps)/total;J=sum(B[k][1]*s for k,s in ps)/total
        l,U=eigh(K,check_finite=False);p[i]=((J@U*(U.T@c))@(1/(np.maximum(l,0)[:,None]+b.ALPHA))).T+mu
    return p
def run(X,y,g,w,names,C,F,Y):
    D=candidates(); keys=list(D); P={}; choice={}
    subsets={'anchor':np.array([s=='fixed_anchor' for s in keys]),
             'new_selector':np.array([s!='fixed_anchor' for s in keys]),
             'chem_selector':np.array([s.startswith(('chem','fp')) for s in keys]),
             'aux_selector':np.array(['aux' in s for s in keys]),
             'interaction_selector':np.array([s.startswith('x') for s in keys])}
    for seed in b.SEEDS:
        scores={k:np.zeros(len(y)) for k in subsets};choice[seed]=[]
        for f,(tr,te) in enumerate(b.split(g,5,seed)):
            O=np.zeros((len(D),len(b.ALPHA),len(tr)))
            for t,v in b.split(g[tr],3,seed+1009*(f+1)):
                O[:,:,v]=fitpath(build(X,y,tr[t],tr[v],w,names,C,F,Y),y[tr[t]],D)
            L=np.square(O-y[tr]).mean(2)
            T=fitpath(build(X,y,tr,te,w,names,C,F,Y),y[tr],D); record={}
            for name,mask in subsets.items():
                i,j=np.unravel_index(np.argmin(np.where(mask[:,None],L,np.inf)),L.shape)
                scores[name][te]=T[i,j];record[name]=[keys[i],float(b.ALPHA[j])]
            choice[seed].append(record)
        P[seed]=scores
    return P,choice
def evaluate(P,y,g):
    k=list(next(iter(P.values()))); Y=np.array([[preds[a] for a in k] for preds in P.values()]); err=np.square(Y-y)
    base=1-err.mean(2)/y.var();idx=[np.flatnonzero(g==a) for a in np.unique(g)]; rng=np.random.default_rng(40); boot=[]
    for _ in range(4000):
        z=np.concatenate([idx[i] for i in rng.integers(len(idx),size=len(idx))]); boot.append((err[:,0,z].mean()-err[:,:,z].mean((0,2)))/max(y[z].var(),1e-12))
    return {n:{'mean_R2':float(base[:,i].mean()),'seeds':base[:,i],
        'delta_vs_anchor':float((base[:,i]-base[:,0]).mean()),'CI90_delta':np.quantile(boot,[.05,.95],axis=0)[:,i]} for i,n in enumerate(k)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args();a.out.mkdir(exist_ok=True)
    X,y,g,ids,w,names,audit=load(a.source)
    with threadpool_limits(1):
        C,F,Y,fn,mask=extras(g,ids,a.source); pred,choice=run(X,y,g,w,names,C,F,Y)
        out={'exploratory':True,'paired':evaluate(pred,y,g),'selections':choice,
             'aux_coverage':dict(zip(('He','H2','O2','N2','CH4'),np.isfinite(Y).sum(0))),
             'auxiliary_inputs_at_prediction':False,'chemical_graph_coverage':int(mask.sum()),'new_feature_names':fn}
        cg,n=neighborhood(g); P,_=run(X,y,cg,w,names,C,F,Y)
        out['chemical_blocked_paired']=evaluate(P,y,cg)
        dump(a.out/'extension.json',out)
if __name__=='__main__':main()
