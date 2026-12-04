"""Training-only transfer from measured, dissimilar, external polymer CO2 labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,csv,hashlib
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from rdkit import Chem,DataStructs,rdBase
from rdkit.Chem import rdFingerprintGenerator,Descriptors
import benchmark as b
from audits import old_modules,dump
from data import load,neighborhood
from extension import evaluate
LAM=[.008,.025,.08,.25,.8]
MIX=[.0,.3,.7]
SCALES=[0,.10,.25,.5,1]
def feats(smiles):
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    arrays=[]; fin=[]
    for s in smiles:
        m=Chem.MolFromSmiles(s)
        if m is None:raise ValueError('Invalid canonical source structure')
        arrays.append(gen.GetFingerprintAsNumPy(m)); atoms=[a for a in m.GetAtoms() if a.GetAtomicNum()>1];n=max(1,len(atoms))
        fin.append(np.r_[np.log(n),[sum(x.GetAtomicNum()==j for x in atoms)/n for j in [6,7,8,9,14,16,17]],
                     sum(a.GetIsAromatic() for a in atoms)/n,Descriptors.NumRotatableBonds(m)/n,
                     Descriptors.NumHDonors(m)/n,Descriptors.NumHAcceptors(m)/n,
                     Descriptors.TPSA(m)/n,Descriptors.FractionCSP3(m),Descriptors.RingCount(m)/n,
                     Descriptors.NumAromaticRings(m)/n,Descriptors.MolLogP(m)/n])
    A=np.asarray(arrays,float); C=A@A.T;ds=A.sum(1);d=ds[:,None]+ds-C
    return np.divide(C,d,out=np.zeros_like(C),where=d>0),np.array(fin)
def kern(K0,D,t,v,w):
    A,Q=K0[np.ix_(t,t)],K0[np.ix_(v,t)]
    # Center/scale externally learned from external folds exclusively.
    F,G,_=b.transform(D,t,v)
    R,S=b.kernel(F,G,1)
    mu=A.mean(0);z=mu.mean()
    AA=A-A.mean(1)[:,None]-mu[None,:]+z;QQ=Q-Q.mean(1)[:,None]-mu[None,:]+z;u=max(AA.trace()/len(A),1e-8)
    return (1-w)*AA/u+w*R,(1-w)*QQ/u+w*S
def forecast(K,J,y,k):
    return y.mean()+J@solve(K+k*np.eye(len(K)),y-y.mean(),assume_a='pos')
def train_prior(external,target):
    ext,ey=external;N=len(ey); K,D=feats(list(ext)+list(target))
    novelty=K[N:,:N].max(1)
    if float(novelty.max())>=.70:raise ValueError(f'External overlap filter mismatch: {novelty.max()}')
    # External calibration compares fixed example clusters, not Bath targets.
    cl,_=neighborhood(np.asarray(ext),.70)
    l=np.zeros((len(MIX),len(LAM),N))
    for t,v in b.split(cl,5,8802):
        for i,w in enumerate(MIX):
            A,B=kern(K,D,t,v,w)
            l[i,:,v]=np.stack([np.square(forecast(A,B,ey[t],k)-ey[v]) for k in LAM],axis=1)
    i,j=np.unravel_index(np.argmin(l.mean(2)),l.shape[:2])
    A,B=kern(K,D,np.arange(N),np.arange(N,N+len(target)),MIX[i])
    return forecast(A,B,ey,LAM[j]),{'external_n':N,'external_groups':len(set(cl)),'within_external_pooled_r2':1-l[i,j].mean()/ey.var(),
             'RDKit_version':rdBase.rdkitVersion,'external_mix_weight_chem_descriptors':MIX[i],'regularization':LAM[j],
             'target_nearest_external_Tanimoto_min_median_max':[novelty.min(),np.median(novelty),novelty.max()] }
def base_components(mods,X,y,w,t,v,prior):
    a,f,c,h=mods
    m=h.build(a,f,c,{'FTIR':X['full'],'Chain':X['chain']},w,t,v)[0]['Model A']
    pred,_,_,operator=h.fit(m,y[t],h.MODELS['Model A'][1])
    return pred,prior[v]-operator@prior[t]
def bounds(x,y,g,w,yy,mods,prior):
    P={}; selection={}
    for seed in b.SEEDS:
        out={'legacy_A':np.zeros(len(yy)),'selected':np.zeros(len(yy))}
        out.update({str(z):np.zeros(len(yy)) for z in SCALES if z>0})
        for j,(t,v) in enumerate(b.split(g,5,seed)):
            L=np.zeros((len(SCALES),len(t)))
            for i,k in b.split(g[t],3,seed+1009*(j+1)):
                p,delta=base_components(mods,x,yy,w,t[i],t[k],prior)
                L[:,k]=np.square(p[None,:]+np.array(SCALES)[:,None]*delta[None,:]-yy[t[k]])
            s=SCALES[np.argmin(L.mean(1))]
            p,delta=base_components(mods,x,yy,w,t,v,prior)
            out['legacy_A'][v]=p;out['selected'][v]=p+s*delta
            for z in SCALES:
                if z>0:out[str(z)][v]=p+z*delta
            selection.setdefault(seed,[]).append(s)
        P[seed]=out
    return evaluate(P,yy,g),selection
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--external',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('round2'));a=p.parse_args()
    X,y,g,ids,w,names,da=load(a.source)
    data=list(csv.DictReader(a.external.open()))
    e=[r['smiles'] for r in data];ey=np.array([float(r['log10_barrer']) for r in data])
    assert len(set(e))==len(e) and len(e)>=100 and np.isfinite(ey).all()
    out={'external_input_sha256':hashlib.sha256(a.external.read_bytes()).hexdigest(),'source':'Yang et al. measured-only CO2, Training only; metadata and filter in external_audit.md',
         'limitations':'No external FTIR; external study chemistry and measurement conditions differ and old literature can overlap even after strict fingerprint filtering; not independent full-stack validation.'}
    with threadpool_limits(1):
        prior,v=train_prior((e,ey),g); out['external_pretrain']=v
        out['prior_alone_unadjusted_transport_R2_descriptive']=b.r2(y,prior)
        mods=old_modules(a.source);cg,_=neighborhood(g)
        for k,groups in [('canonical',g),('chemical_blocks',cg)]:
            r,s=bounds(X,None,groups,w,y,mods,prior);out[k]={'metrics':r,'selected_prior_weight':s}
            print(k,r,flush=True)
    dump(a.out/'transfer_prior_results.json',out)
if __name__=='__main__':main()
