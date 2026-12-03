"""Train Yang prior using atom environments crossing repeat-unit boundaries."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'round6')]
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from rdkit import Chem,RDLogger
from rdkit.Chem import rdFingerprintGenerator
from paper_transfer import tp,b,ct,pe,compare,load,neighborhood,old_modules,wf,dump,threadpool_limits

GEN=rdFingerprintGenerator.GetMorganGenerator(radius=3)
KWEIGHTS=[0.,.25,.6,1.]

def make_chain(smiles,n=9):
    m=pe.molecule(smiles)
    if m is None:
        return None,None
    ends=sorted(a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()==0)
    if len(ends)!=2 or any(m.GetAtomWithIdx(j).GetDegree()!=1 for j in ends):
        return None,None
    L,R=(m.GetAtomWithIdx(j).GetNeighbors()[0].GetIdx() for j in ends)
    bl,br=(m.GetBondBetweenAtoms(j,q).GetBondType() for j,q in zip(ends,[L,R]))
    if bl!=br or bl not in [Chem.BondType.SINGLE,Chem.BondType.DOUBLE]:
        return None,None
    A=m.GetNumAtoms()
    Q=Chem.RWMol(m)
    # Use enough copies for a radius-3 environment to avoid either physical end.
    for rep in range(1,n):
        Q.InsertMol(m)
        Q.AddBond((rep-1)*A+R,rep*A+L,bl)
    deleted=sorted([rep*A+j for rep in range(n) for j in ends
                    if (rep,j) not in [(0,ends[0]),(n-1,ends[-1])]])
    c=n//2
    root=[c*A+j-int(np.searchsorted(deleted,c*A+j)) for j in range(A) if j not in ends]
    for j in reversed(deleted):
        Q.RemoveAtom(j)
    try:
        m2=Q.GetMol();Chem.SanitizeMol(m2)
        return m2,root
    except (ValueError,RuntimeError):
        return None,None

def fingerprints(smiles):
    maps=[]; reused={}; mode=[]
    for s in smiles:
        if s not in reused:
            original=pe.molecule(s)
            if original is None:
                reused[s]=({},'invalid')
            else:
                m,a=make_chain(s)
                if m is None:
                    reused[s]=(GEN.GetSparseCountFingerprint(original).GetNonzeroElements(),'unlinked')
                else:
                    reused[s]=(GEN.GetSparseCountFingerprint(m,fromAtoms=a).GetNonzeroElements(),'periodic')
        f,m=reused[s]
        maps.append(f);mode.append(m)
    key={k:j for j,k in enumerate(sorted(set().union(*(set(f) for f in maps))))}
    rows=[];cols=[];values=[]
    for i,f in enumerate(maps):
        n=sum(v*v for v in f.values())**.5
        for k,v in f.items():
            rows.append(i);cols.append(key[k]);values.append(v/n)
    X=csr_matrix((values,(rows,cols)),shape=(len(maps),len(key)))
    return (X@X.T).toarray(),np.asarray(mode)

def alias_audit(K,mode,g,chem,ids):
    ok=mode=='periodic'
    pairs=np.triu((K>=1-1e-10)&(g[:,None]!=g)&ok[:,None]&ok,1)
    return [{'items':[str(ids[i]),str(ids[j])],'crosses_chemical_groups':bool(chem[i]!=chem[j])}
           for i,j in zip(*np.where(pairs))]

def centered(K,t,v):
    A,J=K[np.ix_(t,t)],K[np.ix_(v,t)]
    return bkernel_normalize(A,J)

def bkernel_normalize(A,J):
    avg=A.mean(0);grand=avg.mean()
    C=A-A.mean(1)[:,None]-avg[None,:]+grand
    D=J-J.mean(1)[:,None]-avg[None,:]+grand
    scale=max(C.trace()/len(C),1e-10)
    return C/scale,D/scale

def prior(K,D,P,n,target_n,ey,groups,periodic_only=False):
    arms=[(w,a,l) for w in tp.MIX for a in tp.LAM for l in KWEIGHTS if (l>0)==periodic_only]
    error=np.zeros((len(arms),n))
    def predict(t,v,k):
        w,a,l=k
        A,J=tp.kern(K,D,t,v,w)
        C,F=centered(P,t,v)
        return tp.forecast((1-l)*A+l*C,(1-l)*J+l*F,ey[t],a)
    for t,v in b.split(groups,5,8802):
        for i,k in enumerate(arms):
            error[i,v]=np.square(predict(t,v,k)-ey[v])
    i=int(error.mean(1).argmin())
    t=np.arange(n);v=np.arange(n,n+target_n)
    return predict(t,v,arms[i]),{'descriptor_weight_alpha_periodic_weight':arms[i],
        'chemical_CV_for_model_selection_R2':1-error[i].mean()/ey.var()}

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--external',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    z=a.parse_args()
    X,y,g,ids,w,names,_=load(z.source)
    RDLogger.DisableLog("rdApp.*")
    mods=old_modules(z.source)
    meta=z.source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv'
    assert pe.sha(meta)==pe.EXPECTED['bath']
    tab=pd.read_csv(meta)
    # All parseable raw Bath entries, not only the test cohort, for alias screen.
    bath=[pe.key(m) for s in tab.SMILES if (m:=pe.molecule(s)) is not None]
    aa=json.loads((z.source/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json').read_text(encoding='utf-8-sig'))
    bath+=list(dict.fromkeys(r['canonical_psmiles'] for r in aa['source']['chain']['Item_audit'] if r.get('canonical_psmiles')))
    ext_hash=pe.sha(z.external)
    assert ext_hash==pe.BASELINE["yang_structures_morgan_lt_0.70.csv"][1]
    ext,tm=ct.get_ext(z.external);n=len(ext);ee=np.array(ext)
    pr,mode=fingerprints([*ext,*g,*bath])
    q=n+len(g)
    # Near-identical periodic aliases are held out of all changed prior models.
    # 0.95 is chosen before Bath outcome evaluation; conservative over-exclusion.
    nearest=pr[:n,n:].max(1)
    good=np.flatnonzero(nearest<.95)
    assert len(good)>=75
    take=np.r_[good,np.arange(n,q)]
    cg,_=neighborhood(g)
    with threadpool_limits(1):
        K,D=tp.feats(list(ee[good])+list(g))
        cl,_=neighborhood(ee[good],.70)
        P=pr[np.ix_(take,take)]
        q0,stat0=prior(K,D,P,len(good),len(y),tm[good],cl)
        q1,stat1=prior(K,D,P,len(good),len(y),tm[good],cl,periodic_only=True)
        out={'method':'Canonical Morgan screen and additional periodic cosine >=.95 against all parseable Bath molecules; compare both priors on the same screened external set.',
             'external_sha256':ext_hash,'external_original':n,'external_retained':len(good),'external_chemical_groups':len(set(cl)),
             'periodic_coverage_external':int(np.sum(mode[:n]=='periodic')),'periodic_coverage_Bath_items':int(np.sum(mode[n:q]=='periodic')),
             'external_models':{'new_screen_only':stat0,'periodic_transfer':stat1},
             'prior_correlation':np.corrcoef(q0,q1)[0,1],
             'same_periodic_vector_cross_canonical_Bath_items':alias_audit(pr[n:q,n:q],mode[n:q],g,cg,ids)}
        R=json.loads((ROOT/'round3/weighted_fusion_results.json').read_text())
        for name,groups in [('canonical',g),('chemical',cg)]:
            old=R[name]['plot_inputs']
            assert np.array_equal(old['id'],ids) and np.allclose(old['y'],y)
            pred={'locked':np.array(old['prediction_by_seed']['blend_0.3'])}
            for k,p in [('new_screen_only',q0),('periodic_transfer',q1)]:
                o,_=wf.run(X,y,groups,w,names,mods,p,ct.FRESH)
                pred[k]=np.stack([o[s]['blend_0.3'] for s in ct.FRESH])
            out[name]={'against_locked':compare(pred,y,groups),'against_matched_screen':compare({k:pred[k] for k in ['new_screen_only','periodic_transfer']},y,groups)['periodic_transfer']}
            print(name,{k:round(v['mean_r2'],4) for k,v in out[name]['against_locked'].items()},flush=True)
            dump(z.out,out)
if __name__=='__main__':
    main()
