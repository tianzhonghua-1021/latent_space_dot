"""Atlas 06: frozen Bath-to-polyVERSE portability of repeat-graph property axes."""
from pathlib import Path
from collections import defaultdict, Counter
import argparse
import sys
import json
import importlib.util
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import spearmanr
from rdkit import Chem, DataStructs, RDLogger, rdBase
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'05_external_validation'
spec=importlib.util.spec_from_file_location('atlas05', BASE/'experiment.py')
a5=importlib.util.module_from_spec(spec); spec.loader.exec_module(a5)
b=a5.b
LOCK='atlas06-2026-12-03-v1'
PRIOR_COHORT_SHA='b799ba97504e9da7515637ebae2764e57183e12087521f597cb4711f16d41cfa'
SMARTS={
    'all_carbonyl':'[#6]=[#8]',
    'ester_like':'[#6](=[#8])-[#8]-[#6]',
    'amide_like':'[#6](=[#8])-[#7]',
    'carboxylic_acid_like':'[#6](=[#8])-[OX2H1]',
    'non_acyl_ether':'[#6;!$(C=O)]-[OX2;H0]-[#6;!$(C=O)]',
    'non_acyl_hydroxyl':'[#6;!$(C=O)]-[OX2H1]',
    'nh_donor':'[#7;!H0;+0]',
    'aromatic_ring_atom':'[a]',
}
TOPO=['link_path_fraction','aromatic_link_path_fraction','ring_link_path_fraction','hetero_link_path_fraction','rotatable_proxy_path_fraction',
      'off_path_branch_per_path_atom','mean_distance_off_path','max_distance_off_path']
CTL=['log_heavy_atoms','C','N','O','S','F_Cl_Br_I','P_Si_B','other_heavy']
VIEWS={'motifs': list(SMARTS), 'link_graph': TOPO, 'composition': CTL}
ARMS=['morgan','motifs','link_graph','composition','joint_2axis','control_double_weight']
CMP={'motifs':'morgan','link_graph':'morgan','joint_2axis':'control_double_weight',
     'motifs_vs_composition':'composition','link_graph_vs_composition':'composition'}
A5_SPEC={name:Chem.MolFromSmarts(s) for name,s in SMARTS.items()}
PROPS=['p_exp_CO2','d_exp_CO2','s_exp_CO2']


def assert_inputs(poly,yang=None):
    assert a5.sha(poly)==a5.POLY_SHA
    if yang is not None: assert a5.sha(yang)==a5.YANG_SHA


def graph(s, g):
    k,_=g.audit(s)
    if not k: return None
    m=a5.mol(k)
    try:
        z,i=g.construct(k,3)
        c=a5.cap(m)
        if c is None: return None
        return k,m,c,Chem.RemoveHs(z),i['shortest_backbone_path']
    except (RuntimeError,ValueError): return None


def descriptors(Z):
    k,m,c,z,path=Z
    atoms=[a for a in z.GetAtoms() if a.GetAtomicNum()>1]
    n=len(atoms)
    # Chem.RemoveHs retains the source order of heavy atoms, but source z had added
    # non-terminal explicit H amid heavy atoms; reconstruct shortest path by terminal tags.
    terminal=[]
    for side in ('left','right'):
        end=[a.GetIdx() for a in z.GetAtoms() if a.HasProp('terminal_'+side)]
        assert len(end)==1
        terminal.append(end[0])
    path=(terminal[0],) if terminal[0]==terminal[1] else Chem.GetShortestPath(z,*terminal)
    ps=set(path); h=len(path); assert all(z.GetAtomWithIdx(i).GetAtomicNum()>1 for i in path)
    pair_bonds=[z.GetBondBetweenAtoms(i,j) for i,j in zip(path,path[1:])]
    D=Chem.GetDistanceMatrix(z)
    path_atoms=[z.GetAtomWithIdx(i) for i in path]
    idx=[a.GetIdx() for a in atoms if a.GetIdx() not in ps]
    off_path_dist=D[np.ix_(idx,path)].min(1) if idx else []
    arom=lambda At: np.mean([a.GetIsAromatic() for a in At])
    rings=lambda At: np.mean([a.IsInRing() for a in At])
    hetero=lambda At: np.mean([a.GetAtomicNum()!=6 for a in At])
    rot=lambda bo: (bo.GetBondType()==Chem.BondType.SINGLE and not bo.IsInRing()
                  and bo.GetBeginAtom().GetDegree()>1 and bo.GetEndAtom().GetDegree()>1
                  and not any(a.GetAtomicNum()==7 and any(
                      x.GetAtomicNum()==6 and any(
                          bb.GetBondType()==Chem.BondType.DOUBLE and bb.GetOtherAtom(x).GetAtomicNum()==8
                          for bb in x.GetBonds()) for x in a.GetNeighbors())
                          for a in (bo.GetBeginAtom(),bo.GetEndAtom())))
    topo=[h/n,arom(path_atoms),rings(path_atoms),hetero(path_atoms),sum(rot(i) for i in pair_bonds)/max(len(pair_bonds),1),
          sum(sum(x.GetAtomicNum()>1 and x.GetIdx() not in ps for x in a.GetNeighbors()) for a in path_atoms)/h,
          float(np.mean(off_path_dist)) if len(off_path_dist) else 0.,
          max(off_path_dist,default=0.)]
    element_groups=[{6},{7},{8},{16},{9,17,35,53},{15,14,5}]
    covered=set.union(*element_groups)
    comp=[np.log1p(n/3)]+[sum(a.GetAtomicNum() in B for a in atoms)/n for B in element_groups]
    comp+=[sum(a.GetAtomicNum() not in covered for a in atoms)/n]
    return {'motifs':[len(z.GetSubstructMatches(t,uniquify=True,maxMatches=3000))/n for t in A5_SPEC.values()],
            'link_graph':list(map(float,topo)), 'composition':list(map(float,comp))}


def fp(m): return a5.FP.GetFingerprint(m)
def key(m): return a5.key(m)
def maxsim(f,L): return float(max(DataStructs.BulkTanimotoSimilarity(f,L)))


def freeze(src,poly,yang,out):
    assert_inputs(poly,yang)
    _,y,bath_g,_,_,_,_=a5.bath.load(src)
    generation,*_=a5.load_source(src)
    reference=src/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv'
    extra=pd.read_csv(reference,usecols=['SMILES']).SMILES.dropna().astype(str).tolist()
    ref=sorted(set(extra+list(bath_g)))
    mr=[m for s in ref if (m:=a5.mol(s)) is not None]
    cr=[m for z in mr if (m:=a5.cap(z)) is not None]
    pr=[Z[3] for s in ref if (Z:=graph(s,generation)) is not None]
    fmr,fcr,fpr=([fp(m) for m in R] for R in (mr,cr,pr)); kmr,kcr,kpr=({key(m) for m in R} for R in (mr,cr,pr))
    Y=[m for z in pd.read_csv(yang,usecols=['Smiles']).Smiles if (m:=a5.mol(z)) is not None]
    ky={key(m) for m in Y}; cy={key(m) for z in Y if (m:=a5.cap(z)) is not None}

    # Deterministically recreate the original 60, not just supported 13/38, before new external labels.
    prior=out.with_suffix('.atlas05_excluded.json')
    J=a5.screen(src,poly,yang,prior)
    assert a5.sha(prior)==PRIOR_COHORT_SHA,'Atlas 05 enrollment differs from previously recorded freeze'
    old=[graph(row['smiles'],generation) for row in J['selected']]
    kc_old={key(z[2]) for z in old}; kp_old={key(z[3]) for z in old}
    f_old=[fp(z[3]) for z in old]

    stages=Counter()
    df=pd.read_csv(poly,usecols=['property','smiles_string','p_csmiles','source'])
    eligible=defaultdict(list)
    # chemistry-only repeated-encoding grouping; no values or labels loaded here.
    for r in df[df.property.isin(PROPS)].itertuples():
        O=graph(r.smiles_string,generation)
        if O is None: stages[(r.property,'not two-ended linked graph')]+=1;continue
        canonical=graph(r.p_csmiles,generation)
        views=[O]+([canonical] if canonical is not None else [])
        if any(key(m) in kmr or key(c) in kcr or key(z) in kpr for _,m,c,z,_ in views):
            stages[(r.property,'exact Bath')]+=1;continue
        if any(key(m) in ky or key(c) in cy for _,m,c,z,_ in views):
            stages[(r.property,'exact Yang')]+=1;continue
        if any(key(c) in kc_old or key(z) in kp_old or maxsim(fp(z),f_old)>=.70 for _,m,c,z,_ in views):
            stages[(r.property,'exact or near Atlas05 enrolled N3')]+=1;continue
        sim=max(max(maxsim(fp(m),fmr),maxsim(fp(c),fcr), maxsim(fp(z),fpr)) for _,m,c,z,_ in views)
        if sim>=.70: stages[(r.property,'near Bath')]+=1;continue
        stages[(r.property,'eligible')]+=1
        eligible[key(O[2])].append((r.property,int(r.Index),O,sim))

    fit=[graph(s,generation) for s in bath_g]
    assert all(z is not None for z in fit)
    records=[]; rep=[]
    for k,v in sorted(eligible.items()):
        rec=sorted(v,key=lambda r:(r[0]!='p_exp_CO2',r[2][0],r[1]))[0]; O=rec[2]
        ids={p:sorted(u[1] for u in v if u[0]==p) for p in PROPS}
        records.append(dict(rows=ids, similarity=max(u[3] for u in v), has_d_s=bool(ids[PROPS[1]] and ids[PROPS[2]])))
        rep.append(O)
    L=fit+rep
    feats=[descriptors(i) for i in L]
    f1,f2,f3=([fp(z[i]) for z in rep] for i in (1,2,3))
    components=a5.groups(np.minimum.reduce([a5.dist(f,f) for f in (f1,f2,f3)]))
    for i,g in enumerate(components): records[i]['group']=int(g)
    groups,_=a5.bath.neighborhood(bath_g)
    F={k:np.array([z[k] for z in feats]) for k in VIEWS}
    FPs=[fp(z[1]) for z in L]; M=1-a5.dist(FPs,FPs)
    n=len(y); v=np.arange(n,len(L))
    cv=defaultdict(list); nested=defaultdict(list)
    for seed in a5.SEEDS:
        yy={k:np.zeros((len(a5.AL),n)) for k in ARMS}
        oo={k:np.zeros(n) for k in ARMS}
        for j,(t,w) in enumerate(b.split(groups,5,seed)):
            inn={k:np.zeros((len(a5.AL),len(t))) for k in ARMS}
            for i,e in b.split(groups[t],3,seed+37*(j+1)+1009):
                for k,z in fit_predict(M,F,y,groups,t[i],t[e])[0].items():inn[k][:,e]=z
            for k,z in fit_predict(M,F,y,groups,t,w)[0].items():
                yy[k][:,w]=z; oo[k][w]=z[np.argmin(np.square(inn[k]-y[t]).mean(1))]
        for k in ARMS:
            cv[k].append(np.square(yy[k]-y).mean(1));nested[k].append(float(b.r2(y,oo[k])))
    preds,scores,coef=fit_predict(M,F,y,groups,np.arange(n),v)
    alphaidx={k:int(np.argmin(np.mean(cv[k],0))) for k in ARMS}
    a5.dump(out,dict(lock=LOCK,code_sha=a5.sha(__file__),source_commit=a5.bath.SOURCE,
                     poly_sha=a5.POLY_SHA, yang_sha=a5.YANG_SHA,excluded_atlas05_cohort_sha=a5.sha(prior),
                     audit={p:{reason:num for (q,reason),num in stages.items() if p==q} for p in PROPS},
                     rdkit=rdBase.rdkitVersion, bath=n,groups_bath=len(set(groups)),records=records,
                     alpha={k:float(a5.AL[alphaidx[k]]) for k in ARMS}, nested=dict(nested),
                     axes={k:dict(zip(VIEWS[k],z)) for k,z in coef.items()},
                     pred={k:preds[k][alphaidx[k]].tolist() for k in ARMS},
                     score={k:v.tolist() for k,v in scores.items()}))
    print('FROZEN',a5.sha(out),'entries',len(records),'P',sum(bool(r['rows']['p_exp_CO2']) for r in records),flush=True)


def fit_predict(M,F,y,groups,t,v):
    T,V=a5.center(M[np.ix_(t,t)],M[np.ix_(v,t)])
    r=a5.cross_fit_resid(T,y[t],groups[t])
    mean=y[t].mean()
    outer={}; inner={}; scores={}; coef={}
    for k in VIEWS:
        X,Z,_=b.transform(F[k],t,v,mincov=.99)
        assert X.shape[1]==8 and Z.shape[1]==8
        # 8 dimensions + same shrinkage + 1 derived linear score on every added view.
        weights=solve(X.T@X/len(t)+.25*np.eye(8),X.T@(r-r.mean())/len(t),assume_a='pos')
        x=X@weights; z=Z@weights; scale=max(x.std(),1e-10)
        x,z=x/scale,z/scale
        outer[k]=np.outer(x,x);inner[k]=np.outer(z,x)
        scores[k]=z; coef[k]=(weights/scale).tolist()
    choices={'morgan':[],'motifs':['motifs'],'link_graph':['link_graph'],'composition':['composition'],
             'joint_2axis':['motifs','link_graph'],'control_double_weight':['composition','composition']}
    paths={k:((T+.15*sum(outer[x] for x in ss))/(1+.15*len(ss)),
              (V+.15*sum(inner[x] for x in ss))/(1+.15*len(ss))) for k,ss in choices.items()}
    return a5.curve(paths,y[t]),scores,coef


def evaluate(poly,freeze_file,expected,out):
    assert_inputs(poly)
    assert a5.sha(freeze_file)==expected
    J=json.loads(freeze_file.read_text()); assert J['lock']==LOCK and J['code_sha']==a5.sha(__file__)
    df=pd.read_csv(poly,usecols=['property','value','unscaled_value'])
    # Do not use cgs D or S as model inputs; they are secondary external outcomes.
    Y={}
    for p in PROPS:
        ys=[]
        for row in J['records']:
            D=df.loc[row['rows'][p]]
            assert (D.property==p).all()
            rr=pd.to_numeric(D.unscaled_value,errors='coerce'); aa=pd.to_numeric(D.value,errors='coerce')
            ok=np.isfinite(rr)&(rr>0)&np.isfinite(aa)
            if ok.any():
                if p==PROPS[0]:np.testing.assert_allclose(np.log10(rr[ok]),aa[ok],rtol=0,atol=2e-5)
                ys.append(float(np.median(np.log10(rr[ok])))+(10 if p==PROPS[0] else 0))
            else:ys.append(np.nan)
        Y[p]=np.array(ys)
    y=Y[PROPS[0]]
    groups=np.array([x['group'] for x in J['records']])
    sim=np.array([x['similarity'] for x in J['records']])
    P={k:np.array(v) for k,v in J['pred'].items()}
    rng=np.random.default_rng(608)
    def metrics(q):
        yy=y[q]; gr=groups[q]; sim0=sim[q]
        _,gi=np.unique(gr,return_inverse=True); ng=len(set(gr))
        count=lambda z:np.bincount(gi,weights=z,minlength=ng)
        boot=rng.multinomial(ng,np.ones(ng)/ng,10000)
        samples=boot@count(np.ones(len(yy)))
        denom=np.maximum(boot@count(yy**2)-(boot@count(yy))**2/samples,1e-14)
        err={k:v[q]-yy for k,v in P.items()}
        res={k:dict(R2=float(b.r2(yy,P[k][q])),MAE=float(np.abs(e).mean()), bias=float(e.mean()),
                    rho=float(spearmanr(P[k][q],yy).statistic)) for k,e in err.items()}
        delta={}
        for k,ref in CMP.items():
            target=k.split('_vs_')[0]; sq=err[ref]**2-err[target]**2; ae=np.abs(err[ref])-np.abs(err[target])
            zs=(boot@count(sq))/denom
            delta[k]=dict(baseline=ref,delta_R2=float(sq.mean()/yy.var()),
                          family95=np.quantile(zs,[.005,.995]).tolist(),
                          unadjusted95=np.quantile(zs,[.025,.975]).tolist(),delta_MAE=float(ae.mean()))
        d=[{'n':len(i),'similarity_mean':float(sim0[i].mean()),'MAE':{k:float(np.abs(v[i]).mean()) for k,v in err.items()}}
           for i in np.array_split(np.argsort(sim0),3)]
        return dict(n=len(yy),groups=ng,metrics=res,contrasts=delta,AD=d)
    use=np.isfinite(y); stats=metrics(use)
    # Sensitivity: one record per connected chemistry cluster, retained with highest similarity
    # to Bath (ties by frozen file order); this uses no target magnitude.
    q=np.zeros(len(y),bool)
    for g in np.unique(groups[use]):
        opts=np.flatnonzero(use&(groups==g)); q[opts[np.argmax(sim[opts])]]=True
    sensitivity=metrics(q)
    score={k:np.array(v) for k,v in J['score'].items()}
    both=np.isfinite(Y[PROPS[1]])&np.isfinite(Y[PROPS[2]])
    panels={}
    for p in PROPS:
        v=Y[p]; keep=np.isfinite(v) if p==PROPS[0] else both
        rhs=v[keep] if p!=PROPS[0] else v[keep]-P['morgan'][keep]
        panels[p]=dict(n=int(keep.sum()),groups=len(set(groups[keep])),
                       rho={k:float(spearmanr(z[keep],rhs).statistic) for k,z in score.items()} if keep.sum()>=8 else {})
    a5.dump(out,dict(lock=LOCK,frozen_prediction_sha=expected, source_commit=J['source_commit'],rdkit=J['rdkit'],
                     input_sha256=J['poly_sha'], excluded_atlas05_cohort_sha=J['excluded_atlas05_cohort_sha'],
                     audit=J['audit'],bath=dict(n=J['bath'],groups=J['groups_bath'],nested=J['nested'],alpha=J['alpha'],axes=J['axes']),
                     primary=stats, one_per_cluster=sensitivity, secondary_alignment=panels))
    print(json.dumps(dict(n=stats['n'],n_groups=stats['groups'],metrics=stats['metrics'],contrasts=stats['contrasts'],
                          sensitivity=sensitivity['contrasts'],secondary_alignment=panels),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['freeze','evaluate']);p.add_argument('--source',type=Path)
    p.add_argument('--polyverse',required=True,type=Path);p.add_argument('--yang',type=Path)
    p.add_argument('--frozen',type=Path);p.add_argument('--frozen-sha')
    p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(1):
        if a.phase=='freeze': freeze(a.source,a.polyverse,a.yang,a.out)
        else:evaluate(a.polyverse,a.frozen,a.frozen_sha,a.out)

if __name__=='__main__': main()
