"""Nested block counterfactuals; cross-fitted spectral and CO2 directions."""
from pathlib import Path
import argparse
import json
import sys
from collections import Counter
import numpy as np
from scipy.linalg import eigh,solve
from scipy.stats import spearmanr,rankdata
from rdkit import Chem
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'round6'))
from paper_transfer import b,ct,pe,tp,wf,compare,load,old_modules,neighborhood,dump,threadpool_limits,RDLogger

BANDS={'aromatic_700':(700,830),'fingerprint_1120':(1120,1200),'amide_II':(1490,1580),
       'amide_I':(1590,1690),'carbonyl_1740':(1740,1800),'atm_negative':(2300,2400),
       'CH_stretch':(2800,3000),'OH_NH_3200':(3200,3400)}
FINE=['900-1200','1500-1800','2800-3100','3100-3600']
MOTIF={'ether':'[#6]-[OX2;!$([O]-[CX3]=O)]-[#6]',
       'ester':'[CX3](=[OX1])[OX2][#6]','amide':'[CX3](=[OX1])[NX3]',
       'imide':'[CX3](=[OX1])[NX3][CX3](=[OX1])','OH':'[OX2H]',
       'NH':'[NX3;H1,H2]','aryl':'[c]','nitrile':'[CX2]#[NX1]',
       'siloxane':'[Si]-O-[Si]','fluorinated':'[#6]-F'}
OLD=wf.PRESETS.copy()

def property_bands(S,w):
    # local endpoint baseline: band-average excess absorbance, not peak assignment.
    out={}
    for k,(a,c) in BANDS.items():
        v=(w>=a)&(w<=c); q=S[:,v]; f=(w[v]-w[v][0])/(w[v][-1]-w[v][0])
        lo=S[:,(w>=a-18)&(w<a)].mean(1); hi=S[:,(w>c)&(w<=c+18)].mean(1)
        d=q-(lo[:,None]*(1-f)+hi[:,None]*f)
        out[k]=d.mean(1)
    return out

def all_endpoints(X,w,names):
    E=property_bands(X['full'],w)
    for root in FINE:
        for feature in ('Area','RMS width'):
            name=root+' '+feature
            E['Fine '+name]=X['fine'][:,names['fine'].index(name)]
    return E

def motif_density(g):
    obj={k:Chem.MolFromSmarts(z) for k,z in MOTIF.items()}
    M=[Chem.MolFromSmiles(s) for s in g]
    assert all(m is not None for m in M)
    D={k:np.array([len(m.GetSubstructMatches(q))/max(m.GetNumHeavyAtoms(),1) for m in M]) for k,q in obj.items()}
    # Presence and independent simple chemistry-nuisance set, not a causal control.
    return D,np.column_stack(list(D.values()))

def top_pcs(T,V,k=8,tail=False):
    if T.shape[1]<2:return T,V
    E,P=eigh(T.T@T) if T.shape[1]<len(T) else (None,None)
    if P is None:
        _,_,Q=np.linalg.svd(T,full_matrices=False); P=Q[:k,:].T
    else:P=P[:,-k:]
    return (T-(T@P)@P.T,V-(V@P)@P.T) if tail else (T@P,V@P)

def fit(K,J,Y,lam):
    Y=np.asarray(Y)
    mu=Y.mean(0)
    return mu+J@solve(K+np.eye(len(K))*lam,Y-mu,assume_a='pos',check_finite=False)

def fit_held_training_groups(K,J,Y,lam,groups):
    """Use a fixed fold-fitted kernel; remove entire training groups from the
    response fit for each training feature (exact kernel ridge block deletion)."""
    Y=np.asarray(Y); vec=Y.ndim==1
    if vec:Y=Y[:,None]
    n=len(K)
    L=solve(K+np.eye(n)*lam,np.eye(n),assume_a='pos',check_finite=False)
    h=L.sum(1); mass=h.sum()
    bias=h@Y/mass
    C=L-np.outer(h,h)/mass
    coef=C@Y
    tr=Y.copy()
    for h0 in np.unique(groups):
        j=np.flatnonzero(groups==h0)
        tr[j]-=solve(C[np.ix_(j,j)],coef[j],assume_a='pos',check_finite=False)
    te=bias+J@coef
    return (tr.ravel(),te.ravel()) if vec else (tr,te)

def linear_basis(T,V,Z,W):
    A,Q=b.kernel(Z,W,'linear')
    return T-fit(A,A,T,.35),V-fit(A,Q,T,.35)

def shared(H,V,S,W,groups):
    K,J=b.kernel(H,V,1)
    p,q=fit_held_training_groups(K,J,S,.35,groups)
    return (p,q),(S-p,W-q)

def cached_views(X,t,v):
    D={k:b.transform(X[k],t,v,mincov=.55 if k in ('fine','chain') else .75)[:2] for k in X}
    H,V=[],[]
    for k in ('rdkit','polymer','chain'):
        a,c=D[k]
        H.append(a/np.sqrt(a.shape[1]));V.append(c/np.sqrt(c.shape[1]))
    D['structure']=np.concatenate(H,axis=1),np.concatenate(V,axis=1)
    return D

def family_specs():
    z={}
    for k in ['rdkit','polymer','chain','fine','full']:
        z[k]=[]
        for m in ('linear','pca8','tail8','RBF','co2axis'):
            z[k].append(k+'__'+m)
    for k in BANDS:
        z['window_'+k]=[f'{k}__only',f'{k}__drop',f'{k}__shared',f'{k}__private',f'{k}__spectral_axis']
    return z

FAMILIES=family_specs()
MATCH={'core8':[('fullW',1),('chain35',.15)]}
def design():
    A={}
    for S in FAMILIES.values():
        for key in S:
            if key.endswith('__drop'):
                A[key]=[(key,1),('chain35',.15)]
            else:
                A[key]=[('fullW',1),('chain35',.15),(key,.28)]
    for k in BANDS:
        for u in ('shared','private'):
            A[f'{k}__replace_{u}']=[(f'{k}__drop',1),('chain35',.15),(f'{k}__{u}',.15)]
    return A
NEW=design()

def aug_batch(original,E,prior,groups):
    def aug(X,y,t,v,w,names):
        base=original(X,y,t,v,w,names)
        D=cached_views(X,t,v); T,V=D['full']; H,J=D['structure']
        for k in ['rdkit','polymer','chain','fine','full']:
            P,Q=D[k]
            for m,code in [('linear','linear'),('RBF',1),('pca8','linear'),('tail8','linear'),('co2axis','linear')]:
                if m in ('pca8','tail8'):
                    G,F=top_pcs(P,Q,tail=m=='tail8')
                elif m=='co2axis':
                    K,L=b.kernel(P,Q,'linear')
                    T0=(y-prior)[t]
                    G,F=fit_held_training_groups(K,L,T0,.50,groups[t]); G,F=G[:,None],F[:,None]
                else:G,F=P,Q
                base[k+'__'+m]=b.kernel(G,F,code)
        scale=np.ones(len(w));scale[(w>=1120)&(w<=1200)]=np.sqrt(8);scale[(w>=3200)&(w<=3400)]=2
        for k,(a,c) in BANDS.items():
            z=(w>=a)&(w<=c); P,Q=T[:,z],V[:,z]
            base[k+'__drop']=b.kernel((T*scale)[:,~z],(V*scale)[:,~z],'linear')
            base[k+'__only']=b.kernel(P,Q,'linear')
            (G,F),(U,W)=shared(H,J,P,Q,groups[t])
            base[k+'__shared']=b.kernel(G,F,'linear')
            base[k+'__private']=b.kernel(U,W,'linear')
            K,L=b.kernel(H,J,1)
            Y=E[k][t]
            R,S=fit_held_training_groups(K,L,Y,.35,groups[t]); R,S=R[:,None],S[:,None]
            base[k+'__spectral_axis']=b.kernel(R,S,'linear')
        return base
    return aug

def best(I,keys,y):
    rows=[np.square(I[k]-y).mean(1) for k in keys]
    j=min(range(len(rows)),key=lambda h:rows[h].min())
    return keys[j],int(rows[j].argmin())

def bench(X,y,g,w,names,mods,prior,E,Dchem):
    # Isolated drop tests change only the explicit eight/four core.
    drops=[f'{k}__drop' for k in BANDS]
    replacements=[k for k in NEW if '__replace_' in k]
    candidates=[k for k in NEW if k not in drops+replacements]
    arms=['locked','core8','adaptive_axes',*drops,*replacements,*FAMILIES]
    pred={k:[] for k in arms}; chosen={k:Counter() for k in ['adaptive_axes',*FAMILIES]}
    orig=b.batch
    try:
        b.batch=aug_batch(orig,E,prior,g)
        wf.PRESETS=OLD|MATCH|NEW
        for seed in ct.FRESH:
            R={k:np.full(len(y),np.nan) for k in arms}
            for j,(t,v) in enumerate(b.split(g,5,seed)):
                s=seed+37*(j+1)
                I={}
                for a,c in b.split(g[t],3,s+1009):
                    paths=wf.paths(X,y,g,w,names,t[a],t[c],mods,prior,s)
                    for k,P in paths.items():I.setdefault(k,np.zeros((len(P),len(t))))[:,c]=P
                Q=wf.paths(X,y,g,w,names,t,v,mods,prior,s)
                for key in ['core8',*drops,*replacements]:
                    k,n=best(I,[key],y[t]);R[key][v]=Q[k][n]
                for key,S in [('locked',[]),('adaptive_axes',[best(I,candidates,y[t])[0]]),
                              *[(k,[best(I,[z for z in S if z not in drops],y[t])[0]]) for k,S in FAMILIES.items()]]:
                    wf.PRESETS=OLD|{z:NEW[z] for z in S}
                    K=['ref',*wf.PRESETS]
                    if S:chosen[key].update(S)
                    A,V=wf.select({k:I[k] for k in K},{k:Q[k] for k in K},y[t],j)
                    R[key][v]=A['blend_0.3']
                wf.PRESETS=OLD|MATCH|NEW
            for k in arms:
                assert np.isfinite(R[k]).all()
                pred[k].append(R[k])
            print('property',seed,round(b.r2(y,R['adaptive_axes']),5),flush=True)
    finally:
        b.batch=orig; wf.PRESETS=OLD
    P={k:np.stack(v) for k,v in pred.items()}
    return P,{k:dict(c) for k,c in chosen.items()}

def endpoint_bounds(k):
    if k in BANDS:return BANDS[k]
    return tuple(map(int,k.split()[1].split('-')))

def q2(Y,P,groups):
    # Keep no row without a measured endpoint. Paired cluster bootstrap on the
    # difference between fixed predictive losses and cohort variance.
    valid=np.isfinite(Y)
    good=np.flatnonzero(valid)
    G=groups[good]
    allg,ix=np.unique(G,return_inverse=True)
    U=Y[good]
    E=np.square(P[:,good]-U).mean(0)
    if len(U)<20 or U.var()<1e-12 or len(allg)<15:return None
    W=np.random.default_rng(5049).multinomial(len(allg),np.ones(len(allg))/len(allg),size=1200)
    counts=W@np.bincount(ix)
    ay=W@np.bincount(ix,weights=U)/counts; by=W@np.bincount(ix,weights=U*U)/counts-ay*ay
    e=(W@np.bincount(ix,weights=E))/counts
    B=1-e[by>1e-12]/by[by>1e-12]
    rho=spearmanr(U,P[:,good].mean(0)).statistic
    return {'r2':float(1-E.mean()/U.var()),'CI90_pointwise':np.quantile(B,[.05,.95]),
            'spearman':float(rho) if np.isfinite(rho) else None,'n':len(U),'n_group':len(allg),
            'seed_r2':1-np.square(P[:,good]-U).mean(1)/U.var()}

def r2_gain(Y,P,Q,groups):
    good=np.flatnonzero(np.isfinite(Y)); G=groups[good]; U=Y[good]
    if len(U)<20 or U.var()<1e-12:return None
    ag,ix=np.unique(G,return_inverse=True)
    err=(np.square(Q[:,good]-U)-np.square(P[:,good]-U)).mean(0)
    W=np.random.default_rng(5049).multinomial(len(ag),np.ones(len(ag))/len(ag),size=1200)
    c=W@np.bincount(ix); p=W@np.bincount(ix,weights=U)/c; v=W@np.bincount(ix,weights=U*U)/c-p*p
    z=(W@np.bincount(ix,weights=err))/c
    return {'delta':err.mean()/U.var(),'CI90_pointwise':np.quantile(z[v>1e-12]/v[v>1e-12],[.05,.95])}

def rank_group_ci(U,V,g):
    good=np.isfinite(U)&np.isfinite(V); U=U[good]; V=V[good];g=g[good]
    if len(U)<22 or len(np.unique(V))<2:return None
    chunks=[np.flatnonzero(g==h) for h in np.unique(g)]
    rho=spearmanr(U,V).statistic
    gen=np.random.default_rng(419)
    out=[]
    for _ in range(395):
        p=np.concatenate([chunks[j] for j in gen.integers(0,len(chunks),len(chunks))])
        if np.ptp(U[p])>0 and np.ptp(V[p])>0:out.append(spearmanr(U[p],V[p]).statistic)
    return {'rho':rho,'CI90_pointwise':np.quantile(out,[.05,.95]),'n':len(U)}

VIEWS=['rdkit','polymer','chain','structure','ftir_outside','fine_outside']

def probe(X,y,g,w,names,E,Dchem,prior,motifs):
    models=['chemistry']+[f'{k}__{m}' for k in VIEWS for m in ['linear','pca8','tail8','RBF','conditional_RBF']]
    props={k:[] for k in ['rdkit_linear','pretrained_linear','chain_RBF','FTIR_linear','Fine_RBF']}
    O={a:{k:[] for k in models} for a in E}
    for seed in ct.FRESH:
        Z={a:{k:np.full(len(y),np.nan) for k in models} for a in E}
        r={k:np.full(len(y),np.nan) for k in props}
        for t,v in b.split(g,5,seed):
            D=cached_views(X,t,v)
            C,Q=b.transform(Dchem,t,v)[:2]
            K0,J0=b.kernel(C,Q,'linear')
            for k,s,mode in [('rdkit_linear','rdkit','linear'),('pretrained_linear','polymer','linear'),('chain_RBF','chain',1),
                             ('FTIR_linear','full','linear'),('Fine_RBF','fine',1)]:
                P,F=D[s]; K,J=b.kernel(P,F,mode)
                raw=(y-prior)[t]
                r[k][v]=(fit(K,J,raw,.5)-raw.mean())/max(raw.std(),1e-8)
            for a,Y in E.items():
                low,hi=endpoint_bounds(a)
                # Eliminate the window and its local baseline shoulders; Fine input
                # excludes every interval overlapping the narrow target or wide aggregate.
                q=(w<low-18)|(w>hi+18)
                fine_intervals=np.array([tuple(map(int,s.split()[0].split('-'))) for s in names['fine']])
                keep=(fine_intervals[:,1]<low-18)|(fine_intervals[:,0]>hi+18)
                P=b.transform(X['fine'][:,keep],t,v,mincov=.55)[:2]
                DD={**D,'ftir_outside':(D['full'][0][:,q],D['full'][1][:,q]),'fine_outside':P}
                sel=np.flatnonzero(np.isfinite(Y[t]))
                assert len(sel)>10
                idx=np.ix_(sel,sel); yy=Y[t][sel]
                Z[a]['chemistry'][v]=fit(K0[idx],J0[:,sel],yy,.55)
                for k in VIEWS:
                    P,H=DD[k]
                    if not P.shape[1]:raise ValueError(k)
                    for m in ['linear','pca8','tail8','RBF','conditional_RBF']:
                        if m in ('pca8','tail8'):
                            A,B=top_pcs(P,H,tail=m=='tail8')
                        else:A,B=P,H
                        K,J=b.kernel(A,B,1 if m.endswith('RBF') else 'linear')
                        if m=='conditional_RBF':
                            # Compare explicit motif-only to additive motif+remainder
                            # kernel; strip linear feature content predictable by those motifs.
                            U,W=linear_basis(P,H,C,Q); K,J=b.kernel(U,W,1)
                            K=.5*(K+K0);J=.5*(J+J0)
                        Z[a][f'{k}__{m}'][v]=fit(K[idx],J[:,sel],yy,.55)
        for k in props:props[k].append(r[k])
        for a in E:
            for k in models:O[a][k].append(Z[a][k])
        print('probes',seed,flush=True)
    rec={}
    for a,Y in E.items():
        rec[a]={}
        for k in models:
            P=np.stack(O[a][k])
            assert np.isfinite(P).all()
            score=q2(Y,P,g)
            if k.endswith('conditional_RBF') and score is not None:
                score['gain_vs_explicit_motifs']=r2_gain(Y,P,np.stack(O[a]['chemistry']),g)
            rec[a][k]=score
    # Exploratory orientation checks. Avoid selecting a direction by the held-out
    # endpoint or confusing directly overlapping FTIR inputs with external recovery.
    assoc={}
    for k,R in props.items():
        z=np.mean(R,axis=0)
        assoc[k]={'band_rho':{c:rank_group_ci(z,Y,g) for c,Y in E.items()},
                  'motif_rho':{c:rank_group_ci(z,V,g) if np.sum(V>0)>=8 else None for c,V in motifs.items()},
                  'property_residual_rho':rank_group_ci(z,y-prior,g)}
    motif_checks={c:{k:rank_group_ci(Y,V,g) if np.sum(V>0)>=8 else None for k,V in motifs.items()}
                  for c,Y in E.items()}
    return {'cross_recovery':rec,'CO2_direction_associations':assoc,'band_motif_associations':motif_checks,
            'motif_positive_items':{x:int(np.sum(z>0)) for x,z in motifs.items()}}

def main():
    c=argparse.ArgumentParser(description=__doc__)
    for k in ['source','external','out']:c.add_argument('--'+k,required=True,type=Path)
    c.add_argument('--stage',choices=['property','probe'],required=True)
    a=c.parse_args()
    RDLogger.DisableLog('rdApp.*')
    X,y,g,ids,w,names,audit=load(a.source); E=all_endpoints(X,w,names); M,H=motif_density(g)
    assert pe.sha(a.external)==pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    ref=json.loads((ROOT/'round3/weighted_fusion_results.json').read_text())
    out={'seed_order':ct.FRESH,'stage':a.stage,'bands':BANDS,'fine_endpoints':FINE,'motifs':MOTIF,
         'cohort':audit,'exploratory':True}
    with threadpool_limits(1):
        cg,_=neighborhood(g)
        prior,_=tp.train_prior(ct.get_ext(a.external),g)
        if a.stage=='property':mods=old_modules(a.source)
        for k,G in [('canonical',g),('chemical',cg)]:
            if a.stage=='probe':
                out[k]=probe(X,y,G,w,names,E,H,prior,M)
            else:
                P,V=bench(X,y,G,w,names,mods,prior,E,H)
                raw=ref[k]['plot_inputs']
                assert np.array_equal(raw['id'],ids) and np.allclose(raw['y'],y)
                assert np.allclose(P['locked'],raw['prediction_by_seed']['blend_0.3'],atol=1e-8,rtol=1e-8)
                features=['locked','adaptive_axes',*FAMILIES]
                controls=['core8']+[j for j in P if j.endswith('__drop') or '__replace_' in j]
                support=[]
                for seed in ct.FRESH:
                    dd=np.zeros(len(y))
                    for t,v in b.split(G,5,seed):
                        # cosine of raw centered row-normalized X, computed without labels
                        A=X['full'][t];B=X['full'][v]; A=A-A.mean(1,keepdims=True);B=B-B.mean(1,keepdims=True)
                        A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-9)
                        B=B/np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-9)
                        dd[v]=np.max(B@A.T,axis=1)
                    support.append(dd)
                s=np.mean(support,axis=0); order=np.argsort(s); n=len(s)//3
                domain={l:{'n':len(z),'cosine_range':[s[z].min(),s[z].max()],
                           'MAE':{j:np.abs(pred[:,z]-y[z]).mean() for j,pred in P.items() if j in features}}
                        for l,z in [('low',order[:n]),('high',order[-n:])]}
                out[k]={'complete':compare({j:P[j] for j in features},y,G),
                        'matched_core':compare({j:P[j] for j in controls},y,G),'selection':V,
                        'nearest_training_spectrum_domain':domain}
            dump(a.out,out)
if __name__=='__main__':main()
