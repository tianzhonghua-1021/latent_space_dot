"""Held-out recovery and chemical motif checks for individual narrow-band descriptors."""
import argparse
from pathlib import Path
import numpy as np
from fine_features import data,d,FEATURES,BANDS,PRIMARY
from scipy.stats import spearmanr

def rank_motif_panel(M,F,G):
    o={}
    for band,raw in F.items():
        o[band]={}
        for j,k in enumerate(FEATURES):
            o[band][k]={}
            for m,z in M.items():
                v=np.isfinite(raw[:,j])
                if (z[v]>0).sum()<8 or (z[v]==0).sum()<8:continue
                test=float(spearmanr(raw[v,j],z[v]).statistic)
                o[band][k][m]={'rho':test,'n':int(v.sum()),'positive':int((z[v]>0).sum())}
    # Predefined chemical checks with paired group intervals, rather than claim
    # significance for every exploratory coefficient in the motif table.
    C={}
    endpoints={'1120':['positive_area','peak_height','signed_area','baseline_slope'],
               '1740':['raw_level','imbalance','signed_area','baseline_slope'],
               'parent_CO':['positive_area','peak_height','signed_area','baseline_slope'],
               '3200':['raw_level','positive_area','rms_width','baseline_slope']}
    for a,S in endpoints.items():
        for k in S:
            j=FEATURES.index(k)
            for m in (['ester','ether'] if a=='1120' else (['NH','amide','OH'] if a=='3200' else ['ester','amide'])):
                z=M[m];q=np.isfinite(F[a][:,j])
                if (z[q]>0).sum()<8 or (z[q]==0).sum()<8:continue
                C[f'{a}|{k}|{m}']=d.rank_group_ci(F[a][:,j],z,G)
    return o,C

def probe(X,y,G,w,F,names,H,prior):
    lanes=['rdkit','polymer','chain','structure','FTIR_outside','motifs']
    models=[(k,l) for k in lanes for l in ('linear','RBF')]+[(k,'pca8') for k in ['chain','polymer','structure']]
    P={k:[] for k in models}; axis={k:[] for k in ['RDKit','Pretrained','Chain','Full_FTIR']}
    # Withhold all three physical windows, their baseline reference regions, and
    # the wider carbonyl parent window. Otherwise shoulders leak the target.
    mask=~np.logical_or.reduce([(w>=lo-28)&(w<=hi+28) for lo,hi in BANDS.values()])
    Tgt=np.hstack(list(F.values()))
    for seed in d.ct.FRESH:
        R={k:np.full(Tgt.shape,np.nan) for k in models};A={k:np.zeros(len(y)) for k in axis}
        for t,v in d.b.split(G,5,seed):
            V=d.cached_views(X,t,v)
            V['FTIR_outside']=d.b.transform(X['full'][:,mask],t,v)[:2]
            V['motifs']=d.b.transform(H,t,v)[:2]
            for k,l in models:
                a,b=V[k]
                if l=='pca8':a,b=d.top_pcs(a,b)
                K,J=d.b.kernel(a,b,1 if l=='RBF' else 'linear')
                for j in range(Tgt.shape[1]):
                    a=np.flatnonzero(np.isfinite(Tgt[t,j]))
                    if len(a)<8:continue
                    R[k,l][v,j]=d.fit(K[np.ix_(a,a)],J[:,a],Tgt[t[a],j],.55)
            O,Kc=V['motifs']
            A0,J0=d.b.kernel(O,Kc,'linear')
            target=(y-prior)[t]
            oof,_=d.fit_held_training_groups(A0,J0,target,.55,G[t])
            for k,tag,m in [('RDKit','rdkit','linear'),('Pretrained','polymer','linear'),('Chain','chain',1),('Full_FTIR','full','linear')]:
                E,W=d.linear_basis(*V[tag],O,Kc)
                K,J=d.b.kernel(E,W,m)
                A[k][v]=d.fit(K,J,target-oof,.55)
        for k in P:P[k].append(R[k])
        for k in axis:axis[k].append(A[k])
    Q={}
    for i,a in enumerate(F):
        for j,k in enumerate(FEATURES):
            p=i*len(FEATURES)+j
            Y=Tgt[:,p]
            if np.isfinite(Y).sum()<25:continue
            box={}
            for key,vals in P.items():
                E=np.stack(vals)[:,:,p]
                if not np.isfinite(E[:,np.isfinite(Y)]).all():continue
                box['__'.join(key)]=d.q2(Y,E,G)
            Q[a+'|'+k]=box
    # Conditional property-axis associations: remove motif effects from the
    # spectral endpoint using training-only ridge before computing rank.
    picked=[('1120','positive_area'),('1120','baseline_slope'),('1120','imbalance'),
            ('1740','signed_area'),('1740','baseline_slope'),('parent_CO','positive_area'),
            ('3200','raw_level'),('3200','positive_area'),('3200','rms_width'),('3200','baseline_slope')]
    rr={key:[] for key in picked}
    for seed in d.ct.FRESH:
        R={k:np.full(len(y),np.nan) for k in picked}
        for t,v in d.b.split(G,5,seed):
            A,B=d.b.transform(H,t,v)[:2];K,J=d.b.kernel(A,B,'linear')
            for k in picked:
                a,b=k;Y=F[a][:,FEATURES.index(b)]
                yes=np.flatnonzero(np.isfinite(Y[t]))
                if len(yes)>8:R[k][v]=Y[v]-d.fit(K[np.ix_(yes,yes)],J[:,yes],Y[t[yes]],.55)
        for k in picked:rr[k].append(R[k])
    C={key:{'|'.join(k):d.rank_group_ci(np.mean(z,axis=0),np.mean(v,axis=0),G) for k,v in rr.items()} for key,z in axis.items()}
    return Q,C

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','external','out']:p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();d.RDLogger.DisableLog('rdApp.*')
    assert d.pe.sha(a.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    with d.threadpool_limits(1):
        X,y,g,ids,w,names,F,S,diag=data(a.source);C,_=d.neighborhood(g)
        M,H=d.motif_density(g)
        prior,_=d.tp.train_prior(d.ct.get_ext(a.external),g)
        chem,focus=rank_motif_panel(M,F,C)
        out={'chemistry_exploratory':chem,'chemistry_focus':focus,'qc':diag,
             'counts_motif':{k:int((q>0).sum()) for k,q in M.items()}}
        for k,G in [('canonical',g),('chemical',C)]:
            Q,R=probe(X,y,G,w,F,names,H,prior)
            out[k]={'recovery':Q,'conditional_CO2_axes':R}
            d.dump(a.out,out)

if __name__=='__main__':main()
