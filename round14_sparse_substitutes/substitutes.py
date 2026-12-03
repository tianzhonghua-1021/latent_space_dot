"""Two-descriptor recipes with measured-window removal and nested Bath validation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from scipy.linalg import eigh
from scipy.signal import savgol_filter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'round13_bath_case_study'))
from fine_features import (d,raw_spectra,aggregate,FEATURES,feature_matrix,strip)
from rdkit import Chem

BANDS={'1120':(1120,1200),'1740':(1740,1800),'3200':(3200,3400)}
# All features below use a local grid: nominal range plus +/- 26 shoulder and
# two grid steps (~11.3 cm^-1) for Savitzky-Golay. None may touch any target.
EXT=[(650,770),(780,900),(905,1030),(1020,1075),(1250,1320),(1330,1450),
     (1470,1540),(1550,1640),(1860,1990),(2050,2200),(2260,2400),
     (2500,2750),(2800,2980),(3010,3135),(3460,3590),(3610,3800)]
EXT_FEAT=['raw_level','positive_area','peak_height','signed_area','baseline_slope']
IN_FEAT=EXT_FEAT+['rms_width','centroid','imbalance','edge_fraction']
MAP_PEN=.14
PROP_ALPHA=np.array([.02,.07,.25,.8,2.5])
PROP_RESID=np.array([0.,.5,1.])
NB=.02

def get_spectral(src,guard_reference=False):
    X,y,g,ids,w,names,audit=d.load(src)
    S,row,_,n,ra=raw_spectra(src,X,y,g,ids,w)
    pos=[FEATURES.index(k) for k in EXT_FEAT]; ipos=[FEATURES.index(k) for k in IN_FEAT]
    keep=[];nl=[]
    for a,b in EXT:
        reach=26+2*np.max(np.diff(w))
        assert all(b+reach < lo or a-reach > hi for lo,hi in BANDS.values()),(a,b,reach)
        if guard_reference and not all(b+reach<lo-39 or a-reach>hi+39 for lo,hi in BANDS.values()):continue
        D,_=aggregate(feature_matrix(S,w,a,b),row,n)
        keep.append(D[:,pos])
        nl.extend(f'{a}-{b}:{k}' for k in EXT_FEAT)
    E=np.hstack(keep)
    I={};Y={}
    for k,(a,b) in BANDS.items():
        D,_=aggregate(feature_matrix(S,w,a,b),row,n)
        I[k]=D[:,ipos]
        grid,_,base,_=strip(w,savgol_filter(X['full'],5,2,axis=1),a,b)
        sel=(w>=a)&(w<=b)
        R=X['full'][:,sel]
        # Profile reconstruction assessed separately in absorbance and after
        # subtraction of fixed flank-derived baseline. Both target blocks see
        # those wavelengths only as labels, not as proxy features.
        clean=savgol_filter(X['full'],5,2,axis=1)[:,sel]-base
        assert len(grid)==R.shape[1]
        Y[k]={'raw':R,'centered_profile':clean,'positive_area':D[:,[FEATURES.index('positive_area')]]}
        assert all(np.isfinite(P).all() for P in Y[k].values())
    M,H=d.motif_density(g)
    names_desc=[f'RDKit:{a}' for a in names['rdkit']]
    Sdesc=[X['rdkit']]+[H]
    names_desc.extend(f'Motif:{k}/heavy_atoms' for k in M)
    # Explicit Chain descriptors with adequate coverage chosen without Y or FTIR.
    eligible=[i for i,k in enumerate(names['chain']) if k.startswith('N3_') and
          any(s in k.lower() for s in ['contact','rg','end_to_end','anisotropy','span','surface','betti','compact'])]
    eligible=eligible[:18]
    if eligible:
        Sdesc.append(X['chain'][:,eligible])
        names_desc.extend('Chain:'+names['chain'][i] for i in eligible)
    return X,y,g,ids,w,names,E,nl,I,Y,np.hstack(Sdesc),names_desc,ra

def transform(A,t,v):
    train=A[t]
    # Keep accumulator width fixed; feature eligibility checked independently.
    valid=np.isfinite(train).mean(0)>=.65
    q=np.full(A.shape[1],0.)
    if valid.any():q[valid]=np.nanmedian(train[:,valid],axis=0)
    T=np.where(np.isfinite(train),train,q)
    V=np.where(np.isfinite(A[v]),A[v],q)
    center=T.mean(0)
    std=T.std(0)
    valid=valid&(std>=1e-10)
    scale=np.maximum(std,1e-10)
    T=np.clip((T-center)/scale,-5.5,5.5);V=np.clip((V-center)/scale,-5.5,5.5)
    mu=T.mean(0);T=(T-mu)*valid;V=(V-mu)*valid
    return T,V,valid

def regression_errors(F,S,Y,t,v):
    T,U,fv=transform(F,t,v);C,V,sv=transform(S,t,v)
    # Fit an equal-weight loss on the raw shape, baseline-corrected shape, and
    # positive band area. Equal block weighting uses training-only scaling.
    target=[]
    for Z in Y.values():
        scale=np.maximum(np.mean(np.var(Z[t],axis=0))*Z.shape[1],1e-8)
        target.append((Z-Z[t].mean(0))/np.sqrt(scale))
    Y=np.hstack(target)
    n=len(t);m=len(v)
    a=(T*T).sum(0)/n+MAP_PEN; b=(C*C).sum(0)/n+MAP_PEN; h=(T.T@C)/n
    u=(T.T@Y[t])/n; z=(C.T@Y[t])/n
    D=a[:,None]*b[None,:]-h*h
    l=(b[None,:,None]*u[:,None,:]-h[:,:,None]*z[None,:,:])/D[:,:,None]
    r=(a[:,None,None]*z[None,:,:]-h[:,:,None]*u[:,None,:])/D[:,:,None]
    p=(U.T@Y[v])/m; q=(V.T@Y[v])/m
    # SSE expansion with two test features; no per-pair train or test Python loop.
    e0=np.square(Y[v]).sum()/m
    errs=e0-2*np.einsum('ijk,ik->ij',l,p)-2*np.einsum('ijk,jk->ij',r,q)
    errs+=np.square(l).sum(2)*np.square(U).mean(0)[:,None]+np.square(r).sum(2)*np.square(V).mean(0)[None,:]
    errs+=2*np.einsum('ijk,ijk->ij',l,r)*(U.T@V)/m
    fu=u/a[:,None]; svv=z/b[:,None]
    ef=e0-2*np.einsum('ij,ij->i',fu,p)+(fu*fu).sum(1)*np.square(U).mean(0)
    es=e0-2*np.einsum('ij,ij->i',svv,q)+(svv*svv).sum(1)*np.square(V).mean(0)
    return errs,ef,es,fv,sv

def choose(F,S,Y,G,t,seed):
    e=[];l=[];r=[];p=[];q=[]
    # Selection never sees the outer-held rows, and never sees CO2.
    for a,b in d.b.split(G[t],3,seed):
        A,B,C,D,E=regression_errors(F,S,Y,t[a],t[b])
        e.append(A);l.append(B);r.append(C);p.append(D);q.append(E)
    a=np.mean(e,axis=0); l=np.mean(l,axis=0);r=np.mean(r,axis=0)
    fi=np.all(p,axis=0);si=np.all(q,axis=0)
    a[~(fi[:,None]&si[None,:])]=np.inf
    l[~fi]=np.inf;r[~si]=np.inf
    if not np.isfinite(a).any():raise ValueError('No pair with enough fold coverage')
    b,c=np.unravel_index(a.argmin(),a.shape)
    return int(b),int(c),int(l.argmin()),int(r.argmin())

def get_pair(Z1,Z2,A,c,t,v,G,need_draw=False):
    T,V,_=transform(np.column_stack([Z1,Z2]),t,v)
    K=T@T.T;J=V@T.T;pen=MAP_PEN*len(t)
    R={}
    for k,U in A.items():
        Z,W=d.fit_held_training_groups(K,J,U[t],pen,G[t])
        R[k]=(Z,W)
    return R

def row_data(C):
    X,y,g,ids,w,names,E,nl,I,Y,S,sl,audit=C
    return dict(X=X,y=y,g=g,ids=ids,w=w,names=names,E=E,nl=nl,I=I,Y=Y,S=S,sl=sl,audit=audit)

def fold_codes(Z,G,t,v,s):
    E=Z['E'];S=Z['S'];I=Z['I'];Y=Z['Y']; recipes={};R={}
    a0=np.zeros(len(E))
    for b in BANDS:
        # Fine+one named low-dimensional structure quantity, constrained to verified
        # RDKit or RDKit-computed explicit motifs (plus Chain as a separate control).
        k0=sum(not z.startswith('Chain:') for z in Z['sl'])
        F0,S0=E,S[:,:k0]
        p,q,a,c=choose(F0,S0,Y[b],G,t,s)
        r,j,u,o=choose(I[b],S0,Y[b],G,t,s)
        mn,sn,_,ss=choose(F0,S,Y[b],G,t,s)
        arrays={'exterior_pair':(E[:,p],S0[:,q]),'interior_pair':(I[b][:,r],S0[:,j]),
                'exterior_fine_only':(E[:,a],a0),'named_structure_only':(S0[:,c],a0),
                'expanded_pair':(E[:,mn],S[:,sn])}
        recipes[b]={'exterior_pair':[Z['nl'][p],Z['sl'][q]],
                    'interior_pair':[b+':'+IN_FEAT[r],Z['sl'][j]],
                    'exterior_fine_only':[Z['nl'][a]],'named_structure_only':[Z['sl'][c]],
                    'expanded_pair':[Z['nl'][mn],Z['sl'][sn]]}
        R[b]={k:get_pair(*qq,Y[b],None,t,v,G) for k,qq in arrays.items()}
    return R,recipes

def output_arms(Z,R,G,t,v,prior):
    w=Z['w'];X=Z['X'];y=Z['y']
    use=~np.logical_or.reduce([(w>=a-28)&(w<=c+28) for a,c in BANDS.values()])
    U,V,_=transform(X['full'][:,use],t,v)
    W,J=d.b.kernel(U,V,'linear')
    C,S,_=d.b.transform(X['chain'],t,v,mincov=.55)
    M,H=d.b.kernel(C,S,1)
    C,S,_=d.b.transform(X['rdkit'],t,v)
    N,L=d.b.kernel(C,S,'linear')
    # Common guarded outside+Chain+RDKit model; equal normalized weight for
    # a measured window and each proposed substitute. Not the full R11.
    base=(W+.15*M+.10*N,J+.15*H+.10*L)
    def same(T,V):return d.b.kernel(T-T.mean(0),V-T.mean(0),'linear')
    def win(k,arm):
        if arm=='real':return same(*transform(Z['Y'][k]['raw'],t,v)[:2])
        T,V=R[k][arm]['raw']; sd=np.maximum(T.std(0),1e-7)
        return same(T/sd,V/sd)
    arms={'all_removed':{},'all_measured':{a:'real' for a in BANDS}}
    for a in ('exterior_pair','interior_pair','exterior_fine_only','named_structure_only','expanded_pair'):
        arms['all_'+a]={b:a for b in BANDS}
    for b in BANDS:
        drop={a:'real' for a in BANDS if a!=b}
        arms['drop_'+b]=drop
        for a in ('exterior_pair','interior_pair','exterior_fine_only','named_structure_only','expanded_pair'):
            arms[b+'_'+a]={**drop,b:a}
    out={}
    for h,S in arms.items():
        A,J=(x.copy() for x in base)
        for k,key in S.items():
            M,L=win(k,key); A+=.30*M;J+=.30*L
        norm=1.25+.30*len(S);A/=norm;J/=norm
        E,U=eigh(A,check_finite=False)
        D=1/(np.maximum(E,0)[:,None]+PROP_ALPHA)
        H=J@U
        def smooth(x):return ((H*(U.T@(x-x.mean()))[None,:])@D).T+x.mean()
        a=smooth(y[t]);r=prior[v]-smooth(prior[t])
        out[h]=(a[:,None,:]+PROP_RESID[None,:,None]*r[:,None,:]).reshape(-1,len(v))
    return out

def corr_support(Z,t,v):
    w=Z['w']; mask=~np.logical_or.reduce([(w>=a-28)&(w<=b+28) for a,b in BANDS.values()])
    A=Z['X']['full'][t][:,mask]; B=Z['X']['full'][v][:,mask]
    def norm(A):
        H=A-A.mean(1,keepdims=True);return H/np.maximum(np.linalg.norm(H,axis=1,keepdims=True),1e-10)
    return np.max(norm(B)@norm(A).T,axis=1)

def run(Z,G,prior,seeds,fixed=None):
    y=Z['y']; F={};S={};counts={b:{} for b in BANDS};ap=[]
    # Prespecified follow-up recipes can be carried into an alternate split
    # without using the alternate folds to pick the recipes.
    for seed in seeds:
        detail={b:{} for b in BANDS}; o={};support=np.zeros(len(y))
        for j,(t,v) in enumerate(d.b.split(G,5,seed)):
            s=seed+37*(j+1); Q={}
            for a,b in d.b.split(G[t],3,s+1009):
                R,_=fold_codes_fixed(Z,G,t[a],t[b],s,fixed)
                X=output_arms(Z,R,G,t[a],t[b],prior)
                for k,V in X.items():Q.setdefault(k,np.zeros((len(V),len(t))))[:,b]=V
            R,q=fold_codes_fixed(Z,G,t,v,s,fixed)
            X=output_arms(Z,R,G,t,v,prior)
            support[v]=corr_support(Z,t,v)
            for k,P in X.items():o.setdefault(k,np.zeros(len(y)))[v]=P[np.square(Q[k]-y[t]).mean(1).argmin()]
            for b,R0 in R.items():
                for k,dd in R0.items():
                    enc=' + '.join(q[b][k])
                    counts[b].setdefault(k,Counter()).update([enc])
                    D=detail[b].setdefault(k,{})
                    for z,(_,P) in dd.items():D.setdefault(z,np.zeros_like(Z['Y'][b][z]))[v]=P
        for k,P in o.items():F.setdefault(k,[]).append(P)
        for b,dd in detail.items():
            for k,R in dd.items():
                D=S.setdefault(b,{}).setdefault(k,{})
                for z,P in R.items():D.setdefault(z,[]).append(P)
        ap.append(support)
        print(seed,{k:round(d.b.r2(y,P),5) for k,P in o.items() if k in
                       ('all_removed','all_measured','all_exterior_pair','all_interior_pair')},flush=True)
    return {k:np.stack(P) for k,P in F.items()},S,counts,np.mean(ap,axis=0)

def fold_codes_fixed(Z,G,t,v,s,recipe):
    R,q=fold_codes(Z,G,t,v,s)
    if recipe is None:return R,q
    for b,roles in recipe.items():
        for arm,values in roles.items():
            if '+' not in values:continue
            U,V=values.split(' + ')
            if arm=='interior_pair':
                x=Z['I'][b][:,IN_FEAT.index(U.split(':',1)[-1])]
            else:x=Z['E'][:,Z['nl'].index(U)]
            y=Z['S'][:,Z['sl'].index(V)]
            R[b][arm]=get_pair(x,y,Z['Y'][b],None,t,v,G);q[b][arm]=[U,V]
    return R,q

def score_spectral(Z,S,G,counts):
    out={}
    def metrics(P,A):
        # Cluster-weight bootstrap from fixed fold-out residuals. Equal item
        # weight and pooled wavelength SSE; no member-level pseudo-replication.
        A=np.asarray(A); P=np.stack(P)
        unique,ix=np.unique(G,return_inverse=True)
        E=((P-A)**2).mean((0,2)); v=np.mean(np.var(A,axis=0))
        W=np.random.default_rng(9241).multinomial(len(unique),np.ones(len(unique))/len(unique),size=1500)
        n=W@np.bincount(ix)
        T=(W@np.bincount(ix,weights=np.mean(A*A,axis=1)))/n
        M=(W@np.stack([np.bincount(ix,weights=x) for x in A.T],axis=1))/n[:,None]
        q=T-np.mean(M*M,axis=1)
        err=(W@np.bincount(ix,weights=E))/n
        a=1-err[q>1e-12]/q[q>1e-12]
        own=[d.spearmanr(x,y).statistic for x,y in zip(A.T,P.mean(0).T) if np.ptp(x)>0 and np.ptp(y)>0]
        return {'R2':1-E.mean()/max(v,1e-12),'CI90':np.quantile(a,[.05,.95]),
                'median_channel_spearman':float(np.median(own)) if own else None}
    for b,M in S.items():
        out[b]={}
        for k,A in M.items():
            out[b][k]={'endpoints':{key:metrics(P,Z['Y'][b][key]) for key,P in A.items()},
                       'recipe_counts':dict(counts[b][k].most_common())}
    return out

def collect(Z,P,S,count,support,G):
    y=Z['y']
    D={'vs_all_measured':d.compare({'all_measured':P['all_measured'],**{k:v for k,v in P.items() if k!='all_measured'}},y,G),
       'vs_all_removed':d.compare({'all_removed':P['all_removed'],'all_measured':P['all_measured'],
                             **{k:v for k,v in P.items() if k.startswith('all_') and k not in ('all_removed','all_measured')}},y,G),
       'spectral':score_spectral(Z,S,G,count),'matched_single_removal':{}}
    for b in BANDS:
        D['matched_single_removal'][b]=d.compare({'drop_'+b:P['drop_'+b],'all_measured':P['all_measured'],
                                             **{k:v for k,v in P.items() if k.startswith(b+'_')}},y,G)
    i=np.argsort(support);n=len(i)//3
    D['AD']={k:{'n':len(ix),'training_cosine_range':[support[ix].min(),support[ix].max()],
                'MAE':{a:np.abs(p[:,ix]-y[ix]).mean() for a,p in P.items() if a.startswith('all_')}}
                 for k,ix in [('lowest_third',i[:n]),('highest_third',i[-n:])]}
    return D

def main():
    c=argparse.ArgumentParser(description=__doc__)
    for k in ['source','external','out']:c.add_argument('--'+k,type=Path,required=True)
    c.add_argument('--alternate-from',type=Path)
    c.add_argument('--guard-reference',action='store_true',help='Disallow exterior feature support from overlapping target baseline reference regions too.')
    a=c.parse_args(); d.RDLogger.DisableLog('rdApp.*')
    assert d.pe.sha(a.external)==d.pe.BASELINE['yang_structures_morgan_lt_0.70.csv'][1]
    if a.guard_reference and a.alternate_from:raise ValueError('Keep alternate recipes and reference guard tests separate')
    alt=json.loads(a.alternate_from.read_text()) if a.alternate_from else None
    with d.threadpool_limits(1):
        Z=row_data(get_spectral(a.source,a.guard_reference))
        g=Z['g'];cg,_=d.neighborhood(g);prior,_=d.tp.train_prior(d.ct.get_ext(a.external),g)
        seeds=d.ct.FRESH if not alt else [int.from_bytes(hashlib.sha256(f"r11-fixed-fold-sensitivity-{i}".encode()).digest()[:4],"big") for i in range(5)]
        fixed=None if alt is None else {b:{arm:max(row['recipe_counts'],key=row['recipe_counts'].get)
                for arm,row in data.items() if arm in ['exterior_pair','interior_pair','expanded_pair']}
                for b,data in alt['chemical']['spectral'].items()}
        out={'bands':BANDS,'exterior_feature_windows':EXT,'exterior_feature_names':Z['nl'],
             'structure_names':Z['sl'],'cohort':{'items':len(g),'spectra':Z['audit']['n_spectra'],
             'canonical_groups':len(set(g)),'chemistry_clusters':len(set(cg))},'margin_R2':NB,'guard_reference_supported_margin_cm1':39 if a.guard_reference else 0,'seeds':seeds,'frozen_recipes':fixed}
        for k,G in [('canonical',g),('chemical',cg)]:
            P,F,C,t=run(Z,G,prior,seeds,fixed)
            out[k]=collect(Z,P,F,C,t,G)
            d.dump(a.out,out)

if __name__=='__main__':main()
