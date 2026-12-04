"""Crossed representation/readout, grouped learning curves and residual diagnostics."""
from collections import Counter, defaultdict
from pathlib import Path
from _atlas_core.runner import reference_path
import argparse,importlib.util,json
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from rdkit import Chem,DataStructs

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('atlas03', HERE.parent/'03_feature_backmapping'/'experiment.py')
u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
q,a,d,b,wf=u.q,u.a,u.d,u.b,u.q.wf
REPS=('axes5','axes15','axes40','pca40','full')
READ=('linear','addRBF','jointRBF','addQuad','jointQuad')
A,S=wf.A,wf.S
WEIGHTS=np.array([1.14,.14,.1,.1,.15]);WS=WEIGHTS.sum()
FRACS=(.4,.6,.8,1.)
FAM=('full','rawFine','triChain','rawFine_triChain')
LEARN=('linear','addRBF')
PRIMARY=[
 ('Collapse 5 to 1: keep 5','axes5|linear','atlas02'),
 ('Full vs 5 linear','full|linear','axes5|linear'),
 ('40 vs 5 linear','axes40|linear','axes5|linear'),
 ('40 vs 5 additive RBF','axes40|addRBF','axes5|addRBF'),
 ('40 PCA vs supervised','pca40|linear','axes40|linear'),
 ('Full additive RBF vs linear','full|addRBF','full|linear'),
 ('Full joint vs additive RBF','full|jointRBF','full|addRBF'),
 ('Full joint vs additive degree-2','full|jointQuad','full|addQuad'),
 ('Inner-selected vs R11','nested','R11'),
 ('R11 triangle vs original','R11_tri','R11'),
]
DESCRIPTOR=[(f'{f} {m}',f'{f}|{m}',f'full|{m}') for f in FAM[1:] for m in ('linear','addRBF')]

def norm(T,V,w):
    return a.scale(*a.normalize(T,V),w)

def geometry(X,y,G,w,names,t,v,p,compact=True,desc=True):
    z,W,sel=b.transform(X['full'],t,v);w0=w[sel]
    weights=np.sqrt(np.where((1120<=w0)&(w0<=1200),8.,np.where((3200<=w0)&(w0<=3400),4.,1.)))
    tr,te=d.fit_held_training_groups(*b.kernel(z,W,'linear'),(y-p)[t],.50,G[t])
    Fs=a.join([norm(z*weights,W*weights,1),norm(tr[:,None],te[:,None],.14)])
    F,J,_=b.transform(X['fine'],t,v,mincov=.55)
    Ft=norm(*d.top_pcs(F,J,8,tail=True),.14)
    bs=[Fs,Ft]
    for k in ('rdkit','polymer'):
        T,V,_=b.transform(X[k],t,v,mincov=.75);bs.append(norm(T,V,.10))
    C,D,s=b.transform(X['chain'],t,v,mincov=.75)
    L=np.array(names['chain'])[s];sel=np.array([n.startswith(('N3_','N5_')) for n in L])
    C,D,L=C[:,sel],D[:,sel],L[sel]
    bs.append(a.scale(*a.coordinates(*b.kernel(C,D,1)),.15))
    out={'full':bs}
    if desc:
        f=norm(F,J,.14)
        trsel=np.array(['Contact triangles' in u.tags('Chain',n) for n in L])
        ch=a.scale(*a.coordinates(*b.kernel(C[:,trsel],D[:,trsel],1)),.15)
        out.update(rawFine=[bs[0],f,*bs[2:]],triChain=[*bs[:4],ch],rawFine_triChain=[bs[0],f,*bs[2:4],ch])
    if compact:
        s=defaultdict(list)
        for T,V in bs:
            E=a.pls_axes(T,(y-p)[t],8,shrink=.12)
            for n in (1,3,8):s[f'axes{n*5}'].append((T@E[:,:n],V@E[:,:n]))
            s['pca40'].append(d.top_pcs(T,V,8))
        out.update(s)
    return out

def center(K,J):
    m=K.mean(0);g=m.mean()
    return K-K.mean(1)[:,None]-m[None,:]+g,J-J.mean(1)[:,None]-m[None,:]+g

def distances(T,V):
    D=cdist(T,T,'sqeuclidean')
    return D,cdist(V,T,'sqeuclidean')
def median(D):
    r=D[np.triu_indices(len(D),1)];r=r[r>1e-12]
    return np.median(r) if len(r) else 1.

def kernels(parts, methods, gammas=(.35,1.,2.8)):
    T,V=a.join(parts)
    ba=lambda t,v:(t@t.T,v@t.T)
    K,J=ba(T,V)
    if 'linear' in methods:yield 'linear',(K/WS,J/WS)
    if 'addQuad' in methods:
        ds=[center(*[(1+l/w)**2 for l in ba(t,v)]) for (t,v),w in zip(parts,WEIGHTS)]
        c=[sum(w*z for w,z in zip(WEIGHTS,k))/WS for k in zip(*ds)]
        scale=max(np.trace(c[0])/len(K),1e-12)
        yield 'addQuad',tuple(z/scale for z in c)
    if 'jointQuad' in methods:
        c=center((1+K/WS)**2,(1+J/WS)**2)
        z=max(np.trace(c[0])/len(K),1e-12)
        yield 'jointQuad',tuple(r/z for r in c)
    if 'addRBF' in methods:
        ds=[]
        for t,v in parts:
            e,f=distances(t,v);md=median(e);ds.append((e/md,f/md))
        for gam in gammas:
            Ks=[]
            for e,f in ds:
                k,j=center(np.exp(-gam*e),np.exp(-gam*f));z=max(np.trace(k)/len(k),1e-12)
                Ks.append((k/z,j/z))
            yield 'addRBF',tuple(sum(w*z for w,z in zip(WEIGHTS,k))/WS for k in zip(*Ks))
    if 'jointRBF' in methods:
        e,f=distances(T,V);md=median(e)
        for gam in gammas:
            k,j=center(np.exp(-gam*e/md),np.exp(-gam*f/md));z=max(np.trace(k)/len(k),1e-12)
            yield 'jointRBF',(k/z,j/z)

def predict(K,J,y,p,v,al=A,scale=S,evaluate_fit=False):
    D,U=eigh((K+K.T)*.5,check_finite=False)
    inv=1/(np.maximum(D,0)[:,None]+np.asarray(al))
    C=J@U
    def calc(C):
        sm=lambda z:((C*(U.T@(z-z.mean()))[None,:])@inv).T+z.mean()
        return (sm(y)[:,None,:]+np.asarray(scale)[None,:,None]*(v[None,:]-sm(p))[:,None,:]).reshape(-1,len(v))
    z=calc(C)
    if not evaluate_fit:return z
    # Compute individual-fit error on fixed training data only.
    C=K@U;v=p
    return z,calc(C)

def r11_paths(X,y,G,w,names,t,v,mods,p,s):
    f=q.f; old=b.batch;prev=wf.PRESETS;base=f.restore(old,p,G)
    def addon(X,y,t,v,w,names):
        P=base(X,y,t,v,w,names)
        C,D,j=b.transform(X['chain'],t,v,mincov=.75)
        labels=np.array(names['chain'])[j]
        select=np.array([k.startswith(('N3_','N5_')) and 'Contact triangles' in u.tags('Chain',k) for k in labels])
        P['triangles35']=b.kernel(C[:,select],D[:,select],1)
        return P
    try:
        b.batch=addon
        oldspec=f.SET['axis_plus_tail']
        wf.PRESETS=d.OLD|{'axis_plus_tail':oldspec,
            'r11_triangles':[(('triangles35' if k=='chain35' else k),w) for k,w in oldspec]}
        return wf.paths(X,y,G,w,names,t,v,mods,p,s)
    finally:b.batch=old;wf.PRESETS=prev

def grid(X,y,G,w,names,t,v,p,fit=False):
    B=geometry(X,y,G,w,names,t,v,p)
    lr0=a.join(B['axes5'])
    Z,V,_=q.scalar_axis(*lr0,(y-p)[t],np.arange(5))
    results={'atlas02':q.regress(Z,V,y[t],p[t],p[v])}
    train={'atlas02':q.regress(Z,Z,y[t],p[t],p[t])} if fit else {}
    for n,parts in B.items():
        methods=READ if n in REPS else LEARN
        V=defaultdict(list); T=defaultdict(list)
        for key,(k,j) in kernels(parts,methods):
            z=predict(k,j,y[t],p[t],p[v],evaluate_fit=fit)
            if fit:
                te,tr=z;V[key].append(te);T[key].append(tr)
            else:V[key].append(z)
        for key,l in V.items():
            results[n+'|'+key]=np.vstack(l)
            if fit:train[n+'|'+key]=np.vstack(T[key])
    info={n:{'dimensions':sum(t.shape[1] for t,v in B[n]),'relative_trace':np.mean(sum(np.square(t).sum(1) for t,v in B[n]))/WS} for n in REPS}
    return results,train,info

def learning(X,y,G,w,names,t,v,p,seed):
    pred={};counts={}
    allg=np.unique(G[t])
    for j in range(2):
        perm=np.random.default_rng(seed+j*4957).permutation(allg)
        subs=[]
        for fraction in FRACS:
            n=int(np.ceil(fraction*len(perm))); sub=t[np.isin(G[t],perm[:n])]
            assert not set(G[sub])&set(G[v]);assert set(subs).issubset(set(sub));subs=sub
            label=f'{fraction:.1f}'
            counts[label,j]=[len(sub),n]
            if fraction==1 and j:
                for m in LEARN:pred[m,label,j]=pred[m,label,0]
                continue
            B=geometry(X,y,G,w,names,sub,v,p,compact=False,desc=False)['full']
            for m,(K,J) in kernels(B,LEARN,gammas=(1.,)):
                pred[m,label,j]=predict(K,J,y[sub],p[sub],p[v],al=[.12],scale=[.75])[0]
    return pred,counts

def pool(I,Z,ind,N):
    for k,v in Z.items():I.setdefault(k,np.zeros((len(v),N)))[:,ind]=v

def run(X,y,G,w,names,p,mods,ref,D):
    predictions=defaultdict(list); L=defaultdict(list); N=defaultdict(list); Dmat=[];gaps=defaultdict(list)
    geom=[]; decisions=Counter()
    for si,seed in enumerate(ref['seeds']):
        held=defaultdict(lambda:np.full(len(y),np.nan));learn=defaultdict(lambda:np.full(len(y),np.nan))
        di=np.full(len(y),np.nan)
        for j,(t,v) in enumerate(b.split(G,5,seed)):
            s=seed+37*(j+1); I={}; IR={}; di[v]=D[np.ix_(v,t)].min(1)
            for i,k in b.split(G[t],3,s+1009):
                J,_,_=grid(X,y,G,w,names,t[i],t[k],p)
                pool(I,J,k,len(t));pool(IR,r11_paths(X,y,G,w,names,t[i],t[k],mods,p,s),k,len(t))
            Q,T,info=grid(X,y,G,w,names,t,v,p,fit=True);geom.append(info)
            choices={}
            for k in Q:
                loss=np.mean(np.square(I[k]-y[t]),axis=1); l=int(np.argmin(loss));choices[k]=(l,float(loss[l]))
                held[k][v]=Q[k][l]
                gaps[k].append([np.mean(np.square(T[k][l]-y[t])),loss[l],np.mean(np.square(Q[k][l]-y[v]))])
            k=min(choices,key=lambda k:choices[k][1]); decisions[k]+=1; z,l=choices[k]
            held['nested'][v]=Q[k][z]
            gaps['nested'].append([np.mean(np.square(T[k][z]-y[t])),l,np.mean(np.square(Q[k][z]-y[v]))])
            V=r11_paths(X,y,G,w,names,t,v,mods,p,s)
            held['R11'][v],_=q.stacking(IR,V,y[t],'axis_plus_tail',j)
            held['R11_tri'][v],_=q.stacking(IR,V,y[t],'r11_triangles',j)
            P,C=learning(X,y,G,w,names,t,v,p,s)
            for k,z in P.items():learn[k][v]=z
            for k,c in C.items():N[k[0]].append(c)
        for k,P in held.items():
            assert np.isfinite(P).all(),k;predictions[k].append(P)
        for k,P in learn.items():
            assert np.isfinite(P).all(),k;L[k].append(P)
        Dmat.append(di)
        for new,old in [('atlas02','refit_31'),('R11','r11')]:
            # Portable archived replay: tolerate small BLAS / optimizer rounding.
            if 'metrics' not in ref:continue
            assert abs(b.r2(y,held[new])-ref['metrics'][old]['seed_R2'][si])<1e-6,(new,seed)
        print(seed,{k:round(b.r2(y,held[k]),4) for k in ['atlas02','R11','R11_tri','nested','full|linear','full|addRBF']},flush=True)
    return predictions,L,N,np.array(Dmat),gaps,geom,decisions

def aggregate(runout,y,G,canon):
    PP,L,N,dist,gaps,geom,decisions=runout
    P={k:np.array(v) for k,v in PP.items()}
    err={k:np.square(v-y).mean(0) for k,v in P.items()}
    abs_e={k:np.abs(v-y).mean(0) for k,v in P.items()}
    for m in LEARN:
        for f in FRACS:
            label=f'{f:.1f}';M=np.concatenate([L[m,label,j] for j in range(2)],axis=0)
            key=m+'|'+label
            err[key]=np.square(M-y).mean(0);abs_e[key]=np.abs(M-y).mean(0)
    _,ix=np.unique(G,return_inverse=True); ng=len(set(ix))
    W=np.random.default_rng(889733).multinomial(ng,np.full(ng,1/ng),size=2000)
    c=lambda x:np.bincount(ix,weights=x,minlength=ng)
    bn=W@c(np.ones(len(y)));sst=np.maximum(W@c(y*y)-(W@c(y))**2/bn,1e-12)
    R={k:1-e.mean()/y.var() for k,e in err.items()};B={k:1-W@c(e)/sst for k,e in err.items()}
    metrics={k:{'R2':R[k],'CI95':np.quantile(B[k],[.025,.975]),'MAE':abs_e[k].mean(),
                'RMSE':np.sqrt(e.mean()),
                **({'seed_R2':1-np.square(P[k]-y).mean(1)/y.var()} if k in P else {})} for k,e in err.items()}
    def family(contrasts):
        C={};qa=[]
        for n,k,l in contrasts:
            p=R[k]-R[l]; un=B[k]-B[l]
            C[n]=dict(delta=p,CI95=np.quantile(un,[.025,.975]),compared=k,reference=l)
            qa.append(un-p)
        hi=np.quantile(np.max(np.abs(qa),axis=0),.95)
        for r in C.values():r['sim95']=[r['delta']-hi,r['delta']+hi]
        return C
    note={}
    sel=['R11','R11_tri','nested','atlas02','axes5|linear','full|linear','full|addRBF']
    rank=np.argsort(dist.mean(0),kind='stable')
    extreme=abs(y-np.median(y))>=np.quantile(abs(y-np.median(y)),.90)
    low=extreme&(y<np.median(y));high=extreme&~low
    qq=np.array_split(rank,4)
    C=[]
    for f in (.5,.6,.7,.8,.9,1):
        j=rank[:int(np.ceil(f*len(y)))]
        C.append(dict(coverage=len(j)/len(y),n=len(j),distance_threshold=dist[:,j].mean(0).max(),
                      R2={k:1-err[k][j].mean()/y[j].var() for k in sel},MAE={k:abs_e[k][j].mean() for k in sel}))
    for k in sel:
        g=c(err[k]);z=ix!=np.argmax(g)
        note[k]=dict(quartile_MAE=[abs_e[k][j].mean() for j in qq],quartile_RMSE=[np.sqrt(err[k][j].mean()) for j in qq],
                     extreme_SSE=err[k][extreme].sum()/err[k].sum(),worst_cluster_SSE=g.max()/g.sum(),
                     signed_bias_high=np.mean(P[k][:,high]-y[high]),signed_bias_low=np.mean(P[k][:,low]-y[low]),
                     posthoc_R2_without_worst_group=1-err[k][z].mean()/y[z].var(),
                     posthoc_R2_without_extreme=1-err[k][~extreme].mean()/y[~extreme].var())
    near,far=qq[0],qq[-1]
    count=lambda j:c(np.isin(np.arange(len(y)),j))
    def sum_on(e,j):return c(np.where(np.isin(np.arange(len(y)),j),e,0.))
    contrast=(W@sum_on(abs_e['R11'],far))/np.maximum(W@count(far),1)-(W@sum_on(abs_e['R11'],near))/np.maximum(W@count(near),1)
    central_near=near[~extreme[near]];central_far=far[~extreme[far]]
    central=(W@sum_on(abs_e['R11'],central_far))/np.maximum(W@count(central_far),1)-(W@sum_on(abs_e['R11'],central_near))/np.maximum(W@count(central_near),1)
    pp=[np.flatnonzero(canon==z) for z in np.unique(canon)];repeated=[j for j in pp if len(j)>1]
    rr=np.concatenate(repeated)
    contradiction={'repeat_groups':len(repeated),'items_in_repeat_groups':len(rr),
        'within_structure_range_min_median_max':np.quantile([np.ptp(y[j]) for j in repeated],[0,.5,1]),
        'median_within_structure_range':np.median([np.ptp(y[j]) for j in repeated]),
        'same_structure_oracle_sse_total':sum(np.sum(np.square(y[j]-y[j].mean())) for j in repeated),
        'same_structure_oracle_error_share_of_R11':sum(np.sum(np.square(y[j]-y[j].mean())) for j in repeated)/err['R11'].sum(),
        'R11_MAE_repeat_groups':abs_e['R11'][rr].mean(),'R11_MAE_other':abs_e['R11'][~np.isin(np.arange(len(y)),rr)].mean()}
    gap=np.sum(err['R11'])-.30*np.sum(np.square(y-y.mean()))
    learn={m:{f'{f:.1f}':{**metrics[m+f'|{f:.1f}'],'counts_mean':np.mean(N[f'{f:.1f}'],axis=0)} for f in FRACS} for m in LEARN}
    groups={'main':PRIMARY,'descriptors':DESCRIPTOR,'learning':[(f'{m} full vs {f:g}',m+'|1.0',m+f'|{f:.1f}') for m in LEARN for f in FRACS[:-1]]}
    return dict(metrics=metrics,contrasts={k:family(v) for k,v in groups.items()},
      geometry={k:{m:np.mean([a[k][m] for a in geom]) for m in geom[0][k]} for k in REPS},
      fit_gaps={k:np.sqrt(np.mean(v,axis=0)) for k,v in gaps.items()},inner_choices=dict(decisions),
      learning=learn,AD=dict(coverage=C,error=note,extreme_n=int(extreme.sum()),
           quartile_distance=[np.mean(dist[:,j]) for j in qq],
           R11_far_minus_near_MAE=abs_e['R11'][far].mean()-abs_e['R11'][near].mean(),
           R11_far_minus_near_MAE_CI95=np.quantile(contrast,[.025,.975]),
           R11_central_far_minus_near_MAE=abs_e['R11'][central_far].mean()-abs_e['R11'][central_near].mean(),
           R11_central_far_minus_near_MAE_CI95=np.quantile(central,[.025,.975]),
           central_near_far_n=[len(central_near),len(central_far)]),
      repeat_structure=contradiction,sse_budget=dict(R11=float(err['R11'].sum()),target_R2_0p70=float(err['R11'].sum()-gap),
           needed=gap,fraction_R11=gap/err['R11'].sum(),fraction_extremes_only=gap/err['R11'][extreme].sum(),
           fraction_other_only=gap/err['R11'][~extreme].sum()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--mode',choices=['strict','strict_alt','canonical'])
    p.add_argument('--smoke',action='store_true')
    arg=p.parse_args()
    X,y,g,ids,w,names,audit=d.load(arg.source)
    assert len(y)==124 and len(set(g))==116
    d.RDLogger.DisableLog('rdApp.*')
    cg,missing=d.neighborhood(g);assert len(set(cg))==88 and missing==0
    fpgen=q.rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp=[fpgen.GetFingerprint(Chem.MolFromSmiles(z)) for z in g]
    D=1-np.array([DataStructs.BulkTanimotoSimilarity(z,fp) for z in fp])
    ref=json.loads(reference_path(2).read_text())['tests']
    result=dict(source=audit['commit'],target='log10 CO2 Barrer',n=len(y),strict_groups=len(set(cg)),
        canonical_groups=len(set(g)),representation_order=REPS,readout_order=READ,frac_order=FRACS,tests={})
    with d.threadpool_limits(1):
        prior=np.zeros(len(y),dtype=float)
        mods=d.old_modules(arg.source)
        for mode,G in [('strict',cg),('strict_alt',cg),('canonical',g)]:
            if arg.mode and mode!=arg.mode:continue
            rr=ref[mode]
            if arg.smoke:rr={**rr,'seeds':rr['seeds'][:1]}
            res=run(X,y,G,w,names,prior,mods,rr,D)
            result['tests'][mode]=dict(seeds=rr['seeds'],**aggregate(res,y,G,g))
            d.dump(arg.out,result)
if __name__=='__main__':main()
