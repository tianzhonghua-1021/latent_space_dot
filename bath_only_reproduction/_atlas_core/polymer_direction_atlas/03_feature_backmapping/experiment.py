"""Matched conditional deletion and one-axis replacement for Atlas 02 Fine and Chain."""
import argparse,importlib.util,json
from collections import defaultdict
from pathlib import Path
from _atlas_core.runner import reference_path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from rdkit import Chem,DataStructs

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('atlas02', HERE.parent/'02_component_recovery'/'experiment.py')
q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
a,d,b=q.a,q.d,q.b
PRIMARY={'Fine':('Intensity','Shape / position','Peak count'),
         'Chain':('Global geometry','Backbone conformation','Contacts','Topology','Ensemble / energy')}
SECONDARY={'Fine':('900-1200','1500-1800','2800-3100','3100-3600','CH + OH/NH intensity'),
           'Chain':('N3 only','N5 only','Contacts + topology')}
FOLLOWUP={'Fine':('1500-1800 intensity','1500-1800 widths','1500-1800 position',
                  '1500-1800 asymmetry','1500-1800 peak count','1500-1800 FWHM'),
          'Chain':('2.5-3.0A contact + graph','Contact triangles','Betti','Edge density')}

def tags(k,n):
    if k=='Fine':
        band,kind=n.split(' ',1)
        main='Intensity' if kind in ('Area','Height') else ('Peak count' if kind=='Peak count' else 'Shape / position')
        aux=set()
        if main=='Intensity' and band in ('2800-3100','3100-3600'):aux.add('CH + OH/NH intensity')
        if band=='1500-1800':
            name={'Area':'intensity','Height':'intensity','RMS width':'widths','FWHM':'widths',
                  'Centroid':'position','Peak position':'position','Asymmetry':'asymmetry',
                  'Left area fraction':'asymmetry','Peak count':'peak count'}[kind]
            aux.add(band+' '+name)
            if kind=='FWHM':aux.add(band+' FWHM')
        return {main,band}|aux
    prefix,name=n.split('_',1)
    if name.startswith(('energy','heavy_atom_RMSD')): main='Ensemble / energy'
    elif 'contact_fraction' in name: main='Contacts'
    elif name.startswith('r') and 'A_' in name: main='Topology'
    elif 'turn' in name or 'torsion' in name: main='Backbone conformation'
    else:main='Global geometry'
    aux=set()
    if main in ('Contacts','Topology'):aux.add('Contacts + topology')
    if name.startswith(('r2.5A_','r3.0A_')):aux.add('2.5-3.0A contact + graph')
    if 'triangle' in name:aux.add('Contact triangles')
    if 'beta0' in name or 'beta1' in name:aux.add('Betti')
    if 'edge_density' in name:aux.add('Edge density')
    return {main,prefix+' only'}|aux

def axes(T,V,r,kind,weight,tail=False):
    if tail and T.shape[1]: T,V=d.top_pcs(T,V,8,tail=True)
    if not T.shape[1] or np.sum(T*T)<1e-15:return np.zeros(len(T)),np.zeros(len(V))
    A,C=a.normalize(T,V) if kind=='linear' else a.coordinates(*b.kernel(T,V,kind))
    A,C=a.scale(A,C,weight)
    if np.linalg.norm(A.T@(r-r.mean()))<1e-10:return np.zeros(len(T)),np.zeros(len(V))
    u=a.pls_axes(A,r,1,shrink=q.LAM)[:,0]
    return A@u,C@u

def chain_frozen(T,V,r,sets,w):
    def dist(P):return cdist(P,T,'sqeuclidean')
    D=dist(T); J=dist(V); upper=D[np.triu_indices(len(T),1)]; h=np.median(upper[upper>1e-10])
    G=np.exp(-D/h); g=G.mean(0); m=g.mean()
    def center(K):return K-K.mean(1)[:,None]-g[None,:]+m
    Gc=center(G); f=np.trace(Gc)/len(Gc)
    K,L=Gc/f,center(np.exp(-J/h))/f
    A,C=a.scale(*a.coordinates(K,L),w)
    u=a.pls_axes(A,r,1,shrink=q.LAM)[:,0]; baseline=C@u
    dual=np.linalg.lstsq(A.T, u, rcond=1e-10)[0]*w/f
    def raw(P):
        return center(np.exp(-dist(P)/h))@dual
    np.testing.assert_allclose(raw(V),baseline,atol=2e-7,rtol=1e-7)
    np.testing.assert_allclose(raw(T),A@u,atol=2e-7,rtol=1e-7)
    zeros=raw(np.zeros_like(V));np.testing.assert_allclose(zeros,raw(np.zeros_like(T)).mean(),atol=2e-7)
    out={}
    for k,sel in sets.items():
        Z=V.copy();Q=T.copy();Z[:,sel]=0;Q[:,sel]=0
        out[k]=raw(Z)-raw(Q).mean()
    return A@u,baseline,out

def fold(X,y,g,w,names,t,v,prior,details):
    r=(y-prior)[t]
    z,W,sel=b.transform(X['full'],t,v);g0=w[sel]
    ws=np.sqrt(np.where((g0>=1120)&(g0<=1200),8.,np.where((g0>=3200)&(g0<=3400),4.,1.)))
    u,j=d.fit_held_training_groups(*b.kernel(z,W,'linear'),r,.50,g[t])
    F=a.join([a.normalize(z*ws,W*ws),a.scale(*a.normalize(u[:,None],j[:,None]),.14)])
    vec=a.pls_axes(F[0],r,1,shrink=q.LAM)[:,0]; paths=[(F[0]@vec,F[1]@vec)]
    T,V,keep=b.transform(X['fine'],t,v,mincov=.55)
    L=np.array(names['fine'])[keep]; At,Av=d.top_pcs(T,V,8,tail=True)
    width=np.sqrt(np.mean(np.square(At-At.mean(0)).sum(1)))
    tt,vv=a.scale(*a.normalize(At,Av),.14); u=a.pls_axes(tt,r,1,shrink=q.LAM)[:,0]
    # Exact original-input coefficient from the same training PCA projection.
    _,p=d.top_pcs(T,u[None,:],8,tail=True)
    coef=p.ravel()*np.sqrt(.14)/width
    np.testing.assert_allclose(T@coef,tt@u,atol=2e-8)
    np.testing.assert_allclose(V@coef,vv@u,atol=2e-8)
    paths.append((tt@u,vv@u))
    for key in ('rdkit','polymer'):
        G,H,_=b.transform(X[key],t,v,mincov=.75);paths.append(axes(G,H,r,'linear',.10))
    C,D,ck=b.transform(X['chain'],t,v,mincov=.75)
    rr=np.array(names['chain'])[ck];mask=np.array([k.startswith(('N3_','N5_')) for k in rr])
    C,D,rr=C[:,mask],D[:,mask],rr[mask]
    variants={}; frozen={}; count={}; diagnostics={}
    for key,M,N,J,wt,kind in [('Fine',T,V,L,.14,'linear'),('Chain',C,D,rr,.15,1)]:
        groups=PRIMARY[key]+SECONDARY[key]+FOLLOWUP[key]
        masks={name:np.array([name in tags(key,k) for k in J],bool) for name in groups}
        assert np.all(np.sum([masks[k] for k in PRIMARY[key]],axis=0)==1)
        i=1 if key=='Fine' else 4
        if key=='Chain':
            if details:
                c,ch,Fc=chain_frozen(M,N,r,masks,wt);paths.append((c,ch))
                frozen.update({(key,n):s for n,s in Fc.items()})
            else:paths.append(axes(M,N,r,kind,wt))
        else:
            if details:frozen.update({(key,n):V@coef-V[:,s]@coef[s] for n,s in masks.items()})
            variants[key,'all_raw','add']=axes(M,N,r,kind,wt)
        variants[key,'none','add']=(np.zeros(len(t)),np.zeros(len(v)))
        m=np.isfinite(X[key.lower()][:,keep] if key=='Fine' else X['chain'][:,ck][:,mask]).astype(float)
        mt,mv,_=b.transform(m,t,v,mincov=1.)
        variants[key,'missing mask','add']=axes(mt,mv,r,kind,wt)
        for n,s in masks.items():
            count[key,n]=int(s.sum())
            variants[key,n,'drop']=axes(M[:,~s],N[:,~s],r,kind,wt,tail=(key=='Fine'))
            use_tail=key=='Fine' and n in PRIMARY[key] and n!='Peak count'
            variants[key,n,'add']=axes(M[:,s],N[:,s],r,kind,wt,tail=use_tail)
        if key=='Chain':
            s=masks['Contact triangles']
            variants[key,'Contact triangles linear','add']=axes(M[:,s],N[:,s],r,'linear',wt)
            count[key,'Triangle inter-repeat']=int(np.sum(['interrepeat_triangle' in k for k in J]))
            count[key,'Triangle density']=int(np.sum(['triangles_per_atom' in k for k in J]))
            for nm,sub in [('Triangle inter-repeat','interrepeat_triangle'),('Triangle density','triangles_per_atom')]:
                take=np.array([sub in k for k in J])
                variants[key,nm,'add']=axes(M[:,take],N[:,take],r,kind,wt)
        if details:
            diagnose={}
            for j,nn in enumerate(J):
                arr=X['fine'][v,names['fine'].index(nn)] if key=='Fine' else X['chain'][v,names['chain'].index(nn)]
                ok=np.isfinite(arr)
                if ok.sum()>=8 and np.ptp(arr[ok])>1e-10 and np.ptp(paths[i][1][ok])>1e-10:
                    rho=np.corrcoef(rankdata(arr[ok]),rankdata(paths[i][1][ok]))[0,1]
                    diagnose[nn]=[float(rho),float(coef[j]) if key=='Fine' else None,int(ok.sum())]
            diagnostics[key]=diagnose
    Y=np.column_stack([p[0] for p in paths]);Z=np.column_stack([p[1] for p in paths])
    def pred(x,z):
        u,v,_=q.scalar_axis(x,z,r,np.arange(5))
        return q.regress(u,v,y[t],prior[t],prior[v0]),(u,v)
    v0=v
    pred_full,state=pred(Y,Z)
    out={'full':pred_full}
    for (k,n,op), (tr,te) in variants.items():
        j=1 if k=='Fine' else 4
        P,Q=Y.copy(),Z.copy();P[:,j]=tr;Q[:,j]=te
        out[k+'|'+n+'|'+op]=pred(P,Q)[0]
    return out,(state,Z,frozen,count,diagnostics)

def run(X,y,g,w,names,G,prior,ref,D):
    pred=defaultdict(list); distance=[]; gaps=[]; counts=defaultdict(list); diagnostics=defaultdict(lambda:defaultdict(list))
    for seed in ref['seeds']:
        rows=defaultdict(lambda:np.full(len(y),np.nan)); ad=np.full(len(y),np.nan);inner=[];train=[]
        for j,(t,v) in enumerate(b.split(G,5,seed)):
            I={};s=seed+37*(j+1);ad[v]=D[np.ix_(v,t)].min(1)
            for i,k in b.split(G[t],3,s+1009):
                cells,_=fold(X,y,G,w,names,t[i],t[k],prior,False)
                for nm,val in cells.items():I.setdefault(nm,np.zeros((len(val),len(t))))[:,k]=val
            cells,(state,raw,F,C,H)=fold(X,y,G,w,names,t,v,prior,True)
            fullsel=np.argmin(np.square(I['full']-y[t]).mean(axis=1))
            for nm,val in cells.items():
                es=np.square(I[nm]-y[t]).mean(axis=1)
                sel=np.argmin(es)
                rows[nm][v]=val[sel]
                if nm=='full':inner.append(float(np.sqrt(es[sel])))
            train.append(float(np.sqrt(np.mean((q.regress(state[0],state[0],y[t],prior[t],prior[t])[fullsel]-y[t])**2))))
            base,comp,_=q.mix_decomp(*state,y[t],prior[t],prior[v],fullsel)
            full=base+comp.sum(1)
            np.testing.assert_allclose(full,rows['full'][v],atol=2e-8)
            for (k,n),score in F.items():
                i=1 if k=='Fine' else 4
                # recover original readout gain independently of zero scores
                rawx=raw[:,i]; gain=np.dot(rawx,comp[:,i])/max(1e-15,np.dot(rawx,rawx))
                np.testing.assert_allclose(gain*rawx,comp[:,i],atol=2e-8)
                rows[k+'|'+n+'|frozen'][v]=full+(score-rawx)*gain
                rows[k+'|none|frozen'][v]=full-comp[:,i]
            for (k,n),val in C.items():counts[k+'|'+n].append(val)
            for k,l in H.items():
                for n,z in l.items():diagnostics[k][n].append(z)
        for nm,val in rows.items():
            assert np.isfinite(val).all(),nm;pred[nm].append(val)
        expected=ref['metrics']['refit_31']['seed_R2'][len(distance)] if 'metrics' in ref else b.r2(y,rows['full'])
        # Portable archived replay: tolerate small BLAS / optimizer rounding.
        assert abs(b.r2(y,rows['full'])-expected)<1e-6,(seed,b.r2(y,rows['full']),expected)
        print(seed,'replayed',round(expected,6),flush=True)
        distance.append(ad);gaps.append([np.mean(train),np.mean(inner),np.sqrt(np.mean((rows['full']-y)**2))])
    return {n:np.array(x) for n,x in pred.items()},np.array(distance),counts,diagnostics,np.array(gaps)

def aggregate(P,y,G,D,counts,diagnostics,gaps):
    _,ix=np.unique(G,return_inverse=True);g=len(set(ix))
    W=np.random.default_rng(41987).multinomial(g,np.full(g,1/g),size=2000)
    c=lambda x: np.bincount(ix,weights=x,minlength=g)
    den=np.maximum(W@c(y*y)-(W@c(y))**2/(W@c(np.ones(len(y)))),1e-12)
    E={k:(v-y)**2 for k,v in P.items()}
    R={k:1-v.mean()/y.var() for k,v in E.items()}
    B={k:1-W@c(v.mean(0))/den for k,v in E.items()}
    def cmp(k,l):
        return dict(delta=R[k]-R[l],CI95=np.quantile(B[k]-B[l],[.025,.975]))
    order=np.argsort(D.mean(0),kind='stable')
    metrics={k:dict(R2=R[k],CI95=np.quantile(B[k],[.025,.975]),MAE=np.mean(abs(v-y)),
                    seed_R2=1-E[k].mean(1)/y.var()) for k,v in P.items()}
    panels={}
    for key,fam in [('primary',PRIMARY),('secondary',SECONDARY),('followup',FOLLOWUP)]:
        contrasts={}
        for k,ls in fam.items():
            for n in ls:
                h=k+'|'+n
                contrasts[h]=dict(frozen=cmp(h+'|frozen','full'),drop=cmp(h+'|drop','full'),
                                  rescue=cmp(h+'|add',k+'|none|add'),gap=cmp(h+'|add','full'),
                                  n_columns_min_median_max=[min(counts[h]),np.median(counts[h]),max(counts[h])])
        for stat in ('drop','rescue','gap'):
            dif=[]
            for h,data in contrasts.items():
                k,n=h.split('|');l=h+'|'+('drop' if stat=='drop' else 'add')
                ref=k+'|none|add' if stat=='rescue' else 'full'
                dif.append(B[l]-B[ref]-data[stat]['delta'])
            m=np.quantile(np.max(np.abs(dif),axis=0),.95)
            for v in contrasts.values():
                e=v[stat]['delta'];v[stat]['sim95']=[e-m,e+m]
        panels[key]=contrasts
    named={}
    for k,ls in diagnostics.items():
        named[k]={n:{'mean_fold_spearman':np.mean([e[0] for e in val]),
                     'median_coef':np.median([e[1] for e in val]) if k=='Fine' else None,
                     'positive_coef_fraction':np.mean([e[1]>0 for e in val]) if k=='Fine' else None,
                     'folds':len(val),'median_test_n':np.median([e[2] for e in val])} for n,val in ls.items()}
    ext=abs(y-np.median(y))>=np.quantile(abs(y-np.median(y)),.90)
    eg=c(E['full'].mean(0)); good=ix!=np.argmax(eg)
    ks=['full','Fine|none|add','Chain|none|add','Chain|Contact triangles|add','Fine|1500-1800|drop']+[k+'|'+n+'|drop' for k,ls in PRIMARY.items() for n in ls]
    coverage=[]
    for f in (.5,.6,.7,.8,.9,1):
        j=order[:int(np.ceil(f*len(y)))]
        coverage.append(dict(n=len(j),fraction=len(j)/len(y),max_mean_nearest_morgan_distance=D[:,j].mean(0).max(),
                        R2={k:1-E[k][:,j].mean()/y[j].var() for k in ks},
                        MAE={k:np.mean(abs(P[k][:,j]-y[j])) for k in ks}))
    return dict(metrics=metrics,panels=panels,probes=named,
                controls={k:{'missing_mask_rescue':cmp(k+'|missing mask|add',k+'|none|add'),
                             'missing_mask_gap':cmp(k+'|missing mask|add','full')} for k in PRIMARY},
                triangle_checks={key:{'vs_triangle_RBF':cmp('Chain|'+key+'|add','Chain|Contact triangles|add'),
                    'vs_no_chain':cmp('Chain|'+key+'|add','Chain|none|add'),
                    'raw_columns_median':np.median(counts['Chain|'+key]) if 'Chain|'+key in counts else np.median(counts['Chain|Contact triangles'])}
                    for key in ('Contact triangles linear','Betti','Triangle inter-repeat','Triangle density')},
                all_raw_fine_vs_tail=cmp('Fine|all_raw|add','full'),
                generalization={'columns':['train_RMSE','inner_group_RMSE','outer_group_RMSE'],'seed_values':gaps},
                AD=dict(coverage=coverage,extreme_n=int(ext.sum()),extreme_SSE=E['full'][:,ext].sum()/E['full'].sum(),
                        highest_group_SSE=eg.max()/eg.sum(),
                        posthoc_R2_without_highest_group=1-E['full'][:,good].mean()/y[good].var(),
                        quartile_MAE=[np.mean(abs(P['full'][:,i]-y[i])) for i in np.array_split(order,4)]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('source','out'):p.add_argument('--'+x,required=True,type=Path)
    p.add_argument('--mode',choices=['strict','strict_alt','canonical'])
    p.add_argument('--smoke',action='store_true')
    o=p.parse_args()
    X,y,g,ids,w,names,audit=d.load(o.source)
    assert len(y)==124 and len(set(g))==116
    d.RDLogger.DisableLog('rdApp.*')
    cg,_=d.neighborhood(g);assert len(set(cg))==88
    ff=q.rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);fp=[ff.GetFingerprint(Chem.MolFromSmiles(k)) for k in g]
    D=1-np.array([DataStructs.BulkTanimotoSimilarity(m,fp) for m in fp])
    ref=json.loads(reference_path(2).read_text())['tests']
    result=dict(source=audit['commit'],inputs=audit['artifact_hashes'],target='log10 CO2 Barrer',
                samples=124,canonical_groups=116,strict_groups=88,tests={})
    with d.threadpool_limits(1):
        prior=np.zeros(len(y),dtype=float)
        for mode,G in [('strict',cg),('strict_alt',cg),('canonical',g)]:
            if o.mode and o.mode!=mode:continue
            r=ref[mode]
            if o.smoke:r={**r,'seeds':r['seeds'][:1]}
            P,A,C,H,E=run(X,y,g,w,names,G,prior,r,D)
            result['tests'][mode]=dict(seeds=r['seeds'],**aggregate(P,y,G,A,C,H,E))
            d.dump(o.out,result)
if __name__=='__main__':main()
