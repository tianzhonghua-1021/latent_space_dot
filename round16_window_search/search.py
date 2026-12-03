"""Matched multi-window search on the exact Model A/B kernel family."""
import argparse, hashlib, json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.linalg import eigh
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data import load, neighborhood, FILES, SOURCE
from audits import old_modules, dump
import benchmark as b

MAIN=[981,2761,6577,12031,84421]
ALT=[int.from_bytes(hashlib.sha256(f'r11-fixed-fold-sensitivity-{i}'.encode()).digest()[:4],'big') for i in range(5)]
AL=np.array([5,10,20,30,50,80.])
CW=(.05,.10)
FIXA=1;FIXB=6+3
ARMS=['A_8_4','B_8_4','flat_tuned','historical_tuned','AB_inner','winner','guarded','ensemble']
def bank(w):
    names=[];features=[]
    def add(lo,hi,k='box'):
        q=((w>=lo)&(w<=hi)).astype(float) if k=='box' else np.exp(-.5*((w-(lo+hi)/2)/((hi-lo)/4))**2)
        assert q.sum()>2
        names.append(f'{k}:{lo}-{hi}');features.append(q);return len(names)-1
    lower=[(1120,1200),(1080,1160),(1160,1240),(1040,1240),(1000,1100),(1180,1300),(950,1025),(1260,1350)]
    upper=[(3200,3400),(3100,3300),(3300,3500),(3150,3500),(3000,3150),(3400,3600),(2800,3000)]
    extra=[(860,920),(1480,1590),(1590,1690),(1710,1760),(1740,1800),(1680,1800),(1800,1950),(2116,2196),(2210,2290),(2300,2450),(3550,3800)]
    L=[add(*z) for z in lower];U=[add(*z) for z in upper];O=[add(*z) for z in extra]
    G=[add(*z,'gauss') for z in [(1030,1270),(1060,1260),(3100,3500),(3000,3600),(1620,1820),(2740,3040),(1450,1700)]]
    F=np.stack(features);rows=[];labels=[];families=[]
    hist={L[0]:7.,U[0]:3.}
    def put(tag,C):
        p=np.zeros(len(F))
        for j,r in C.items():p[j]=r
        q=1+p@F
        if q.min() < .05: return
        rows.append(p);labels.append('; '.join(f'{names[j]} {r:+g}' for j,r in C.items() if r) or 'uniform');families.append(tag)
    put('historical',hist);put('uniform',{})
    for a in [.25,.5,1,2,4,6,8,12,16,24,32]:
        for c in [.25,.5,1,2,4,6,8,12,16]:
            put('8/4 windows, retuned',{L[0]:a-1,U[0]:c-1})
    for i in L:
        for j in U:
            for a,c in [(8,4),(4,2),(12,6),(4,8)]:
                put('window positions',{i:a-1,j:c-1})
    for j in [*L,*U,*O]:
        for q in [.25,2,4,8,16]:
            put('single window',{j:q-1})
    for j in O:
        for r in [-.75,1,3,7,15]:
            put('third window',hist|{j:r})
    for i in [*L[1:4],*O]:
        for j in U[:4]:
            for a,c in [(4,4),(8,2)]:
                put('cross-region pair',{i:a-1,j:c-1})
    for i in G[:2]:
        for j in G[2:4]:
            for u in [1,3,7,15]:
                for v in [1,3,7]:
                    put('smooth tapers',{i:u,j:v})
            for o in G[4:]:
                put('smooth tapers',{i:7,j:3,o:3})
    R=np.stack(rows);profiles=1+R@F
    _,ix=np.unique(np.round(profiles,10),axis=0,return_index=True); ix=np.sort(ix)
    return F,R[ix],profiles[ix],np.array(labels)[ix],np.array(families)[ix]

def prep(mods,X,w,t,v,F):
    m,k,g,h=mods
    A,B,M,N,ix=m.prep(X['FTIR'],t,v)
    pp=h.build(m,k,g,X,w,t,v);base=pp[0]['Model A'];baseB=pp[0]['Model B']
    tra=F[:,ix]
    s=np.sqrt(tra);mu=A.mean(0);A=A-mu;B=B-mu;T=s[:,None,:]*A;V=s[:,None,:]*B
    mat=np.concatenate((T@T.transpose(0,2,1), V@T.transpose(0,2,1)),axis=1)
    G,J=k.gram(np.c_[A,M],np.c_[B,N]);flat=np.vstack((G,J))
    KH=flat+7*mat[0]+3*mat[8]
    C= (np.vstack(base)-KH)/.05
    assert np.allclose(np.vstack(baseB),KH+.10*C,atol=3e-8)
    assert np.allclose(np.trace(KH[:len(t)]),np.trace(C[:len(t)]),atol=1e-7,rtol=1e-8)
    return flat,mat.reshape(len(F),-1),C,KH

def all_predictions(cache,R,y,indices=None,return_train=False):
    base,blocks,C,KH=cache;n=len(y)
    if indices is None: indices=np.arange(len(R))
    add=(R[indices]@blocks).reshape(-1,*base.shape)
    U0=base[None,:,:]+add
    s=np.trace(KH[:n])/np.maximum(np.trace(U0[:,:n,:],axis1=1,axis2=2),1e-12)
    U0*=s[:,None,None]
    x=y-y.mean(); Y=[]
    for Q in U0:
        p=[]
        for c in CW:
            W=Q+c*C
            E,V=eigh(W[:n],check_finite=False)
            slope=(V.T@x)[:,None]/(np.maximum(E,0)[:,None]+AL)
            v=W if return_train else W[n:]
            p.append((v@V@slope).T+y.mean())
        Y.append(np.concatenate(p))
    return np.stack(Y)

def historical_chain(source,ids):
    p=next((source/'4_latent_17e_outputs').glob('*.json'))
    h=json.loads(next((source/'4_latent_19h_outputs').glob('*.json')).read_text(encoding='utf-8-sig'))
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h['reference_18c_17e']['sha256']
    c=json.loads(p.read_text(encoding='utf-8-sig'))
    order={g:i for i,g in enumerate(c['cohort']['Item'])}
    j=[order[g] for g in ids]
    return np.c_[np.asarray(c['descriptor_values']['G-Multi'],float),np.asarray(c['descriptor_values']['T-Multi'],float)][j]

def historical(source,mods,w,F,R):
    q=next((source/'4_latent_19h_outputs').glob('*.json'))
    h=json.loads(q.read_text(encoding='utf-8-sig'))
    a=json.loads((source/FILES[0]).read_text(encoding='utf-8-sig'))
    ids=np.array(h['cohort']['Item'],str); co=a['cohort']; ix=[co['item_ids'].index(z) for z in ids]
    X={'FTIR':np.asarray(a['reconstructed_Item_blocks']['FTIR'],float)[ix], 'Chain':historical_chain(source,ids)}
    y=np.array(h['cohort']['actual_log10']);assert np.allclose(y,np.asarray(co['actual_log10_barrer'])[ix],atol=1e-9)
    p=np.zeros((len(h['parameters']['seeds']),2,len(y)));iden={z:i for i,z in enumerate(ids)}
    for rec in h['fold_metrics']['Historical']:
        t,v=([iden[i] for i in rec[k]] for k in ('train_items','test_items'))
        t,v=np.array(t),np.array(v)
        g=all_predictions(prep(mods,X,w,t,v,F),R,y[t],indices=[0])[0]
        p[h['parameters']['seeds'].index(rec['seed']),:,v]=g[[FIXA,FIXB]].T
    rr={}
    for i,key in enumerate(['Model A','Model B']):
        s={k:h['summary'][k][key]['mean_R2'] for k in ('Historical','Fresh','Cluster')}
        s['refit_our_arrays_historical']=np.mean([b.r2(y,z) for z in p[:,i]])
        err=np.abs(p[:,i]-np.array(h['OOF_predictions']['Historical'][key]))
        s['max_abs_refit_error']=err.max();s['exact_to_1e_7']=bool(err.max()<1e-7)
        rr[key]=s
    return rr

def evaluate(P,G,y,dist,training,counts,showDiag,weightcurves):
    u,ix=np.unique(G,return_inverse=True);ng=len(u)
    group=lambda val:np.bincount(ix,weights=val,minlength=ng)
    W=np.random.default_rng(71943).multinomial(ng,np.ones(ng)/ng,size=5000)
    n=W@group(np.ones(len(y)));var=W@group(y*y)-(W@group(y))**2/n
    var=np.maximum(var,1e-12)
    err=(P-y)**2; mae=abs(P-y); r=1-err.mean(2)/y.var()
    boot=np.array([1-W@group(e.mean(0))/var for e in err])
    delta=boot-boot[0]
    dx=dist.mean(0);order=np.argsort(dx,kind='stable'); cov=[]
    for f in [1,.9,.8,.7,.6,.5]:
        v=order[:int(np.ceil(f*len(y)))]
        cov.append({'fraction':len(v)/len(y),'max_mean_distance':dx[v].max(),'mean_R2':1-err[:,:,v].mean((1,2))/y[v].var(),
                    'MAE':mae[:,:,v].mean((1,2))})
    ext=np.abs(y-np.median(y))>=np.quantile(abs(y-np.median(y)),.9)
    E=err.mean(1)
    largest=np.argmax(group(E[0]))
    keep=ix!=largest
    return {'arms':{a:{'R2':r[j].mean(),'seed_R2':r[j],'MAE':mae[j].mean(),
                        'conditional_R2_CI95':np.quantile(boot[j],[.025,.975]),
                        'delta_A':r[j].mean()-r[0].mean(),'delta_A_CI95':np.quantile(delta[j],[.025,.975]),
                        'delta_tuned_hist_CI95':np.quantile(boot[j]-boot[3],[.025,.975]),
                        'training_R2':np.mean(training[j])} for j,a in enumerate(ARMS)},
            'n_outer_folds':int(np.sum(counts['winner'])), 'selections':showDiag, 'chosen_profile_quantiles':weightcurves,
            'AD':{'coverage':cov,'distance_quartile_MAE':mae[:,:,np.array_split(order,4)[0]].mean((1,2)).tolist(),
                  'distance_quartiles_MAE_matrix':np.stack([mae[:,:,j].mean((1,2)) for j in np.array_split(order,4)],axis=1),
                  'extreme_items':int(ext.sum()),'extreme_SSE_share':E[:,ext].sum(1)/E.sum(1),
                  'A_worst_cluster_SSE_share':group(E[0])[largest]/E[0].sum(),
                  'posthoc_R2_remove_largest_A_error_group':1-E[:,keep].mean(1)/y[keep].var(),
                  'sorted_cluster_SSE_gain_vs_A':np.stack([np.sort(group(E[0]-e))[::-1] for e in E])}}

def run(X,w,y,G,seeds,mods,F,R,profiles,labels,fam,D,outer=None):
    P=np.zeros((len(ARMS),len(seeds),len(y)));training=[[] for _ in ARMS]
    dist=np.zeros((len(seeds),len(y)));counts={k:np.zeros(len(R),int) for k in ('winner','guarded','ensemble')}
    lists={k:[] for k in counts};pars={a:Counter() for a in ARMS}
    penalty=np.sqrt(np.mean((np.log(profiles)-np.log(profiles[0]))**2,axis=1))
    for s,seed in enumerate(seeds):
        for j,(t,v) in enumerate(b.split(G,5,seed) if outer is None else outer[seed]):
            E=0.
            for rep in (0,1):
                for u,z in b.split(G[t],3,seed+37*(j+1)+1009+1973*rep):
                    k,q=t[u],t[z]
                    I=all_predictions(prep(mods,X,w,k,q,F),R,y[k])
                    E+=np.sum((I-y[q])**2,axis=2)/(len(t)*2)
            hist=int(np.argmin(E[0]));eq=int(np.argmin(E[1]))
            A=FIXA if E[0,FIXA]<=E[0,FIXB] else FIXB
            wi,wj=np.unravel_index(np.argmin(E),E.shape)
            # Fixed prior: even if a far profile wins, favor changes that are
            # commensurate with their error advantage over 8/4.
            L=E/y[t].var()+.09*penalty[:,None]**2
            gi,gj=np.unravel_index(np.argmin(np.where(penalty[:,None]<.70,L,np.inf)),E.shape)
            best=np.argmin(L,axis=1)
            ord=np.argsort(L[np.arange(len(R)),best],kind='stable')[:12]
            m=L[ord,best[ord]]; pi=np.exp(-(m-m.min())/.0175);pi/=pi.sum()
            ids=np.unique(np.r_[0,1,wi,gi,ord]); lookup={a:i for i,a in enumerate(ids)}
            V=all_predictions(prep(mods,X,w,t,v,F),R,y[t],indices=ids,return_train=True)
            vec=lambda a,b:V[lookup[a],b]
            vals=[vec(0,FIXA),vec(0,FIXB),vec(1,eq),vec(0,hist),vec(0,A),vec(wi,wj),vec(gi,gj),
                  .5*vec(0,A)+.5*np.einsum('i,ij->j',pi,np.stack([vec(k,best[k]) for k in ord]))]
            for ir,p in enumerate(vals):
                P[ir,s,v]=p[len(t):]
                training[ir].append(b.r2(y[t],p[:len(t)]))
            for arm,k,m in zip(ARMS[:-1],[0,0,1,0,0,wi,gi],[FIXA,FIXB,eq,hist,A,wj,gj]):
                pars[arm][f'Wc={CW[m//len(AL)]}, alpha={AL[m%len(AL)]:g}']+=1
            for key,k in [('winner',wi),('guarded',gi),('ensemble',int(ord[0]))]:
                counts[key][k]+=1
                lists[key].append(profiles[k] if key!='ensemble' else .5*profiles[0]+.5*pi@profiles[ord])
            dist[s,v]=D[np.ix_(v,t)].min(1)
        print(seed,{k:round(b.r2(y,P[i,s]),4) for i,k in enumerate(ARMS)},flush=True)
    diag={}
    for key,c in counts.items():
        chosen=np.flatnonzero(c)
        top=chosen[np.argsort(-c[chosen],kind='stable')[:10]]
        diag[key]={'n_unique':len(chosen),'families':{v:c[fam==v].sum() for v in np.unique(fam) if c[fam==v].sum()},
                   'top':[{ 'count':int(c[j]),'reweight':labels[j],'id':int(j)} for j in top]}
    diag['hyperparameters']=dict(pars)
    return evaluate(P,G,y,dist,training,counts,diag, {k:np.quantile(v,[.10,.50,.90],axis=0) for k,v in lists.items()})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('panel_data.json'))
    p.add_argument('--split',choices=['canonical','canonical_alt','strict','strict_alt','legacy_outer'])
    z=p.parse_args();X,y,g,i,w,names,audit=load(z.source)
    f=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp=[f.GetFingerprint(Chem.MolFromSmiles(m)) for m in g]
    D=1-np.array([DataStructs.BulkTanimotoSimilarity(q,fp) for q in fp])
    cg,un=neighborhood(g);assert un==0
    F,R,profiles,labels,fam=bank(w);assert profiles.min()>=.05
    X={'FTIR':X['full'],'Chain':historical_chain(z.source,i)};mods=old_modules(z.source)
    with threadpool_limits(1):
        q=historical(z.source,mods,w,F,R);print('historical',q,flush=True)
        result={'historical':q,'N':len(y),'n_canonical':len(set(g)),'n_chemical':len(set(cg)),
                'source':SOURCE,'candidate_profiles':len(profiles),'nuisance_per_profile':len(AL)*len(CW),
                'band_weights_history':profiles[0],'wavenumbers':w,'validation':{}}
        dump(z.out,result)
        if z.split=='legacy_outer':
            a=json.loads((z.source/FILES[0]).read_text(encoding='utf-8-sig'))
            hi=json.loads(next((z.source/'4_latent_19h_outputs').glob('*.json')).read_text(encoding='utf-8-sig'))
            ids=hi['cohort']['Item']; axis={g:i for i,g in enumerate(ids)}; seeds=hi['parameters']['seeds']
            G0={str(r['Item']):r['canonical_psmiles'] for r in a['source']['chain']['Item_audit']}
            G=np.array([G0.get(s) or 'Item:'+s for s in ids])
            y=np.asarray(hi['cohort']['actual_log10'])
            Fx=np.asarray(a['reconstructed_Item_blocks']['FTIR'],float)
            L={'FTIR':Fx[[a['cohort']['item_ids'].index(s) for s in ids]],'Chain':historical_chain(z.source,ids)}
            outer={s:[] for s in seeds}
            mixed=[]
            for rec in hi['fold_metrics']['Historical']:
                t,v=(np.array([axis[z] for z in rec[k]]) for k in ('train_items','test_items'))
                outer[rec['seed']].append((t,v));mixed.append(len(set(G[t])&set(G[v])))
            fp=[f.GetFingerprint(Chem.MolFromSmiles(g0)) if not g0.startswith('Item:') else None for g0 in G]
            D=np.array([[1-DataStructs.TanimotoSimilarity(a0,b0) if a0 is not None and b0 is not None else 1. for b0 in fp] for a0 in fp])
            m=run(L,w,y,G,seeds,mods,F,R,profiles,labels,fam,D,outer=outer)
            m['seeds']=seeds;m['legacy_outer_folds_with_canonical_overlap']=int(np.sum(np.asarray(mixed)>0))
            result['validation']['legacy_outer']=m
            dump(z.out,result);return
        for name,G,seeds in [('canonical',g,MAIN),('strict',cg,MAIN),('strict_alt',cg,ALT),('canonical_alt',g,ALT)]:
            if z.split and z.split!=name:continue
            start=time.perf_counter()
            m=run(X,w,y,G,seeds,mods,F,R,profiles,labels,fam,D)
            m['seeds']=seeds;result['validation'][name]=m;dump(z.out,result)
            print(name,'duration_seconds',time.perf_counter()-start,flush=True)
    assert z.out.stat().st_size<10_000_000

if __name__=='__main__':main()
