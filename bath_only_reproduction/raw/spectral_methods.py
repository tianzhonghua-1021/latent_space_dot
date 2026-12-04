"""Exact 5_latent 1a/3a Bath extraction routines, pinned at source 41a4f0f."""

from pathlib import Path
from types import SimpleNamespace
import warnings
import json
import hashlib
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks


def _raw_helpers():
    import pandas as pd
    from scipy.interpolate import interp1d
    def tqdm(iterable, **kwargs): return iterable

    TARGETS = {'CO2':'CO2', 'H2':'H2', 'He':'He (Barrer)', 'N2':'N2',
               'O2':'O2', 'CH4':'CH4'}

    def group_id_string(g):
        # DataFrame.iterrows() can coerce an integer Item to 101.0 when rows hold floats.
        if isinstance(g, (float, np.floating)) and np.isfinite(g) and float(g).is_integer():
            return str(int(g))
        return str(g)

    def locate_source(root, given):
        choices = ([Path(given).expanduser().resolve()] if given else
                   [root/'2_spec_stage1_reproduction', root/'2_spec_stage0_preparation', root])
        for base in choices:
            if ((base/'data/bath1709/Dataset.csv').is_file()
                    and (base/'data/bath1709/graphs.csv').is_file()
                    and (base/'sources/ftir_prior/data').is_dir()):
                return base
        raise FileNotFoundError('Bath FTIR data not found; use --input-dir with a root that contains '
            'data/bath1709/{Dataset.csv,graphs.csv} and sources/ftir_prior/data')

    def cohort(base, target):
        tab = pd.read_csv(base/'data/bath1709/Dataset.csv')
        link = pd.read_csv(base/'data/bath1709/graphs.csv', header=None, names=['sid','Item'])
        if 'Item' not in tab.columns or TARGETS[target] not in tab.columns:
            raise ValueError('Dataset.csv requires Item and target columns')
        if link.sid.isna().any() or link.Item.isna().any() or link.sid.duplicated().any():
            raise ValueError('Invalid spectrum ID / Item in graphs.csv')
        meta = link.merge(tab, on='Item', how='inner', validate='many_to_one')
        tc = TARGETS[target]
        meta[tc] = pd.to_numeric(meta[tc], errors='coerce')
        meta = meta.loc[np.isfinite(meta[tc]) & (meta[tc] > 0)].copy()
        meta = meta.sort_values('sid').reset_index(drop=True)
        if meta.Item.nunique() < 10:
            raise ValueError('Too few polymer groups')
        if meta.groupby('Item')[tc].nunique().max() != 1:
            raise AssertionError('Multiple target values per polymer; experiment assumptions violated')
        return meta, link, tab

    def read_spectra(base, link, meta):
        folder = base/'sources/ftir_prior/data'
        data = {}
        xmin,xmax,nmax = np.inf,-np.inf,0
        for sid in tqdm(link.sid.astype(int).unique(), desc='Load Bath FTIR', unit='file', leave=False):
            path=folder/f'{int(sid)}.csv'
            if not path.is_file():
                raise FileNotFoundError(path)
            a=np.loadtxt(path,delimiter=',')
            if a.ndim != 2 or a.shape[1]<2 or len(a)<3:
                raise ValueError(f'Bad spectral file: {path}')
            a=a[np.argsort(a[:,0])][:,:2]
            if not np.isfinite(a).all() or (np.diff(a[:,0])<=0).any():
                raise ValueError(f'Invalid FTIR wavenumber grid: {path}')
            data[int(sid)]=a
            xmin=min(xmin,float(a[0,0]));xmax=max(xmax,float(a[-1,0]));nmax=max(nmax,len(a))
        grid=np.linspace(xmin,xmax,nmax)
        X=np.stack([interp1d(data[int(sid)][:,0],data[int(sid)][:,1],kind='nearest',
                   bounds_error=False,fill_value='extrapolate')(grid)
                   for sid in tqdm(meta.sid.astype(int),desc='Interpolate cohort',unit='row',leave=False)])
        X=np.asarray(X,dtype=np.float64)
        if not np.isfinite(X).all():
            raise ValueError('Nonfinite FTIR after interpolation')
        return X,grid

    def row_zscore(X):
        mu=X.mean(axis=1,keepdims=True)
        return (X-mu)/np.maximum(X.std(axis=1,keepdims=True),1e-8)

    return SimpleNamespace(TARGETS=TARGETS, group_id_string=group_id_string, locate_source=locate_source, cohort=cohort, read_spectra=read_spectra, row_zscore=row_zscore)

def _rdkit_helpers():


    def polymer_key(ref,item):
        return ref.group_id_string(item)

    def chem_features(ref,raw,groups,enabled):
        """Repeat-unit RDKit descriptors; wildcard atoms need cautious interpretation."""
        if not enabled:return {},{'status':'disabled'}
        if 'SMILES' not in raw.columns:return {},{'status':'SMILES missing'}
        try:
            from rdkit import Chem, RDLogger
            from rdkit.Chem import Descriptors, rdMolDescriptors
            RDLogger.DisableLog('rdApp.error')
        except ImportError:
            return {},{'status':'RDKit unavailable'}
        fmap={}
        tab={polymer_key(ref,r.Item):str(r.SMILES) for r in raw.itertuples(index=False)}
        fields={
            'TPSA':lambda m:rdMolDescriptors.CalcTPSA(m),
            'MolWt_repeat':lambda m:Descriptors.MolWt(m),
            'HBA':lambda m:rdMolDescriptors.CalcNumHBA(m),
            'HBD':lambda m:rdMolDescriptors.CalcNumHBD(m),
            'AromaticRings':lambda m:rdMolDescriptors.CalcNumAromaticRings(m),
            'RotBonds':lambda m:rdMolDescriptors.CalcNumRotatableBonds(m),
            'FractionCSP3':lambda m:rdMolDescriptors.CalcFractionCSP3(m),
            'Heteroatoms':lambda m:rdMolDescriptors.CalcNumHeteroatoms(m),
            'RingCount':lambda m:rdMolDescriptors.CalcNumRings(m),
            'HeavyAtoms':lambda m:float(m.GetNumHeavyAtoms()),
        }
        uniq={str(g) for g in groups}
        vals={k:{} for k in fields};valid=0
        for g in sorted(uniq):
            mol=Chem.MolFromSmiles(tab[g]) if g in tab and tab[g] not in ('nan','None','') else None
            if mol is None:continue
            valid+=1
            for name,func in fields.items():
                try:vals[name][g]=float(func(mol))
                except Exception:pass
        for key,v in vals.items():
            fmap['rd_'+key]=np.array([v.get(str(g),np.nan) for g in groups],dtype=float)
        return fmap,{'status':'ok','valid_polymer_smiles':valid,'total_polymers':len(uniq),
                     'caution':'SMILES with polymer attachment wildcards give repeat-unit proxies, not whole-chain physical measurements'}

    return SimpleNamespace(chem_features=chem_features)

def pool(A, inv, n):
    A=np.asarray(A,float)
    return np.stack([np.divide(np.where(np.isfinite(A[inv==i]),A[inv==i],0.).sum(0),
                                np.isfinite(A[inv==i]).sum(0),
                                out=np.full(A.shape[1],np.nan),where=np.isfinite(A[inv==i]).sum(0)>0)
                     for i in range(n)])

EPS=1e-12

BANDS=[(650,900),(900,1200),(1200,1500),(1500,1800),(1800,2200),(2200,2500),(2500,2800),(2800,3100),(3100,3600),(3600,4000)]

FEATURES=['Area','Height','Centroid','RMS width','Asymmetry','Peak count','Peak position','FWHM','Left area fraction']

CORE=['Area','Height','Centroid','Left area fraction','RMS width','Asymmetry']

FULL=CORE+['FWHM','Peak position','Peak count']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def extract(w,y,lo,hi,baseline):
    out=np.full(len(FEATURES),np.nan);m=(w>=lo)&(w<=hi);x=w[m];v=y[m]
    if len(x)<8 or w[0]>lo or w[-1]<hi:return out,False,np.nan
    step=float(np.median(np.diff(x)))
    if step<=0 or np.max(np.diff(x))>max(3*step,.15*(hi-lo)):return out,False,step
    x=np.r_[lo,x[(x>lo)&(x<hi)],hi];v=np.interp(x,w,y)
    n=max(2,int(np.ceil(.1*len(x))))
    if baseline=='endpoint':
        xl,xr=np.median(x[:n]),np.median(x[-n:]);yl,yr=np.median(v[:n]),np.median(v[-n:]);base=yl+(yr-yl)*(x-xl)/(xr-xl)
    else:
        base=np.full_like(v,np.quantile(v,.1))
    raw=v-base;b=np.maximum(raw,0);height=float(b.max());area=float(trapezoid(b,x));out[:2]=area,height
    dd=np.diff(raw,n=2);noise=1.4826*np.median(np.abs(dd-np.median(dd)))/np.sqrt(6) if len(dd) else 0.
    peaks,props=find_peaks(b,prominence=max(.1*height,3*noise,EPS));out[5]=len(peaks)
    if height<=max(3*noise,EPS) or area<=EPS or not len(peaks):return out,True,step
    z=(x-lo)/(hi-lo);mu=trapezoid(z*b,x)/area;var=trapezoid((z-mu)**2*b,x)/area;sd=np.sqrt(max(var,0));out[2]=lo+mu*(hi-lo);out[3]=sd*(hi-lo)
    if sd>EPS:out[4]=trapezoid(((z-mu)/sd)**3*b,x)/area
    midpoint=(lo+hi)/2;left=x<midpoint;xx=np.r_[x[left],midpoint];bb=np.r_[b[left],np.interp(midpoint,x,b)];out[8]=trapezoid(bb,xx)/area
    p=int(peaks[np.argmax(props['prominences'])]);out[6]=x[p]
    half=b[p]/2;ll=np.flatnonzero(b[:p]<=half);rr=np.flatnonzero(b[p+1:]<=half)
    if len(ll) and len(rr):
        l=int(ll[-1]);r=int(p+1+rr[0]);xl=x[l]+(half-b[l])*(x[l+1]-x[l])/max(b[l+1]-b[l],EPS);xr=x[r-1]+(b[r-1]-half)*(x[r]-x[r-1])/max(b[r-1]-b[r],EPS);width=xr-xl
        if width>=3*step:out[7]=width
    return out,True,step

def load(a):
    j=json.loads(a.input_1a.read_text(encoding='utf-8-sig'));s=j['source'];c=j['cohort']
    if j['experiment']!='5_latent_1a_data_space_audit' or j['target']!=a.target or s['mode']!='fresh_from_original_sources' or s['historical_result_files_read']!=[]:raise ValueError('Require fresh 5_latent 1a JSON')
    if j['parameters']['preprocess']!='raw':raise ValueError('3a requires raw-signal 1a input for comparison with native fine FTIR')
    ids=np.array(c['item_ids'],str);ix=np.array(c['common_indices'],int);y=np.array(c['actual_log10_barrer'],float)
    if len(set(ids))!=len(ids) or len(set(ix))!=len(ix) or np.any((ix<0)|(ix>=len(ids))) or ids[ix].tolist()!=c['common_item_ids'] or y.shape!=(len(ids),) or not np.isfinite(y[ix]).all():raise ValueError('Invalid 1a Item/target alignment')
    A={};names={};grid=np.array(j['FTIR_grid_cm1'],float)
    names['FTIR full']=[f'{v:.8g}' for v in grid]
    names['RDKit']=s['RDKit_names']
    names['Chain']=s['chain']['geometry_names']+s['chain']['topology_names']
    for k in ['FTIR','RDKit','Polymer','Chain']:
        v=np.array(j['reconstructed_Item_blocks'][k],float)
        if v.shape!=(len(ids),j['coverage'][k]['raw_dim']) or np.isinf(v).any():raise ValueError('Invalid block: '+k)
        A['FTIR full' if k=='FTIR' else k]=v[ix]
    names['Polymer']=[f'emb_{i}' for i in range(A['Polymer'].shape[1])]
    if any(len(names[k])!=v.shape[1] for k,v in A.items()):raise ValueError('Feature name mismatch')
    roots=[a.input_dir] if a.input_dir else [a.root/'2_spec_stage1_reproduction',Path(s['Bath_root']),a.root/'2_spec_stage0_preparation',a.root]
    base=next((r.resolve() for r in roots if (r/'data/bath1709/Dataset.csv').is_file() and (r/'data/bath1709/graphs.csv').is_file() and (r/'sources/ftir_prior/data').is_dir()),None)
    if base is None:raise FileNotFoundError('Original Bath data not found; use --input-dir')
    for fn,key in [('Dataset.csv','Dataset_sha256'),('graphs.csv','graphs_sha256')]:
        # Snapshot built on Windows; Git stores the metadata tables with LF.
        raw=(base/'data/bath1709'/fn).read_bytes()
        win=raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
        if s[key] not in {hashlib.sha256(x).hexdigest() for x in (raw,win)}:
            raise ValueError('Source changed since 1a: '+fn)
    sid=np.array(s['spectrum_ids'],int);inv=np.array(c['spectrum_to_Item_index'],int)
    if inv.shape!=sid.shape or np.any((inv<0)|(inv>=len(ids))):raise ValueError('Invalid spectrum mapping')
    rows=[];seen=set();seen_sid={};duplicates=[];counts={k:0 for k in ids[ix]}
    for si,ii in zip(sid,inv):
        k=ids[ii]
        if k not in counts:continue
        if si in seen_sid and seen_sid[si]!=k:raise ValueError(f'Spectrum ID {si} maps to multiple Items')
        seen_sid[si]=k
        f=base/'sources/ftir_prior/data'/f'{si}.csv';digest=sha(f)
        if digest!=s['spectra_sha256'][str(si)]:raise ValueError(f'Native spectrum {si} changed since 1a')
        v=np.loadtxt(f,delimiter=',',ndmin=2)
        if v.shape[1]<2:raise ValueError(f'Invalid native spectrum {si}')
        v=v[np.argsort(v[:,0]),:2]
        if not np.isfinite(v).all() or np.any(np.diff(v[:,0])<=0):raise ValueError(f'Invalid native grid {si}')
        key=(k,hashlib.sha256(np.where(v==0,0.,v).astype('<f8').tobytes()).hexdigest())
        if key in seen:duplicates.append({'Item':k,'spectrum_id':int(si)});continue
        seen.add(key);counts[k]+=1;rows.append((k,int(si),v[:,0].astype(float),v[:,1].astype(float)))
    canon={str(r['Item']):r['canonical_psmiles'] for r in s['chain']['Item_audit']}
    groups=np.array([canon.get(k) or 'Item:'+k for k in ids[ix]],str)
    source={'mode':'fresh_from_original_sources','input_1a':{'path':str(a.input_1a.resolve()),'sha256':sha(a.input_1a)},'Bath_root':str(base),'historical_result_files_read':[],'native_ftir_duplicates_skipped':duplicates,'native_ftir_distinct_counts_per_Item':counts,'native_extractor_reference':'5_latent_1e2_fine_spectral_decomposition.py | extract() logic reproduced exactly','native_extractor_source_sha256':EXTRACT_SOURCE_SHA}
    return ids[ix],y[ix],groups,A,names,rows,float(j['parameters']['min_column_coverage']),source

def fine_blocks(ids,rows,a):
    F=np.array([[extract(w,y,*b,a.baseline)[0] for b in BANDS] for k,s,w,y in rows]);ri=np.array([r[0] for r in rows]);M=[];N=[]
    for k in ids:
        v=F[ri==k]
        if not len(v):raise ValueError('Missing native spectra for '+k)
        n=np.isfinite(v).sum(0)
        with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);m=np.nanmedian(v,axis=0)
        m[n<max(1,int(np.ceil(len(v)*a.min_replicate_fraction)))]=np.nan;M.append(m);N.append(n)
    M=np.array(M);N=np.array(N);out={};names={}
    for k,fs in [('FTIR fine_core',CORE),('FTIR fine_full',FULL)]:
        idx=[FEATURES.index(f) for f in fs];out[k]=M[:,:,idx].reshape(len(ids),-1);names[k]=[f'{lo}-{hi} | {f}' for lo,hi in BANDS for f in fs]
    return out,names,M,N

EXTRACT_SOURCE_SHA='6dcec0440d024302a9b5bf240298cd591c39a8a2cee3ba02e0063444f3000c19'
