"""Strictly named reference polymer spectra for cross-source supervision."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.signal import savgol_filter
import rdata
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'round10_ftir_pretrain'),str(ROOT/'round7')]
from prepare import SHA,URL,features,norm,load,pe
from replicate_kernels import raw_spectra
from threadpoolctl import threadpool_limits

# Identity denotes nominal repeat chemistry, not the same batch, grade, tacticity,
# molecular weight, treatment, or specimen. No family/mixture proxy labels admitted.
IDENT={
 'PE':['poly(ethylene)'],
 'PP':['poly(propylene)'],
 'PS':['polystyrene','poly(styrene)'],
 'PVC':['poly(vinyl chloride)'],
 'PET':['poly(ethylene terephthalate)'],
 'PMMA':['poly(methyl methacrylate)'],
 'PTFE':['poly(tetrafluoroethylene)'],
 'PA6':['nylon 6 - poly(caprolactam)','poly(caprolactam)'],
 'PA66':['nylon 6,6 - poly(hexamethylene adipamide)','poly(hexamethylene adipamide)'],
 'PVA':['poly(vinyl alcohol)'],
 'PLA':['polylactic acid','poly(lactic acid)'],
 'PVAc':['poly(vinyl acetate)'],
 'PAN':['poly(acrylonitrile)','polyacrylonitrile'],
 'POM':['poly(oxymethylene)','polyoxymethylene'],
 'PCL':['polycaprolactone','poly(caprolactone)'],
 'PBT':['poly(butylene terephthalate)'],
 'PEG':['poly(ethylene glycol)','poly(ethylene oxide)'],
 'PVDF':['poly(vinylidene fluoride)'],
 'Cellulose acetate':['cellulose acetate'],
 'PDMS':['polydimethylsiloxane','poly(dimethylsiloxane)'],
}
SOURCE={'aline carvalho','flopp, de frond et al. 2021','hpu polymer kit 1.0','julia, davidson',
        'microplastix','primpke et al. 2018','rachel kozloski','win cowger and sebastian primpke',
        'elise granek and kellie teague','chabuka et al. 2020'}
KEY={n:k for k,S in IDENT.items() for n in S}
MIN=3

def cells(id,src,mode):
    root=np.char.add(np.char.add(src,' | '),mode)
    G={}
    for a in np.unique(id):
        G[a]={}
        for s in np.unique(root[id==a]):
            q=(id==a)&(root==s)
            if int(q.sum())>=MIN:G[a][s]=np.flatnonzero(q)
    return G

def audit_counts(id,src,mode):
    return {a:{t:len(z) for t,z in K.items()} for a,K in cells(id,src,mode).items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['source','rds','out']:p.add_argument('--'+key,type=Path,required=True)
    A=p.parse_args()
    assert pe.sha(A.rds)==SHA
    ft=rdata.read_rds(A.rds)['ftir']
    m=ft['metadata']; s=np.asarray(ft['spectra']).T; w=ft['wavenumber']
    Y,y,g,ids,w0,_,_=load(A.source)
    mask=(w0>=830)&(w0<=3360)
    W=w0[mask]
    key=lambda k:m[k].fillna('').astype(str).str.lower().str.strip()
    names=key('material'); identity=names.map(KEY).fillna('')
    library=key('library_name'); mode=key('instrument_mode'); unit=key('intensity_units')
    known=unit.isin(['a','abs','absorbance'])
    candidates=(identity!='')&library.isin(SOURCE)&key('material_type').eq('plastic')&~mode.isin(['reflection','reflectance','specular reflectance'])&(known|unit.eq(''))
    # Raw snapshot is standardized to absorbance. Source instrument_mode is
    # descriptive only: an unknown entry is kept as unknown, never inferred.
    data=[]; meta=[]
    for i in np.flatnonzero(candidates):
        r=s[i]; good=np.isfinite(r); x=w[good]
        if len(x)<int((W[-1]-W[0])/6*.95) or x[0]>W[0] or x[-1]<W[-1] or np.diff(x[(x>=W[0]-20)&(x<=W[-1]+20)]).max(initial=0)>30: continue
        v=np.interp(W,x,r[good]); lo,mid,hi=np.quantile(v,[.01,.5,.99])
        if hi-lo<1e-9 or hi-mid<(.35 if known.iat[i] else 1.1)*(mid-lo):continue
        data.append(v);meta.append((identity.iat[i],library.iat[i],mode.iat[i] or 'unknown'))
    arrays=features(np.stack(data));I,L,M=np.array(meta).T
    with threadpool_limits(2):
        raw,*_=raw_spectra(A.source,Y,y,g,ids,w0)
        ref=features(np.vstack([raw,Y['full']])[:,mask])
        diff=lambda v:norm(savgol_filter(v,11,2,deriv=1,axis=-1))
        bath_close=np.full(len(arrays),False)
        DD=diff(ref)
        for i in range(0,len(arrays),512):
            H=arrays[i:i+512]
            z=((H@ref.T/H.shape[1]>=.995)&(diff(H)@DD.T>=.98)).any(1)
            bath_close[i:i+len(H)]=z
        duplicate=np.full(len(arrays),False)
        for k in np.unique(I):
            j=np.flatnonzero((I==k)&~bath_close); F=arrays[j]; V=diff(F)
            for b in range(0,len(j),512):
                h=np.arange(b,min(b+512,len(j)))
                # Keep earlier entry in this pinned snapshot. A conservative near
                # duplicate test; high similarity by itself never implies same specimen.
                z=(F[h]@F.T/F.shape[1]>=.9995)&(V[h]@V.T>=.997)
                z&=(L[j[h],None]!=L[j][None,:])&(h[:,None]>np.arange(len(j))[None,:])
                duplicate[j[h]]=z.any(1)
        use=~(bath_close|duplicate)
    audit={'snapshot_url':URL,'sha256':SHA,'nominal_name_allowlist':IDENT,
           'candidate_name_source_mode_rows':int(candidates.sum()),'n_before_near_duplicate_checks':len(arrays),
           'n_Bath_individual':len(raw),'n_Bath_Item_means':len(y),'n_Bath_candidate_overlap':int(bath_close.sum()),
           'n_external_cross_library_near_copies':int(duplicate.sum()),'n_after_screens':int(use.sum()),
           'waveminmaxN':[W[0],W[-1],len(W)],'min_rows_per_identity_source_mode_cell':MIN,
           'all_after_screens_nominal_counts':{k:int(np.sum(I[use]==k)) for k in IDENT},
           'kept_cell_counts':audit_counts(I[use],L[use],M[use])}
    print(json.dumps(audit,indent=1),flush=True)
    np.savez_compressed(A.out,ftir=arrays[use],identity=I[use],source=L[use],mode=M[use],wave=W,
                        audit=json.dumps(audit))

if __name__=='__main__':main()
