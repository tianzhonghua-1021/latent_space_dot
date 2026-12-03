"""Extract eligible measured polymer spectra from a fixed Open Specy snapshot."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import rdata
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits
from transfer import features,load,pe

VERSION='LMOcxnkXhqXG_vVdXLY33smJXI9jtMK1'
URL=f'https://d2jrxerjcsjhs7.cloudfront.net/raw.rds?versionId={VERSION}'
SHA='a33fef1a8a18fb586811aaae7b0854190651fc362a7270ba730b3f3db2b2575b'

def norm(A):
    return A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-10)

def clean(x,w,m,X,w0,window=(830,3360)):
    assert len(m)==len(x) and x.shape[1]==len(w)
    assert np.all(np.diff(w)>0)
    key=lambda k:m[k].fillna('').astype(str).str.lower().str.strip()
    lib=key('library_name'); mode=key('instrument_mode'); unit=key('intensity_units'); label=key('material_class')
    plastic=key('material_type').eq('plastic')
    observed=~lib.str.contains(r'gicquel|bath',regex=True)
    if 'spectrum_origin' in m:
        observed&=~key('spectrum_origin').str.contains(r'computed|synthetic|simulat',regex=True)
    # Require known absorbance orientation. All entries are in the public
    # distribution; no spectra, derived embeddings or weights are published.
    license=key('license')
    # The published library recipe converts to absorbance before assembling raw.rds.
    # For unlabelled units, require distinctly positive-going peaks as an extra check.
    known=unit.isin(['a','absorbance','abs'])
    absorb=known|unit.eq('')
    nonrefl=~mode.isin(['reflection','reflectance','specular reflectance'])
    qc=plastic&observed&nonrefl&absorb&(label!='')&(lib!='')
    rows=[]; labels=[]; libs=[]; licenses=[]; metas=[]
    select=(w0>=window[0])&(w0<=window[1])
    W=w0[select]; 
    for i in np.flatnonzero(qc):
        val=x[i]; good=np.isfinite(val)
        f=w[good]
        if len(f)<int((W[-1]-W[0])/6*.95) or f.min()>W[0] or f.max()<W[-1] or np.diff(f[(f>=W[0]-20)&(f<=W[-1]+20)]).max(initial=0)>30:continue
        a=np.interp(W,f,val[good]); q=np.quantile(a,[.01,.5,.99])
        if q[2]-q[0]<1e-9 or q[2]-q[1]<(.35 if known.iat[i] else 1.1)*(q[1]-q[0]):continue
        rows.append(a); labels.append(label.iat[i]); libs.append(lib.iat[i]);licenses.append(license.iat[i] or 'not specified per spectrum'); metas.append(i)
    A=features(np.array(rows)); label,lib,license=map(np.array,(labels,libs,licenses))
    # Exact and near-copy screen against the *mean* benchmark spectra: guard
    # against sharing scans, not a proof of disjoint exact repeat units.
    B=features(X[:,select]); r=A@B.T/A.shape[1]
    diff=lambda x:norm(savgol_filter(x,11,2,deriv=1,axis=-1))
    rd=diff(A)@diff(B).T
    overlap=((r>=.995)&(rd>=.98)).any(1)
    keep=np.flatnonzero(~overlap)
    _,u=np.unique(np.round(A[keep],4),axis=0,return_index=True)
    ret=keep[np.sort(u)]
    def counts(a):
        k,n=np.unique(a,return_counts=True)
        return dict(zip(k,n.tolist()))
    audit={'url':URL,'sha256':SHA,'n_raw_ftir_rows':len(x),'n_plastic_flag':int(plastic.sum()),
           'candidate_nonreflection':int(qc.sum()),
           'n_windows_pass':len(A),'n_overlap_screened':int(overlap.sum()),'n_near_identical_rounded_duplicates':len(keep)-len(ret),
           'n_used':len(ret),'n_material_classes':len(set(label[ret])),'n_libraries':len(set(lib[ret])),
           'n_named_material_labels_in_used_rows':int(m.iloc[np.array(metas)[ret]].material.nunique()) if 'material' in m else None,
           'sources':counts(lib[ret]),'material_classes':counts(label[ret]),'per_spectrum_license':counts(license[ret]),
           'wave_min_max_n':[float(W[0]),float(W[-1]),len(W)],'overlap_exclusion_thresholds':[.995,.98],
           'overlap_limit':'Whole-Bath X only used to exclude near-copies (no y); repeat-unit identities not provably disjoint.'}
    return A[ret],label[ret],W,audit

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('source','rds','out'):cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--window',nargs=2,type=float,default=(830,3360))
    a=cli.parse_args()
    assert pe.sha(a.rds)==SHA
    d=rdata.read_rds(a.rds)['ftir']
    X,_,_,_,w,_,_=load(a.source)
    with threadpool_limits(2):
        A,l,g,audit=clean(np.asarray(d['spectra']).T,d['wavenumber'],d['metadata'],X['full'],w,a.window)
    print(audit,flush=True)
    np.savez_compressed(a.out,spectra=A,labels=l,w=g,audit=json.dumps(audit))
if __name__=='__main__':
    main()
