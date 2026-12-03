"""Audit against all original Bath scans as a second check after Item means."""
import argparse
import json
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'round7')]
from prepare import norm,features
from replicate_kernels import raw_spectra,load
from threadpoolctl import threadpool_limits
from scipy.signal import savgol_filter
import numpy as np
def main():
    q=argparse.ArgumentParser()
    q.add_argument('--source',type=Path,required=True)
    q.add_argument('--corpus',type=Path,nargs='+',required=True)
    q.add_argument('--out',type=Path,required=True)
    a=q.parse_args()
    X,y,g,ids,w,_,_=load(a.source)
    with threadpool_limits(2):
        B,*_=raw_spectra(a.source,X,y,g,ids,w)
        out={}
        for p in a.corpus:
            C=np.load(p,allow_pickle=False)
            A=np.asarray(C['spectra'])
            Z=features(B[:,np.isin(w,C['w'])])
            d=lambda a:norm(savgol_filter(a,11,2,deriv=1,axis=1))
            V=d(Z)
            cc=[];counts=[];ii=[]
            for i in range(0,len(A),512):
                J=A[i:i+512];v=J@Z.T/J.shape[1];dv=d(J)@V.T
                cc.extend(v.max(1));both=(v>=.995)&(dv>=.98)
                counts.append(int(both.sum()))
                ii.extend((i+np.flatnonzero(both.any(1))).tolist())
            out[p.stem]={'n_external_spectra':len(A),'n_Bath_individual_spectra':len(B),
                         'nearest_full_spectral_cosine_q':np.quantile(cc,[.5,.9,.99,1]).tolist(),
                         'candidate_pairs_at_both_thresholds':sum(counts),'candidate_external_rows':len(ii)}
            if ii:
                ok=~np.isin(np.arange(len(A)),ii)
                info=json.loads(str(C['audit']));info['n_screened_against_individual_scans']=len(ii)
                info['n_before_individual_scan_screen']=info['n_used']; info['n_used']=int(ok.sum())
                info['material_classes_after_individual_scan_screen']={str(z):int((C['labels'][ok]==z).sum()) for z in np.unique(C['labels'][ok])}
                np.savez_compressed(p.with_name(p.stem+'_screened.npz'),spectra=A[ok],labels=C['labels'][ok],w=C['w'],
                                    audit=json.dumps(info))
        a.out.write_text(json.dumps(out,indent=1)+'\n')
        print(out)
if __name__=='__main__':main()
