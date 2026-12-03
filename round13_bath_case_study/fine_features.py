"""Replicate-level narrow-window features on the existing Bath spectral grid."""
from pathlib import Path
import sys
import numpy as np
from scipy.signal import savgol_filter
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'round11_latent_directions'),str(ROOT/'round7')]
import directions as d
from replicate_kernels import raw_spectra

BANDS={'1120':(1120,1200),'1740':(1740,1800),'3200':(3200,3400),'parent_CO':(1710,1760)}
FAMILIES={'strength':['raw_level','positive_area','peak_height'],
          'position_width':['centroid','rms_width','apex_position'],
          'shape':['imbalance','edge_fraction','signed_area'],
          'baseline':['baseline_level','baseline_slope']}
FEATURES=sum(FAMILIES.values(),[])
PRIMARY=['1120','1740','3200']

def strip(w,x,a,b):
    s=(w>=a)&(w<=b);z=w[s]; Y=x[:,s]
    l=(w>=a-26)&(w<=a-10);r=(w>=b+10)&(w<=b+26)
    assert (l.sum()>=2 and r.sum()>=2 and len(z)>=8)
    L=x[:,l].mean(1); R=x[:,r].mean(1)
    a0=w[l].mean();a1=w[r].mean()
    return z,Y,L[:,None]+(R-L)[:,None]*((z-a0)/(a1-a0))[None,:],(R-L)/(a1-a0)*100

def feature_matrix(X,w,a,b):
    X=savgol_filter(X,5,2,axis=1)
    z,Y,B,slope=strip(w,X,a,b); q=Y-B; P=np.maximum(q,0)
    # Integrate on the known grid. Scale area by span to avoid artificial
    # dependence on window point count; do not claim resolution below grid.
    eps=1e-8
    den=np.maximum(P.sum(1),eps)
    centroid=(P@z)/den
    rms=np.sqrt(np.sum(P*(z[None,:]-centroid[:,None])**2,axis=1)/den)
    left=P[:,z<(a+b)/2].sum(1)
    edge=P[:,(z<a+.2*(b-a))|(z>b-.2*(b-a))].sum(1)/den
    j=P.argmax(1)
    h=P[np.arange(len(X)),j]
    good=(h>.004)&(P.mean(1)>.0015)
    interior=(j>0)&(j<len(z)-1)&good
    # An apex recorded at a boundary is not a measured peak position.
    return np.column_stack([Y.mean(1),P.mean(1),h,
                            np.where(good,centroid,np.nan),np.where(good,rms,np.nan),np.where(interior,z[j],np.nan),
                            np.where(good,1-2*left/den,np.nan),np.where(good,edge,np.nan),q.mean(1),B.mean(1),slope])

def aggregate(F,row,n):
    D=np.full((len(n),F.shape[1]),np.nan); V=D.copy()
    for k,num in enumerate(n):
        v=F[row==k]
        for j in range(v.shape[1]):
            p=v[:,j];p=p[np.isfinite(p)]
            if len(p)<(num+1)//2:continue
            a,b,c=np.quantile(p,[.25,.5,.75]);D[k,j]=b
            if len(p)>=2:V[k,j]=c-a
    return D,V

def data(src):
    X,y,g,ids,w,names,_=d.load(src)
    S,row,_,n,audit=raw_spectra(src,X,y,g,ids,w)
    fine={};spread={};raw={}
    for k,(a,b) in BANDS.items():
        raw[k]=feature_matrix(S,w,a,b)
        fine[k],spread[k]=aggregate(raw[k],row,n)
    # Intra-Item IQR is descriptive (could mix processing and repeatability).
    diag={}
    for k,(a,b) in BANDS.items():
        D=fine[k];V=spread[k]; alt=feature_matrix(X['full'],w,a,b)
        def cor(A,B):
            ix=np.isfinite(A)&np.isfinite(B)
            return float(d.spearmanr(A[ix],B[ix]).statistic) if ix.sum()>5 and np.ptp(A[ix])>0 and np.ptp(B[ix])>0 else None
        diag[k]={f:{'available_items':int(np.isfinite(D[:,j]).sum()),
                    'grid_n':int(np.sum((w>=a)&(w<=b))),
                    'median_within_Item_IQR':float(np.nanmedian(V[:,j])),
                    'between_Item_IQR':float(np.nanquantile(D[:,j],.75)-np.nanquantile(D[:,j],.25)),
                    'rho_replicate_medians_vs_features_from_Item_mean_spectrum':cor(D[:,j],alt[:,j])} for j,f in enumerate(FEATURES)}
    return X,y,g,ids,w,names,fine,spread,diag
