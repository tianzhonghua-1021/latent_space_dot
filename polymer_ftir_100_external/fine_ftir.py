"""Endpoint-baseline FTIR descriptors from 5_latent 3a (same nine measurements per band)."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks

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
