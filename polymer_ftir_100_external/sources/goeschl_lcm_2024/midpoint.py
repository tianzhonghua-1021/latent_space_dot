import numpy as np
def fit_mid(x,y,lo,hi):
 f=[]
 for a,b in (lo,hi):
  m=(a<=x)&(x<=b);f.append(np.polyfit(x[m],y[m],1))
 m=(x>=lo[1]) & (x<=hi[0])
 t=x[m]; d=y[m]-.5*(np.polyval(f[0],t)+np.polyval(f[1],t))
 i=np.flatnonzero((d[:-1]<0)&(d[1:]>=0))
 if len(i)!=1:return None
 j=int(i[0]);p=t[j]+(t[j+1]-t[j])*(-d[j])/(d[j+1]-d[j])
 return round(float(p),3),round(float(np.polyval(f[1],p)-np.polyval(f[0],p)),5)

if __name__=='__main__':
    import json,io,zipfile
    from pathlib import Path
    p=Path(__file__).parent
    with zipfile.ZipFile(p/'supporting_dsc.zip') as z:
        for row in json.loads((p/'midpoint_check.json').read_text()):
            x,y=np.loadtxt(io.BytesIO(z.read(row['key']+'_heat2.csv')),delimiter=',').T
            t,step=fit_mid(x,y,*row['baselines'])
            assert round(t,1)==row['tg_C']
            print(row['key'], t, step)
