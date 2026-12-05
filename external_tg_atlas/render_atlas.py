"""Render one summary PNG per completed Atlas experiment from its JSON output."""
import argparse, io, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
from PIL import Image
C=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False})
EPS=1e-9
def metrics(f,selected,key='R2',ci='CI95'):
    M=f['metrics']
    return {k:(M[k][key],M[k].get(ci)) for k in selected if k in M and key in M[k]}
def measures(J,selected,key='delta',ci='CI95'):
    return {k:(J[k][key],J[k].get(ci)) for k in selected if k in J and key in J[k]}
def bars(ax,d,name,label):
    d={k:(x,u) for k,(x,u) in d.items() if x is not None and np.isfinite(x)}
    if not len(d):
        ax.text(.5,.5,'Not available',ha='center',transform=ax.transAxes);ax.set_axis_off();return
    names=list(d);Y=np.arange(len(d));x=np.array([d[k][0] for k in names])
    for i,k in enumerate(names):
        ax.plot(x[i],Y[i],'o',color=C[i%len(C)],ms=6,zorder=4)
        u=d[k][1]
        if u is not None and all(t is not None and np.isfinite(t) for t in u):ax.hlines(Y[i],*u,color=C[i%len(C)],lw=2)
    ax.set_yticks(Y,names);ax.invert_yaxis();ax.axvline(0,color='#7f8791',lw=.9,ls=':')
    ax.set_title(name,loc='left');ax.set_xlabel(label);ax.grid(axis='x',alpha=.15)
    # Some legacy scores are dramatically negative; preserve every interval but
    # use a symmetric log x-axis so positive alternatives remain readable.
    ex=[z for v,u in d.values() for z in [v,*(u or [])] if z is not None and np.isfinite(z)]
    if min(ex)<-3 or max(ex)>4:
        ax.set_xscale('symlog',linthresh=.5,linscale=.9)
        lo,hi=ax.get_xlim()
        ax.xaxis.set_major_locator(FixedLocator([v for v in [-1000,-100,-10,-2,-.5,0,.5,1,2,10,100,1000] if lo<=v<=hi]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
        ax.set_xlabel(label+' (symlog for extremes)',fontsize=9)

def cover(ax,A,k,name,frac='coverage'):
    x=[];r=[];m=[]
    for q in A:
        x.append(q[frac]);r.append(q['R2'].get(k));m.append(q['MAE'].get(k))
    if not x or not any(z is not None for z in r):
        ax.set_axis_off();return
    ax.plot(x,r,'o-',color=C[3]);ax.axhline(0,color='#7f8791',lw=.9,ls=':')
    ax.set(xlabel='Fraction evaluated (closest groups first)',ylabel='Held-out R²',title=name)
    a=ax.twinx();a.plot(x,m,'s--',color=C[0],ms=4);a.set_ylabel('MAE (K)',color=C[0]);a.spines['right'].set_visible(True)
def adapt(j):
    s=j['stage']
    f,ax=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    if s==1:
        q=metrics(j,['r11','B','branch_jointR1','branch_separateR1','branch_joint5','branch_separate5','branch_pca5','branch_five_full'])
        labels=['R11','Historical Model B','Joint Ridge 1','Separate Ridge 1','Joint supervised 5','Separate supervised 5','PCA 5','Full coordinates']
        bars(ax[0],dict(zip(labels,q.values())), 'A  Model and coordinate comparison','Held-out R²')
        q=j['contrasts']
        dif={'Ridge 1':q['ridge_directions_branch']['1'],**{'PLS '+k:v for k,v in q['branch'].items()}}
        bars(ax[1],measures(dif,list(dif)), 'B  Joint minus separate, same dimension','ΔR² with 95% intervals')
        cover(ax[2],j['AD']['coverage'],'r11','C  Applicability domain (R11)')
    elif s==2:
        A=j['removal'];views=['FTIR','Fine','RDKit','Polymer','Chain']
        bars(ax[0],measures(A['frozen']['single'],views,ci='simultaneous_CI95'),'A  Remove without refitting','ΔR² versus all five')
        bars(ax[1],measures(A['refit']['single'],views,ci='simultaneous_CI95'),'B  Remove and refit','ΔR² versus all five')
        cover(ax[2],j['AD']['coverage'],'refit_31','C  Applicability domain (refit)')
    elif s==3:
        A=j['panels']['primary'] | j['panels']['followup']
        sel=['Fine|Intensity','Fine|Shape / position','Fine|Peak count','Chain|Contact triangles','Chain|Betti']
        bars(ax[0],measures({k:v['drop'] for k,v in A.items()},sel,ci='sim95'),'A  Feature-family removal','ΔR² after removal')
        bars(ax[1],measures({k:v['rescue'] for k,v in A.items()},sel),'B  Feature-family add-back','ΔR² versus no view')
        cover(ax[2],j['AD']['coverage'],'full','C  Applicability domain','fraction')
    elif s==4:
        bars(ax[0],metrics(j,['R11','atlas02','nested','full|linear','full|addRBF','full|jointRBF','axes5|linear','axes15|linear']), 'A  Capacity and bottleneck','Held-out R²')
        for i,(k,v) in enumerate(j['learning'].items()):
            x=list(v);ax[1].plot([float(a) for a in x],[v[a]['R2'] for a in x],'o-',color=C[i%len(C)],label=k)
        ax[1].axhline(0,color='#999',ls=':');ax[1].set(xlabel='Fraction of training groups',ylabel='Held-out R²',title='B  Learning curves')
        ax[1].legend(fontsize=8)
        cover(ax[2],j['AD']['coverage'],'R11','C  Applicability domain')
    elif s==8:
        q=j['contrast'];G=j['geometry']
        bars(ax[0],measures({k:v['increment'] for k,v in q.items()},list(q),'delta_r2','simultaneous95'),'A  Conditional contribution','ΔR² versus no block')
        bars(ax[1],{k:(v['cosine_median'],v['cosine_10_90']) for k,v in G.items()},'B  Joint–unimodal axis similarity','Cosine (median, 10–90%)')
        z=j['AD'];ax[2].plot(z['coverage'],z['overall_mae'],'o-',color=C[3])
        ax[2].set(xlabel='Fraction evaluated (closest groups first)',ylabel='MAE (K)',title='C  Applicability domain')
    else:
        bars(ax[0],metrics(j,['R11','no_fine','no_chain','triangles_only','betti_only','chain_masks_only'],'r2','r2_ci95'),'A  Whole-path removal and add-back','Held-out R²')
        q=j['contrasts'];show=['no_chain--R11','triangles_only--no_chain','triangles_only--R11','triangles_only--betti_only','chain_masks_only--no_chain']
        bars(ax[1],measures(q,show,'delta_r2','ci95_simultaneous_primary'),'B  Paired group comparisons','ΔR² with simultaneous intervals where defined')
        for i,k in enumerate(['R11','no_chain','triangles_only']):
            v=j['metrics'][k]['r2_seed'];ax[2].plot(np.arange(1,len(v)+1),v,'o-',label=k,color=C[i])
        ax[2].axhline(0,color='#999',ls=':');ax[2].set(xlabel='Group schedule',ylabel='Held-out R²',title='C  Across split schedules');ax[2].legend(fontsize=8)
    f.suptitle(f"External DSC Tg | Atlas {s:02d} | n = {j['n']}, {j['groups']} {j['split']} groups",fontsize=13)
    return f

def baseline(j):
    f,ax=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
    bars(ax[0],metrics(j,['train_mean','full|linear','full|rbf','fine|linear','full+fine|linear','full_shape+fine|linear','full_common_shape+fine|linear'],ci='CI95_R2'),'A  Across-study spectral predictions','Held-out R²')
    m=j['material'];ax[1].scatter([x['Tg_K'] for x in m],[x['prediction_K'] for x in m],c=C[3],s=16,alpha=.7)
    a,b=min(x['Tg_K'] for x in m),max(x['Tg_K'] for x in m)
    ax[1].plot([a,b],[a,b],':',c='#777');ax[1].set(xlabel='Measured Tg (K)',ylabel='Predicted Tg (K)',title='B  Held-out predictions')
    ad=j['AD'];ax[2].plot([x['coverage'] for x in ad],[x['MAE_K'] for x in ad],'o-',color=C[0]);ax[2].set(xlabel='Fraction evaluated (closest spectra first)',ylabel='MAE (K)',title='C  Applicability domain')
    f.suptitle(f"External DSC Tg | Spectra only | n = {j['n']}, {j['n_studies']} studies",fontsize=13);return f
def backmap(j):
    f,ax=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for i,k in enumerate(['chemistry','source']):
        m=j['tests'][k]['metrics']
        bars(ax[i],{n:(v['Q2'],v['CI95']) for n,v in m.items()},f"{'AB'[i]}  {k.title()} groups held out","Held-out spectrum Q²")
    f.suptitle('Predict measured FTIR from calculated structure (Tg not used)',fontsize=13);return f
def monomer(j):
    f,ax=plt.subplots(figsize=(8.6,4.2),layout='constrained')
    bars(ax,metrics(j,list(j['metrics']),ci='CI95_R2'),'Monomer-only sensitivity: matched held-out rows','Held-out R²')
    f.suptitle(f"External DSC Tg | {j['repeat_unit_rows']} repeat units + {j['named_monomer_proxy_rows']} monomer-only proxies | Chain excluded",fontsize=12)
    return f

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('jsons',nargs='+',type=Path);a=p.parse_args()
    for z in a.jsons:
        j=json.loads(z.read_text())
        if j.get('smoke') or j.get('status','complete')!='complete':continue
        f=adapt(j) if 'stage' in j else backmap(j) if 'tests' in j else monomer(j) if 'named_monomer_proxy_rows' in j else baseline(j)
        buf=io.BytesIO();f.savefig(buf,format='PNG',dpi=600,facecolor='white');plt.close(f)
        with Image.open(buf) as im:
            # Palette encoding preserves resolution while keeping GitHub previews small.
            im.convert('RGB').quantize(colors=96).save(z.with_suffix('.png'),dpi=(600,600),optimize=True)
if __name__=='__main__':main()
