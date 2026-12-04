"""Render the one 600-DPI Atlas 04 evidence figure from panel_data.json."""
import json
import os
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import PercentFormatter

P=Path(os.environ.get('ATLAS_STAGE_OUT', Path(__file__).resolve().parents[3]/'atlas04'))
Z=json.loads((P/'atlas04.json').read_text())
A,B=(Z['tests'][m] for m in ('strict','strict_alt'))
M=(A,B); lab=['Strict A','Strict B']
C=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
cl=[C[0],C[3]];meth=Z['readout_order'];reprs=Z['representation_order']
plt.rcParams.update({'font.family':'Arial' if any(x.name=='Arial' for x in font_manager.fontManager.ttflist) else 'Liberation Sans',
                     'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(3,4,figsize=(16.8,10.2),layout='constrained')
fig.suptitle('POLYMER DIRECTION ATLAS  /  04   |   What limits prediction on new chemistry?',fontsize=15,fontweight='bold')
def panel(i,t):
    x=axs.ravel()[i];x.set_title(f'{chr(97+i)}   {t}',loc='left',pad=8,fontsize=10,fontweight='bold')
    return x
def leg(x): x.legend(frameon=False,fontsize=7)
def forest(x,labels,rows,xlabel,ci='CI95',legend=False):
    for j,Q in enumerate(rows):
        y=np.arange(len(labels))+(j-.5)*.25;a=np.array([r[ci] for r in Q]); x.hlines(y,a[:,0],a[:,1],lw=1.2,color=cl[j])
        x.scatter([r['delta'] for r in Q],y,marker='os'[j],c=cl[j],s=16,zorder=3,label=lab[j])
    x.set_yticks(range(len(labels)),labels,fontsize=7.4);x.invert_yaxis();x.axvline(0,color='#79899a',ls='--',lw=.8);x.set_xlabel(xlabel)
    if legend:leg(x)
for i,Q in enumerate(M):
    x=panel(i,lab[i]+': representation × readout')
    grid=np.array([[Q['metrics'][r+'|'+s]['R2'] for s in meth] for r in reprs])
    im=x.imshow(grid,cmap='Blues',vmin=.33,vmax=.70,aspect='auto')
    x.set_xticks(range(len(meth)),['Linear','Add RBF','Joint RBF','Add Q2','Joint Q2'],rotation=25,ha='right')
    x.set_yticks(range(len(reprs)),['5 supervised','15 supervised','40 supervised','40 PCA','Untruncated'])
    for j in range(len(reprs)):
        for k in range(len(meth)):x.text(k,j,f'{grid[j,k]:.3f}',ha='center',va='center',color='white' if grid[j,k]>.55 else '#17283d',fontsize=8)
x=panel(2,'Matched representation tests')
ksel=['Full vs 5 linear','40 vs 5 linear','40 vs 5 additive RBF','40 PCA vs supervised',
      'Full additive RBF vs linear','Full joint vs additive RBF','Full joint vs additive degree-2']
forest(x,['Full vs 5 · lin.','40 vs 5 · lin.','40 vs 5 · RBF','PCA vs superv. · 40','Add RBF vs lin. · full',
        'Joint vs add RBF · full','Joint vs add Q2 · full'],[[Q['contrasts']['main'][k] for k in ksel] for Q in M],
       'ΔR² (pairwise 95% CI)',legend=True)
x=panel(3,'Fitting is not generalization')
ks=['axes5|linear','full|linear','full|addRBF','full|jointRBF','nested']
for j,Q in enumerate(M):
    for i,k in enumerate(['Fit','Inner CV','Outer']):
        y=np.arange(len(ks))+(j-.5)*.3+(i-1)*.06
        x.scatter([Q['fit_gaps'][k][i] for k in ks],y,c=cl[j],marker='^so'[i],s=[16,14,19][i],
                  label=k if j==0 else None,alpha=.9)
x.set_yticks(range(len(ks)),['5-linear','Full linear','Full add RBF','Full joint RBF','Nested choice']);x.invert_yaxis()
x.set_xlabel(r'RMSE (log$_{10}$ Barrer)');leg(x)
x=panel(4,'Trees and Huber, same inputs')
keys=[r+'|'+m for r in ('axes5','axes40','full') for m in (('Huber',) if r=='full' else ('ExtraTrees','HistGB','Huber'))]
forest(x,[k.replace('|',' · ').replace('axes','') for k in keys],[[Q['readout_stress']['matched_contrasts'][k] for k in keys] for Q in M],
       'ΔR² vs matched Ridge (pairwise 95% CI)')
x=panel(5,'Same test set, more training groups')
for j,Q in enumerate(M):
    for i,k in enumerate(('linear','addRBF')):
        df=list(Q['learning'][k].values()); x.plot([r['counts_mean'][1] for r in df],
            [r['R2'] for r in df],marker='os'[j],ls=['-','--'][i],ms=4,color=cl[j],label=lab[j]+' '+k)
x.set_xlabel('Training chemical clusters (mean)');x.set_ylabel('Held-out R²');leg(x)
x=panel(6,'Similarity helps define the domain')
for i,Q in enumerate(M):
    k0=Q['AD']['quartile_distance'];y=Q['AD']['error']['R11']['quartile_MAE'];y1=Q['AD']['error']['R11_tri']['quartile_MAE']
    x.plot(k0,y,marker='os'[i],c=cl[i],label=lab[i]+' R11');x.plot(k0,y1,marker='os'[i],c=cl[i],ls=':',label=lab[i]+' triangles')
x.set_xlabel('Nearest train Morgan distance (quartile mean)');x.set_ylabel(r'MAE (log$_{10}$ Barrer)');leg(x)
x=panel(7,'Same size: diversity vs random')
fs=['0.4','0.6','0.8'];rkeys=[(f,k) for f in fs for k in ('linear','addRBF')]
rows=[[{'delta':Q['matched_cover'][f]['models'][k]['delta_R2_diverse_minus_random'],
        'CI95':Q['matched_cover'][f]['models'][k]['delta_CI95']} for f,k in rkeys] for Q in M]
forest(x,[f'{float(f):.0%} · {k}' for f,k in rkeys],rows,'ΔR² (train-only maximin minus random)')
x=panel(8,'R11: error and item concentration')
for i,Q in enumerate(M):
    y=Q['AD']['error']['R11'];vv=[Q['AD']['extreme_n']/Z['n'],y['extreme_SSE'],y['worst_cluster_SSE'],
                                  Q['repeat_structure']['same_structure_oracle_error_share_of_R11']]
    x.bar(np.arange(len(vv))+(i-.5)*.33,vv,.31,color=cl[i],label=lab[i])
x.set_xticks(range(4),['Extreme\nitems','Their\nSSE','Worst\ncluster SSE','Repeated-unit\nconflict'],fontsize=8)
x.yaxis.set_major_formatter(PercentFormatter(1));x.set_ylabel('Share of items or R11 SSE');leg(x)
x=panel(9,'Threshold requires less error')
for i,Q in enumerate(M):
    y=Q['sse_budget'];vals=[y['R11'],y['target_R2_0p70']]
    x.bar(np.arange(2)+(i-.5)*.33,vals,.29,color=cl[i],label=lab[i])
    x.text((i-.5)*.33,y['R11']+2,f"−{y['fraction_R11']:.0%}",ha='center',fontsize=7.5,color=cl[i])
x.set_xticks(range(2),['Locked R11','Budget for R²=.70']);x.set_ylim(0,80);x.set_ylabel('Held-out squared error total');leg(x)
x=panel(10,'Feature swaps at full dimension')
dk=list(A['contrasts']['descriptors'])
forest(x,[k.replace('rawFine_triChain','Raw Fine + triangles').replace('rawFine','Raw Fine').replace('triChain','Triangles') for k in dk],
       [[Q['contrasts']['descriptors'][k] for k in dk] for Q in M],'ΔR² vs unchanged inputs (pairwise CI)')
x=panel(11,'Locked baselines and triangle test')
ks=['atlas02','nested','R11','R11_tri']
for j,Q in enumerate(M):
    y=np.arange(len(ks))+(j-.5)*.22;rr=[Q['metrics'][k] for k in ks];ww=np.array([r['CI95'] for r in rr])
    x.hlines(y,ww[:,0],ww[:,1],color=cl[j],lw=1.2)
    x.scatter([r['R2'] for r in rr],y,c=cl[j],marker='os'[j],s=19,label=lab[j])
x.axvline(.70,ls='--',lw=.8,color='#79899a')
x.set_yticks(range(len(ks)),['Five-to-one','Nested choice','R11','R11 triangles']);x.invert_yaxis()
x.set_xlabel('Held-out R² (marginal 95% CI)');leg(x)
fig.savefig(P/'atlas04.png',dpi=600,facecolor='white')
