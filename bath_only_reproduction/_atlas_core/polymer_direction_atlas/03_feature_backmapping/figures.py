"""Redraw the single aggregate figure, fully from panel_data.json."""
import os
from pathlib import Path
import json
import numpy as np
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import PercentFormatter

P=Path(os.environ.get('ATLAS_STAGE_OUT', Path(__file__).resolve().parents[3]/'atlas03'))
Z=json.loads((P/'atlas03.json').read_text())['tests']
Q=[Z[k] for k in ('strict','strict_alt')]
names=['Strict A','Strict B']
C=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
plt.rcParams.update({'font.family':'Arial' if any(x.name=='Arial' for x in font_manager.fontManager.ttflist) else 'Liberation Sans',
                     'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(3,4,figsize=(16.5,10.5),layout='constrained')
fig.suptitle('POLYMER DIRECTION ATLAS  /  03   |   Back to spectral features and oligomer geometry',
             fontsize=15,fontweight='bold')
def panel(i,title):
    x=axs.ravel()[i]
    x.set_title(f'{chr(97+i)}   {title}',loc='left',fontsize=10,fontweight='bold',pad=8)
    return x
def leg(x):x.legend(frameon=False,fontsize=7)
def labels(k):
    p,n=k.split('|')
    return (('Fine: ' if p=='Fine' else 'Chain: ')+n.replace('2.5-3.0A','2.5–3.0 Å'))
def forest(i,title,fam,metric,ci,xlabel):
    x=panel(i,title);F=Q[0]['panels'][fam]; keys=list(F)
    for j,S in enumerate(Q):
        rr=[S['panels'][fam][k][metric] for k in keys];y=np.arange(len(keys))+(j-.5)*.23
        a=np.array([r[ci] for r in rr]);color=C[[0,3][j]]
        x.hlines(y,a[:,0],a[:,1],color=color,lw=1.2)
        x.scatter([r['delta'] for r in rr],y,c=color,marker='os'[j],s=17,label=names[j],zorder=3)
    x.axvline(0,ls='--',color='#75869a',lw=.8)
    x.set_yticks(np.arange(len(keys)),[labels(k) for k in keys],fontsize=7.6)
    x.invert_yaxis();x.set_xlabel(xlabel)
    if i==1:leg(x)
    if metric=='gap':x.axvline(-.02,lw=.9,ls=':',color=C[5])
forest(0,'Frozen feature deletion','primary','frozen','CI95','ΔR² vs full (pointwise 95% CI)')
forest(1,'Refit after family deletion','primary','drop','sim95','ΔR² vs full (simultaneous 95% CI)')
forest(2,'Add back just one family','primary','rescue','sim95','ΔR² vs no modality (simultaneous 95% CI)')
forest(3,'Gap to full axis','primary','gap','sim95','ΔR² vs full; dotted: −0.02 margin')
forest(4,'Band and chain-length deletions','secondary','drop','sim95','ΔR² vs full (simultaneous 95% CI)')
forest(5,'Exploratory deeper deletions','followup','drop','sim95','ΔR² vs full (simultaneous 95% CI)')
x=panel(6,'Fine axis: signed input coefficients')
K=['1500-1800 Area','1500-1800 Height','1500-1800 FWHM','1500-1800 Peak count',
   '1500-1800 Centroid','1500-1800 Peak position','3100-3600 Area','3100-3600 Height']
for i,S in enumerate(Q):
    rr=[S['probes']['Fine'].get(k,{}).get('median_coef',np.nan) for k in K]
    x.barh(np.arange(len(K))+(i-.5)*.32,rr,height=.30,color=C[[0,3][i]],label=names[i])
x.axvline(0,ls='--',color='#75869a',lw=.8)
x.set_yticks(range(len(K)),K,fontsize=7.8);x.invert_yaxis()
x.set_xlabel('Per standardized input, before combiner');leg(x)

x=panel(7,'Chain: contact triangle add-back')
opts=[('Chain|none|add','No Chain'),('Chain|Contact triangles linear|add','Triangles linear'),
      ('Chain|Betti|add','Betti RBF'),('Chain|Contact triangles|add','Triangles RBF'),('full','Full Chain')]
for i,S in enumerate(Q):
    for j,(k,L) in enumerate(opts):
        r=S['metrics'][k]; yy=j+(i-.5)*.24
        x.hlines(yy,*r['CI95'],color=C[[0,3][i]],lw=1.2)
        x.scatter(r['R2'],yy,c=C[[0,3][i]],marker='os'[i],s=18,label=names[i] if j==0 else None,zorder=3)
x.set_yticks(range(len(opts)),[r[1] for r in opts],fontsize=8)
x.invert_yaxis();x.set_xlabel('Held-out R² (marginal 95% CI)');leg(x)

x=panel(8,'Performance gap')
for i,S in enumerate(Q):
    j=np.array(S['generalization']['seed_values']);xx=np.arange(j.shape[1])+(i-.5)*.34
    x.bar(xx,j.mean(0),width=.32,color=C[[0,3][i]],label=names[i],alpha=.85)
    for y in j:x.scatter(xx,y,s=6,c='#353a41',alpha=.65,zorder=3)
x.set_xticks(range(3),['Train fit','Inner CV','Outer test']);x.set_ylabel(r'RMSE (log$_{10}$ Barrer)');leg(x)

for col,k in enumerate(('R2','MAE')):
    x=panel(9+col,'Applicability domain: '+('R²' if col==0 else 'MAE'))
    for i,S in enumerate(Q):
        arr=S['AD']['coverage'];cov=[r['fraction'] for r in arr]
        for j,key in enumerate(('full','Fine|none|add','Chain|none|add')):
            x.plot(cov,[r[k][key] for r in arr],marker='os'[i],ms=3.1,ls=['-','--'][i],
                   color=C[[3,0,2][j]],label=['Full','No Fine','No Chain'][j] if i==0 else None)
    x.set_xticks([.5,.6,.7,.8,.9,1]);x.xaxis.set_major_formatter(PercentFormatter(1))
    x.set_xlabel('Coverage, nearest chemistry first');x.set_ylabel('R²' if col==0 else r'MAE (log$_{10}$ Barrer)')
    x.plot([],[],ls='--',color='#75869a',label='Strict B dashed');leg(x)
x=panel(11,'Squared error concentration')
for i,S in enumerate(Q):
    D=S['AD'];pt=[D['extreme_n']/124,D['extreme_SSE'],D['highest_group_SSE']]
    x.bar(np.arange(3)+(i-.5)*.34,pt,width=.32,color=C[[0,3][i]],label=names[i])
x.set_xticks(range(3),['Extreme items','Their error','Worst group'],fontsize=8)
x.yaxis.set_major_formatter(PercentFormatter(1));x.set_ylim(0,.63)
x.set_ylabel('Share of items or squared error');leg(x)
fig.savefig(P/'atlas03.png',dpi=600,facecolor='white')
