"""Draw the transfer result with independently redrawable per-panel data."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import MaxNLocator

P=Path(__file__).resolve().parent
read=lambda x:json.loads((P/(x+'.json')).read_text())
B,L,N=map(read,['broad','large','nonlinear'])
palette=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try:
    font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:
    font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic'})
fig,ax=plt.subplots(2,2,figsize=(9.1,6.7),layout='constrained')
a,b,c,d=ax.ravel()
splits=['canonical','chemical']
labs=['Canonical groups','Chemical clusters']
A={}; Q=[]
arms=[('Locked R3',B,'locked'),('Bath-only PCA',B,'bath_pca'),('External PCA',B,'external_pca'),
      ('10k linear mask',B,'masked'),('20k linear mask',L,'masked'),('10k neural mask',N,'neural_masked')]
x=np.arange(2)
for i,(name,ob,k) in enumerate(arms):
    v=[ob[j]['metrics'][k]['mean_r2'] for j in splits]
    A[name]=v
    a.bar(x+(i-2.5)*.125,v,width=.12,color=palette[i],label=name)
a.axhline(.70,c='#737373',ls=':',lw=1)
a.set(xticks=x,xticklabels=labs,ylabel='Mean pooled OOF $R^2$',ylim=(0,.97))
a.legend(ncols=2,fontsize=7,frameon=False,loc='upper center')
for i,(name,ob,k) in enumerate(arms[1:]):
    for j,s in enumerate(splits):
        z=ob[s]['metrics'][k]; m=z['delta_r2_from_locked']; lo,hi=z['paired_fixed_OOF_delta_CI90']; y=i+(j-.5)*.22
        b.hlines(y,lo,hi,color=palette[j+2],lw=1.7)
        b.scatter(m,y,c=palette[j+2],s=17,marker=['o','s'][j],label=labs[j] if i==0 else None)
        Q.append({'name':name,'split':labs[j],'interval90':[lo,hi],'delta':m,'y':y})
b.axvline(0,c='#737373',ls=':',lw=1)
b.set(yticks=np.arange(len(arms)-1),yticklabels=[name for name,_,_ in arms[1:]],
      ylim=(len(arms)-1+.25,-.65),xlabel=r'Paired $Delta R^2$ vs. locked R3')
b.xaxis.set_major_locator(MaxNLocator(5));b.legend(loc='lower right',frameon=False,fontsize=7)
C={}
for i,(name,z) in enumerate([('External PCA',B['external_holdout']['metrics']['external_pca']),
                             ('Linear mask',B['external_holdout']['metrics']['masked']),
                             ('Neural mask',N['external_validation']['trained'])]):
    if 'masked_RMSE' in z: r=[z['masked_RMSE'],*[z['masked_RMSE_by_band'][k] for k in ['1120','1740','3200']]]
    else:r=[z[k] for k in ['overall','1120','1740','3200']]
    C[name]=r
    c.bar(np.arange(4)+(i-1)*.25,r,width=.23,color=palette[2+i],label=name)
bands=['All masked','1120–1200','1740–1800','3200–3358']
c.set(xticks=np.arange(4),xticklabels=bands,ylabel='Masked reconstruction RMSE',ylim=(0,max(max(v) for v in C.values())*1.36),
      xlabel=r'Covered range (cm$^{-1}$)')
c.legend(loc='upper right',frameon=False,fontsize=7)
D={}
for i,(name,z,k) in enumerate([arms[0],arms[3],arms[5]]):
    v=[z['chemical']['diagnostics']['external_support_domain'][j]['mae'][k] for j in
       ['lowest_similarity_third','highest_similarity_third']]
    D[name]=v
    d.bar(x+(i-1)*.25,v,width=.23,color=palette[2+i],label=name)
d.set(xticks=x,xticklabels=['Lowest third','Highest third'],ylabel=r'Chemical-cluster OOF MAE (log$_{10}$ Barrer)',
      ylim=(0,.74),xlabel='Nearest Open Specy spectrum similarity')
d.legend(loc='upper right',fontsize=7,frameon=False)
for o,s in zip(ax.ravel(),['a  Grouped CO₂ benchmark','b  No reliable increment over locked R3',
                           'c  Predicting hidden bands on external classes','d  Applicability: spectral support']):
    o.set_title(s,loc='left',fontweight='bold')
fig.savefig(P/'evaluation.png',dpi=600)
out={'font':font,'dpi':600,'palette':palette,'panel_data':{
    'a':{'splits':labs,'values':A,'threshold':.70},'b':Q,'c':{'x':bands,'values':C},
    'd':{'x':['Lowest third','Highest third'],'MAE':D}}}
raw=json.dumps(out,indent=1,allow_nan=False)+'\n'
assert len(raw.encode())<10_000_000
(P/'panel_data.json').write_text(raw)
