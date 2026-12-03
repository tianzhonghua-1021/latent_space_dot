"""Rebuild the 600-dpi repeat-spectrum comparison from aggregate results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import MaxNLocator

R=Path(__file__).resolve().parent
data=json.loads((R/'replicate_results.json').read_text())
colors=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try:
    font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:
    font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
s=['canonical','chemical'];sl=['Canonical groups','Chemical clusters']
keys=['locked','mean','repeat','spread','joint','count']
names=['R3 locked','Nonlinear mean','Repeat kernel','Spread only','Repeat + spread','Count control']
fig,axs=plt.subplots(2,2,figsize=(9,6.5),layout='constrained')
a,b,c,d=axs.ravel()
x=np.arange(2);rs={}
for i,(k,n) in enumerate(zip(keys,names)):
    r=[data[j]['against_locked'][k]['mean_r2'] for j in s];rs[n]=r
    a.bar(x+(i-2.5)*.13,r,width=.126,color=colors[i],label=n)
a.set(xticks=x,xticklabels=sl,ylim=(0,.93),ylabel='Mean pooled OOF $R^2$')
a.axhline(.7,color='#666666',lw=1,ls=':');a.legend(frameon=False,ncols=2,fontsize=7,loc='upper center')
comp=[('repeat','Repeat vs. R3'),('joint','Repeat + spread vs. R3'),('count','Count vs. R3'),('match','Repeat vs. nonlinear mean')]
B=[]
for i,(k,label) in enumerate(comp):
    for j,h in enumerate(s):
        v=data[h]['repeat_vs_matched_mean'] if k=='match' else data[h]['against_locked'][k]
        delta=v['delta_r2_from_locked'];lo,hi=v['paired_fixed_OOF_delta_CI90'];z=i+(j-.5)*.24
        b.hlines(z,lo,hi,color=colors[2+j],lw=1.6)
        b.scatter([delta],[z],color=colors[2+j],marker=['o','s'][j],s=18,label=sl[j] if i==0 else None)
        B.append({'label':label,'split':sl[j],'delta':delta,'CI90':[lo,hi],'plot_y':z})
b.axvline(0,color='#777777',lw=1,ls=':')
b.set(yticks=np.arange(len(comp)),yticklabels=[t[1] for t in comp],
      xlabel=r'Paired Δ$R^2$ (90% interval)',ylim=(3.5,-.5))
b.xaxis.set_major_locator(MaxNLocator(5));b.legend(frameon=False,fontsize=7)
q=np.arange(3);C=[];D=[]
for i,(h,t) in enumerate(zip(s,sl)):
    g=data[h]['diagnostics']
    ii=list(g['nearest_training_support_error'].values())
    jj=list(g['by_replicate_count'].values())
    lab=t
    for j,(k,m) in enumerate([('locked_mae','R3'),('repeat_mae','Repeat')]):
        r=[z[k] for z in ii];u=[z[k] for z in jj];co=colors[2+i];style='-' if j==0 else '--'
        C.append({'split':lab,'model':m,'MAE':r,'n_seed_items':[z['n_seed_items'] for z in ii]})
        D.append({'split':lab,'model':m,'MAE':u,'n_items':[z['n_items'] for z in jj]})
        for a2,y in [(c,r),(d,u)]:
            a2.plot(q,y,marker=['o','s'][j],color=co,ls=style,lw=1.2,label=f'{lab}: {m}',ms=4)
c.set(xticks=q,xticklabels=['Lower','Middle','Higher'],xlabel='Spectral support from training Items',
      ylabel='OOF MAE (log₁₀ Barrer)')
d.set(xticks=q,xticklabels=['1','2–4','5+'],xlabel='Number of spectra per Item',
      ylabel='OOF MAE (log₁₀ Barrer)')
for axis in [c,d]:
    axis.legend(frameon=False,fontsize=7,loc='best',ncols=2)
for axis,title in zip(axs.ravel(),['a  Fixed full-cohort test','b  Contribution of replicate information',
                                 'c  Error vs. spectral support','d  Error vs. replicate count']):
    axis.set_title(title,loc='left',fontweight='bold')
fig.suptitle('Round 7 | Do repeat FTIR spectra help CO₂ prediction?',fontsize=13,fontweight='bold')
fig.savefig(R/'evaluation.png',dpi=600)
p={'style':{'font':font,'dpi':600,'palette':colors},
   'panel_data':{'a':{'splits':sl,'model_r2':rs,'threshold':.70},'b':B,
                 'c':{'support_bins':['Lower','Middle','Higher'],'series':C},
                 'd':{'replicate_bins':['1','2–4','5+'],'series':D}}}
out=json.dumps(p,indent=1,allow_nan=False)+'\n';assert len(out.encode())<10_000_000
(R/'panel_data.json').write_text(out)
