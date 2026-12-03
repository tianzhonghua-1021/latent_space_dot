"""Rebuild the frozen-encoder comparison from summary JSON."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import MaxNLocator

P=Path(__file__).resolve().parent
d=json.loads((P/'results.json').read_text())
colors=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try:
    font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:
    font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(9,6.3),layout='constrained');a,b,c,z=ax.ravel()
s=['canonical','chemical'];labs=['Canonical groups','Chemical clusters'];x=np.arange(2)
k=['locked','old_encoder_branch','polybert_branch','R3_plus_old','R3_plus_polybert']
n=['Locked R3','128D branch','600D branch','R3 + 128D branches','R3 + 600D branches']
A={}
for i,(key,name) in enumerate(zip(k,n)):
    values=[d[j]['vs_locked'][key]['mean_r2'] for j in s]
    A[name]=values
    a.bar(x+(i-2)*.14,values,width=.135,color=colors[i],label=name)
a.axhline(.7,c='#777777',lw=1,ls=':')
a.set(xticks=x,xticklabels=labs,ylim=(0,1.04),ylabel='Mean pooled OOF $R^2$')
a.legend(fontsize=7,frameon=False,ncols=2,loc='upper center')
B=[]
for i,(key,label) in enumerate([('polybert_branch','600D vs. 128D branch'),('R3_plus_polybert','R3 + 600D vs. R3 + 128D'),
                                ('locked','R3 + 600D vs. locked R3')]):
    for j,u in enumerate(s):
        v=d[u]['matched'][key] if key!='locked' else d[u]['vs_locked']['R3_plus_polybert']
        l,h=v['paired_fixed_OOF_delta_CI90'];m=v['delta_r2_from_locked'];y=i+(j-.5)*.22
        b.hlines(y,l,h,color=colors[j+2],lw=1.6)
        b.scatter([m],[y],marker=['o','s'][j],s=20,color=colors[j+2],label=labs[j] if i==0 else None)
        B.append({'label':label,'split':labs[j],'paired_90':[l,h],'delta':m,'y':y})
b.axvline(0,ls=':',color='#777777',lw=1)
b.set(yticks=np.arange(3),yticklabels=[x['label'] for x in B[::2]],ylim=(2.5,-.5),
      xlabel='Paired Δ$R^2$ (90% interval)')
b.xaxis.set_major_locator(MaxNLocator(5));b.legend(frameon=False,fontsize=7,loc='lower left')
C={}
for i,(m,lab) in enumerate(zip(k[3:],n[3:])):
    w=[100*d[u]['diag']['mean_extra_branch_weight'][m] for u in s];C[lab]=w
    c.bar(x+(i-.5)*.26,w,width=.24,label=lab,color=colors[2+i])
c.set(xticks=x,xticklabels=labs,ylabel='Weight on added encoder branches (%)',
      ylim=(0,max(max(v) for v in C.values())*1.45))
c.legend(frameon=False,fontsize=7,loc='upper center')
Z=[d[u]['diag']['median_outer_train_RBF_rank_alignment'] for u in s]
z.bar(x,Z,width=.45,color=colors[:2])
for i,v in enumerate(Z):
    z.text(i,v+.035,f'{v:.2f}',ha='center',fontsize=9)
z.set(xticks=x,xticklabels=labs,ylim=(0,1),ylabel='Spearman rank agreement')
for o,t in zip(ax.ravel(),['a  Fixed grouped benchmark','b  Effects with matched structure features',
                           'c  Additional branch weights','d  Old vs. new latent similarity ranks']):
    o.set_title(t,loc='left',fontweight='bold')
fig.suptitle('Frozen polyBERT vs. the original polymer encoder',fontsize=13,fontweight='bold')
fig.savefig(P/'evaluation.png',dpi=600)
q={'style':{'font':font,'dpi':600,'palette':colors},
   'panel_data':{'a':{'split_labels':labs,'R2':A,'line':.7},'b':B,
   'c':{'splits':labs,'fraction_percent':C},'d':{'splits':labs,'rho':Z}}}
v=json.dumps(q,indent=1,allow_nan=False)+'\n'
assert len(v.encode())<10_000_000
(P/'panel_data.json').write_text(v)
