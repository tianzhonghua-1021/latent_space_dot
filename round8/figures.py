"""Rebuild Round 8 transfer results without any training data."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import MaxNLocator

P=Path(__file__).resolve().parent
d=json.loads((P/'periodic_prior_results.json').read_text())
colors=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try:
    font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:
    font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(9,3.55),layout='constrained')
ss=['canonical','chemical'];ssn=['Canonical groups','Chemical clusters']
kk=['locked','new_screen_only','periodic_transfer'];names=['Locked R3','Stricter screen only','Periodic prior']
xx=np.arange(2);R={}
for i,(k,n) in enumerate(zip(kk,names)):
    y=[d[s]['against_locked'][k]['mean_r2'] for s in ss]
    R[n]=y
    a.bar(xx+(i-1)*.21,y,width=.19,color=colors[i],label=n)
a.axhline(.70,color='#777777',lw=1,ls=':')
a.set(xticks=xx,xticklabels=ssn,ylabel='Mean pooled OOF $R^2$',ylim=(0,.94))
a.legend(frameon=False,ncol=2,fontsize=7,loc='upper center')
B=[]
for i,s in enumerate(ss):
    for j,(k,n) in enumerate([('vs_locked','vs. locked R3'),('matched','vs. matched screen')]):
        r=d[s]['against_locked']['periodic_transfer'] if j==0 else d[s]['against_matched_screen']
        x=r['delta_r2_from_locked'];lo,hi=r['paired_fixed_OOF_delta_CI90'];y=i+(j-.5)*.21
        b.hlines(y,lo,hi,color=colors[2+j],lw=1.45)
        b.scatter([x],[y],color=colors[2+j],marker=['o','s'][j],s=22,label=n if i==0 else None)
        B.append({'comparison':n,'split':ssn[i],'delta':x,'CI90':[lo,hi],'y':y})
b.axvline(0,color='#666666',lw=1,ls=':')
b.set(yticks=xx,yticklabels=ssn,ylim=(1.35,-.35),xlabel='Periodic prior: paired Δ$R^2$ (90% interval)')
b.xaxis.set_major_locator(MaxNLocator(5));b.legend(frameon=False,fontsize=7,loc='best')
a.set_title('a  Fixed test data',loc='left',fontweight='bold')
b.set_title('b  Isolate extra periodic information',loc='left',fontweight='bold')
fig.suptitle('Round 8 | Polymer chain environments and external transfer',fontweight='bold',fontsize=13)
fig.savefig(P/'evaluation.png',dpi=600)
q={'style':{'font':font,'palette':colors,'dpi':600},
   'panel_data':{'a':{'splits':ssn,'models':R,'threshold':.70},'b':B}}
v=json.dumps(q,indent=1,allow_nan=False)+'\n'
assert len(v.encode())<10_000_000
(P/'panel_data.json').write_text(v)
