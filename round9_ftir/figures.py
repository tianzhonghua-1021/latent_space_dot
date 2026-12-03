"""Rebuild paired FTIR band evaluation and stability figure from summary JSON."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import MaxNLocator

P=Path(__file__).resolve().parent
R=json.loads((P/'band_results.json').read_text())
G=json.loads((P/'core_results.json').read_text())
palette=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try:
    font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:
    font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(9.5,6.5),layout='constrained');a,b,c,d=ax.ravel()
s=['canonical','chemical'];lab=['Canonical groups','Chemical clusters'];xx=np.arange(2)
bins=[('locked_R3','Locked R3'),('equal_branch','Equal branch'),('history_branch','8× / 4× branch'),
      ('nested_branch','Nested weight search'),('R3_plus_selected_band_branch','R3 + nested branch')]
A={}
for i,(k,n) in enumerate(bins):
    vals=[R[t]['metrics'][k]['mean_r2'] for t in s]
    A[n]=vals
    a.bar(xx+(i-2)*.137,vals,width=.132,color=palette[i],label=n)
a.axhline(.70,ls=':',c='#777777');a.set(xticks=xx,xticklabels=lab,ylim=(0,1.02),ylabel='Mean pooled OOF $R^2$')
a.legend(frameon=False,ncol=2,fontsize=7,loc='upper center')
bc=[('equal_core','R3: equal core'),('weaker_core','R3: 4× / 2× core'),('R3_plus_selected_band_branch','R3 + nested branch')]
B=[]
for i,(k,n) in enumerate(bc):
    for j,(h,l) in enumerate(zip(s,lab)):
        q=(G[h] if i<2 else R[h]['metrics'])[k]
        z=i+(j-.5)*.26;lo,hi=q['paired_fixed_OOF_delta_CI90'];m=q['delta_r2_from_locked']
        b.hlines(z,lo,hi,color=palette[2+j],lw=1.8)
        b.scatter([m],[z],s=20,marker=['o','s'][j],color=palette[2+j],label=l if i==0 else None)
        B.append({'label':n,'split':l,'x':m,'CI90':[lo,hi],'y':z})
b.axvline(0,ls=':',c='#777777')
b.set(yticks=np.arange(len(bc)),yticklabels=[n for k,n in bc],xlabel='Δ$R^2$ vs. locked R3 (90% interval)',
      ylim=(2.45,-.45));b.xaxis.set_major_locator(MaxNLocator(5));b.legend(frameon=False,fontsize=7,loc='lower left')
all_w=R['weights'];ct=[R[h]['diagnostics']['choices'] for h in s]
keys=sorted(set().union(*[set(p) for p in ct]),key=lambda key:(-sum(x.get(key,0) for x in ct),key))
nums=[[p.get(k,0) for k in keys] for p in ct]
z=np.arange(len(keys))
for i,p in enumerate(nums):c.bar(z+(i-.5)*.34,p,width=.32,color=palette[2+i],label=lab[i])
c.set(xticks=z,xticklabels=keys,ylabel='Number of outer folds',ylim=(0,10.5))
c.tick_params(axis='x',labelrotation=36,labelsize=8);c.legend(frameon=False,fontsize=7)
D={}
for i,(h,l) in enumerate(zip(s,lab)):
    m=R[h]['metrics'];r=np.array(m['history_branch']['by_seed_r2'])-m['equal_branch']['by_seed_r2']
    D[l]=r.tolist();d.bar(np.arange(len(r))+(i-.5)*.35,r,width=.33,color=palette[i+2],label=l)
d.axhline(0,c='#777777',lw=1,ls=':');d.set(xticks=np.arange(len(r)),xticklabels=R['seed_order'],xlabel='Fixed split seed',
       ylabel='Δ$R^2$: 8× / 4× minus equal')
d.legend(frameon=False,fontsize=7)
for j,t in zip(ax.ravel(),['a  Matched spectral weight tests','b  Effects in the full R3 pipeline',
                             'c  Which weights were selected?','d  Historical weighting vs. equal by seed']):
    j.set_title(t,loc='left',fontweight='bold')
fig.suptitle('FTIR wavenumber weighting | Fixed nested group tests',fontsize=13,fontweight='bold')
fig.savefig(P/'evaluation.png',dpi=600)
v={'style':{'font':font,'palette':palette,'dpi':600},
   'panel_data':{'a':{'split_labels':lab,'R2':A,'threshold':.70},'b':B,
    'c':{'names':keys,'fold_counts':dict(zip(lab,nums)),'window_order':R['window_order'],
         'selected_weight_profiles':{k:all_w[k] for k in keys}},
    'd':{'seeds':R['seed_order'],'matched_delta_R2':D}}}
x=json.dumps(v,indent=1,allow_nan=False)+'\n'
assert len(x.encode())<10_000_000
(P/'panel_data.json').write_text(x)
