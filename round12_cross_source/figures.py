"""Rebuild source alignment and Bath ablation from aggregate result data."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
P=Path(__file__).resolve().parent
d=json.loads((P/'results_final.json').read_text())
pal=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':8.6,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(9.6,6.7),layout='constrained')
a,b,c,e=ax.ravel()
A=d['audit']['validated_nominal_identity_source_counts']
D=d['audit']['priority_nominal_identities_multisource_libraries']
seq=sorted(A,key=lambda k:(-A[k],k))+[k for k in D if k not in A]
v=[A.get(k,0) for k in seq]
a.barh(np.arange(len(v)),v,color=[pal[0] if k in D else pal[3] for k in seq])
a.set(yticks=np.arange(len(v)),yticklabels=seq,ylim=(len(v)-.3,-.7),xlabel='Libraries with usable cells (at least 3 spectra)')
B={'PCA':'pca','Identity only':'identity','Cross-source':'invariant'}
R=[d['external_unseen_identity_cells'],d['external_held_library']]
q={}
for j,(k,l) in enumerate(B.items()):
    ia=[v['macro_identity_top1'] for v in R[0][l]]; so=[v['top1'][l] for v in R[1]]
    q[k]={'identity_relations':ia,'held_libraries':so}
    b.bar(np.arange(2)+(j-1)*.25,[np.mean(ia),np.mean(so)],width=.23,label=k,color=pal[j])
b.set(xticks=[0,1],xticklabels=['Unseen identities','Held-out libraries'],ylim=(0,1.18),ylabel='Cross-library top-1 accuracy')
b.legend(frameon=False,fontsize=7,loc='upper center',ncols=3)
s=['canonical','chemical']; labels=['Repeat-unit grouping','Chemical clusters']
F=[('Locked R3','locked'),('Locked R11','axis_plus_tail'),('R3 + aligned','external_invariant'),('R11 + aligned','R11_plus_invariant'),('R11 & separate aligned','R11_separate_invariant')]
C={}
for j,(name,key) in enumerate(F):
    x=[d[l]['vs_R3'][key]['mean_r2'] for l in s];C[name]=x
    c.bar(np.arange(2)+(j-2)*.16,x,width=.15,color=pal[j],label=name)
c.axhline(.7,c='#777777',lw=1,ls=':')
c.set(xticks=[0,1],xticklabels=labels,ylim=(0,.96),ylabel='Mean pooled OOF $R^2$')
c.legend(frameon=False,fontsize=7,loc='upper center',ncols=2)
E=[]
matched={**{a:'R11_plus_'+z for a,z in B.items()},'Cross-source (separate)':'R11_separate_invariant'}
for i,(name,k) in enumerate(matched.items()):
    for j,l in enumerate(s):
        v=d[l]['vs_R11'][k];m=v['delta_r2_from_locked'];lo,hi=v['paired_fixed_OOF_delta_CI90'];y=i+(j-.5)*.2
        e.hlines(y,lo,hi,color=pal[j+2],lw=1.7)
        e.scatter(m,y,c=pal[j+2],s=17,marker='os'[j],label=labels[j] if i==0 else None)
        E.append({'label':name,'split':labels[j],'y':y,'delta':m,'interval90':[lo,hi]})
e.axvline(0,c='#777777',lw=1,ls=':')
e.set(yticks=np.arange(len(matched)),yticklabels=list(matched),ylim=(len(matched)+.12,-.58),xlabel='Change in pooled CO₂ $R^2$ vs. R11')
e.legend(frameon=False,fontsize=7,loc='lower right')
for o,l in zip(ax.ravel(),['a  Real coverage is much narrower than the raw count','b  Nominal-material retrieval in the external library',
                           'c  Transfer to the fixed Bath benchmark','d  Paired effect of adding each external encoder']):
    o.set_title(l,loc='left',fontweight='bold')
fig.savefig(P/'evaluation.png',dpi=600)
obj={'font':font,'dpi':600,'palette':pal,'panel_data':{'a':{'nominal_identities':seq,'sources':A,'priority':D},'b':q,
       'c':{'splits':labels,'means':C,'threshold':.7},'d':E}}
raw=json.dumps(obj,indent=1,allow_nan=False)+'\n'
assert len(raw.encode())<10_000_000
(P/'panel_data.json').write_text(raw)
