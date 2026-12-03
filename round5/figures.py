"""Recreate round-5 evidence from stored JSON only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
P=Path(__file__).resolve().parent
read=lambda key:json.loads((P/(key+'.json')).read_text())
a,b,c=map(read,('transport_geometry_results','orientation_kernel_results','round3_stress_results'))
colors=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
F,axs=plt.subplots(2,2,figsize=(8.6,6.1),layout='constrained');p,q,r,s=axs.ravel()
split=['canonical','chemical'];labels=['Canonical','Chemical clusters'];x=np.arange(2)
G=[]
for i,(name,run,key) in enumerate([('R3 locked',a,'r3_locked'),('+ Transport geometry',a,'supervised_stack'),('+ Spectral sign invariance',b,'polarity_invariant_stack')]):
    vals=[run[k]['metrics'][key]['R2_mean'] for k in split];G.append([name,vals])
    p.bar(x+(i-1)*.2,vals,width=.19,edgecolor='none',color=colors[i],label=name)
p.axhline(.7,ls=':',color='#777777');p.set(xticks=x,xticklabels=labels,ylim=(0,.88),ylabel='Mean pooled OOF $R^2$');p.legend(loc='upper center',fontsize=7,frameon=False)
V=100*np.array(a['geometry']['normalized_PC_variance']);q.bar(np.arange(1,7),V,color=colors[3]);q.set(xlabel='External transport PC',xticks=np.arange(1,7),ylabel='Variance explained (%)');q.text(1,V[0],f'{V[0]:.1f}%',ha='center',va='bottom',fontsize=8)
W=[c[k+'_refit_without_extreme']['blend_0.3']['mean_R2'] for k in split]
for i,(label,vals) in enumerate([('All groups',G[0][1]),('Refit without PVA',W)]):r.bar(x+(i-.5)*.24,vals,width=.23,color=colors[2+i],label=label)
r.set(xticks=x,xticklabels=labels,ylim=(0,.77),ylabel='Mean pooled OOF $R^2$');r.legend(loc='upper center',frameon=False,ncol=2,fontsize=7)
k=['r2_prior_fine','blend_0.3'];labs=['R2 learner','R3 committee']
U=[c['conformal_canonical_seed_981'][j]['intervals']['0.9'] for j in k]
Y=[v['median_finite_width'] for v in U];C=[v['coverage_whole_group_fraction'] for v in U]
s.bar(x,Y,color=colors[:2],width=.44);s.set(xticks=x,xticklabels=labs,ylabel='Median full width (log10 Barrer)',ylim=(0,4.25))
for i,(w,f) in enumerate(zip(Y,C)):s.text(i,w+.10,f'{f*100:.1f}% coverage',ha='center',fontsize=8)
for o,t in zip([p,q,r,s],['a  Transfer and FTIR kernel comparisons','b  External heads share one main axis','c  True refit without the extreme group','d  90% conformal intervals, seed 981']):o.set_title(t,loc='left',fontweight='bold')
F.suptitle('Round 5 | Transport geometry, FTIR controls and reliability',fontsize=13,fontweight='bold');F.savefig(P/'evaluation.png',dpi=600)
d={'plot_style':{'dpi':600,'font':font,'palette':colors},'panel_data':{'a':{'labels':labels,'models_and_values':G,'threshold':.7},'b':{'PC':[1,2,3,4,5,6],'percent_variance':V.tolist()},'c':{'split_labels':labels,'full':G[0][1],'true_refit_without_extreme':W},'d':{'labels':labs,'nominal':.9,'matched_seed':981,'coverage':C,'median_full_width':Y}}}
z=json.dumps(d,indent=1,allow_nan=False)+'\n';assert len(z.encode())<10_000_000;(P/'panel_data.json').write_text(z)
