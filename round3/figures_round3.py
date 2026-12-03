"""Replot the Round-3 evidence; no fitted models and no data outside result JSON."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
d=Path(__file__).resolve().parent
raw=json.loads((d/'weighted_fusion_results.json').read_text())
g=['canonical','chemical']; labels=['Canonical groups','Chemical clusters']
keys=['legacy_A','r2_prior_fine','blend_0.3'];names=['Model A','Round 2','Round 3']
C=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try: font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
f,axs=plt.subplots(2,2,figsize=(8.4,6.6),layout='constrained');a,b,c,e=axs.ravel()
x=np.arange(2);R=np.array([[raw[z]['metrics'][m]['mean_R2'] for m in keys] for z in g]);r=np.array([raw[z]['metrics'][keys[-1]]['by_seed'] for z in g]);J=raw['canonical']['plot_inputs'];y=np.array(J['y']);q=np.array(J['prediction_by_seed'][keys[-1]])
for i,k in enumerate(names):
    a.bar(x+(.21*(i-1)),R[:,i],.20,color=C[i],label=k)
a.set(xticks=x,xticklabels=labels,ylim=(0,.84),ylabel='Mean pooled OOF $R^2$')
a.axhline(.7,color='#777777',ls=':');a.legend(loc='upper center',frameon=False,ncols=3,fontsize=7)
seeds=[981,2761,6577,12031,84421]
for k,n in enumerate(labels):b.plot(np.arange(5),r[k],'-o',c=C[2+k],label=n)
b.axhline(.7,color='#777777',ls=':');b.set(xticks=range(5),xticklabels=seeds,ylim=(.49,.75),ylabel='Pooled OOF $R^2$',xlabel='Prespecified split seed');b.legend(frameon=False,fontsize=7,loc='lower right')
l=min(y.min(),q.min())-.2;h=max(y.max(),np.percentile(q,99.8))+.2
c.plot([l,h],[l,h],':',color='#777777',lw=.8)
for i,z in enumerate(q):c.scatter(y,z,s=7,alpha=.14,color=C[3],edgecolors='none',label='Individual split' if i==0 else None)
med=np.median(q,axis=0);c.scatter(y,med,s=8,color=C[2],alpha=.68,edgecolors='none',label='Median for display only')
c.set(xlim=(l,h),ylim=(l,h),xlabel='Measured log10(Barrer)',ylabel='Held-out predicted log10(Barrer)');c.legend(frameon=False,fontsize=7,loc='lower right')
D=[raw[g0]['metrics']['blend_0.3'] for g0 in g];E=np.array([v['delta_vs_r2_prior_fine'] for v in D]);ci=np.array([v['delta_CI90'] for v in D]).T
e.errorbar(x,E,yerr=np.stack([E-ci[0],ci[1]-E]),fmt='o',capsize=4,color=C[3])
e.axhline(0,color='#777777',ls=':');e.set(xticks=x,xticklabels=labels,ylabel=r'$\Delta R^2$ vs. Round 2')
for k,t in zip([a,b,c,e],['a  Model comparison on matched folds','b  Sensitivity to split seed','c  Observed vs. predicted','d  Paired 90% intervals for gain']):k.set_title(t,loc='left',fontweight='bold')
f.suptitle('Round 3 | Weighted spectral and chain-kernel fusion',fontsize=13,fontweight='bold')
f.savefig(d/'evaluation.png',dpi=600);plt.close(f)
p={'plot_style':{'dpi':600,'font':font,'palette':C},'panel_data':{'a':{'split_labels':labels,'models':names,'means':R.tolist(),'target':.7},
    'b':{'split_labels':labels,'seeds':seeds,'values':r.tolist(),'target':.7},
    'c':{'all_5_heldout_predictions':q.tolist(),'display_median':med.tolist(),'actual':y.tolist(),'Item':J['id'],'limits':[l,h],'metric_on_median':'not calculated'},
    'd':{'split_labels':labels,'delta_point':E.tolist(),'CI90':ci.T.tolist(),'interpretation':'Pointwise conditional intervals from paired fixed-OOF bootstrap'}}}
t=json.dumps(p,allow_nan=False,indent=1)+'\n';assert len(t.encode())<=10_000_000;(d/'panel_data.json').write_text(t)
