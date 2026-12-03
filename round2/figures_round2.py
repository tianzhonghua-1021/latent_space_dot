from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
P=Path(__file__).resolve().parent
read=lambda n:json.loads((P/(n+'.json')).read_text())
q=read('transfer_followup_results');z=read('prior_stability_results')
palette=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try: font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':8,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(8.5,5.6),layout='constrained');ax=axes.ravel()
g=['canonical','chemical_blocks'];labs=['Canonical','Morgan clusters'];k=['legacy_A','select_prior','select_prior_fine'];n=['FTIR+Chain','+ External axis','+ Fine axis']
A=np.array([[q[s]['metrics'][t]['mean_R2'] for t in k] for s in g])
for i,t in enumerate(n):ax[0].bar(np.arange(2)+(i-1)*.22,A[:,i],.21,color=palette[i],label=t)
ax[0].axhline(.7,color='#444444',ls=':',lw=.9);ax[0].set_ylim(0,.85);ax[0].set_ylabel('Pooled OOF $R^2$');ax[0].set_xticks(range(2),labs);ax[0].legend(frameon=False,ncols=3,fontsize=7,loc="upper center")
bounds=q['joint_paired_intervals']
B=[]
for i,(key,t) in enumerate(bounds.items()):
    vals=[t['results'][s] for s in g];B.append(vals)
    y=np.array([v['delta_R2'] for v in vals]);lo=np.array([v['simultaneous_90_lower'] for v in vals])
    ax[1].errorbar(np.arange(2)+(.13 if i else -.13),y,yerr=[y-lo,[0,0]],fmt='o',capsize=3,color=palette[i+1],label=['External axis','Fine after external'][i])
ax[1].axhline(0,color='#444444',ls=':',lw=.9);ax[1].set_xticks(range(2),labs);ax[1].set_ylabel(r'$\Delta R^2$ (simultaneous 90% lower)');ax[1].legend(frameon=False,fontsize=7,loc="center right")
j=[q['yang_pretrain']['external_n'],z['strict_060']['external_training']['external_n'],z['strict_050']['external_training']['external_n']]
T=np.array([[q[s]['metrics']['select_prior']['delta_vs_anchor'],z['strict_060'][s]['select_prior']['delta_vs_anchor'],z['strict_050'][s]['select_prior']['delta_vs_anchor']] for s in g])
for i,s in enumerate(g):ax[2].plot([.7,.6,.5],T[i],'-o',label=labs[i],color=palette[i])
ax[2].invert_xaxis();ax[2].set_xticks([.7,.6,.5],[f'< {v:.2f}\n({nn} structures)' for v,nn in zip([.7,.6,.5],j)]);ax[2].set_ylabel(r'$\Delta R^2$');ax[2].set_xlabel('Max source-to-Bath Tanimoto');ax[2].legend(frameon=False,fontsize=7)
fd=q['named_families'];fs=list(fd);mae=np.array([[fd[s]['results'][x]['MAE'] for x in ('legacy_A','select_prior')] for s in fs])
for i in range(len(fs)):
    ax[3].plot(mae[i],[i,i],'o-',color=palette[3] if mae[i,1]<=mae[i,0] else palette[0],markerfacecolor='white',lw=1)
    ax[3].scatter(mae[i,1],i,c=palette[3] if mae[i,1]<=mae[i,0] else palette[0],s=20,zorder=3)
ax[3].set_yticks(range(len(fs)),fs);ax[3].invert_yaxis();ax[3].set_xlabel('MAE (log10 Barrer), open: base; solid: +axis')
for a,t in zip(ax,['a  Held-out model performance','b  Direct incremental tests','c  External overlap-cutoff sensitivity','d  Whole chemical-family holdout']):a.set_title(t,loc='left',fontweight='bold')
fig.suptitle('Round 2  |  Externally supervised structure axis',fontsize=13,fontweight='bold')
fig.savefig(P/'evaluation.png',dpi=600);plt.close(fig)
d={'plot_style':{'font':font,'dpi':600,'palette':palette},'panel_data':{'a':{'split':labs,'models':n,'pooled_R2':A.tolist(),'target_R2':.7},'b':{'split':labs,'same_order':['External axis','Fine after external'],'metrics':B},'c':{'cutoffs':[.7,.6,.5],'n_external_structures':j,'groups':labs,'incremental_R2':T.tolist()},'d':{'families':fs,'MAE_by_model':mae.tolist(),'counts':[fd[s]['n_items'] for s in fs]}}}
payload=json.dumps(d,indent=1,allow_nan=False)+'\n';assert len(payload.encode())<10_000_000
(P/'panel_data.json').write_text(payload)
