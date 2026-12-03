"""Render all panels from aggregate results (no model inputs)."""
from pathlib import Path
import json
import numpy as np
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter, MaxNLocator
from PIL import Image
R=Path(__file__).resolve().parent
J=json.loads((R/'panel_data.json').read_text())
D=J['validation']
plt.rcParams.update({'font.family':'Arial' if any(x.name=='Arial' for x in font_manager.fontManager.ttflist) else 'Liberation Sans',
                     'mathtext.fontset':'dejavusans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
P=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
arm=['A_8_4','B_8_4','flat_tuned','historical_tuned','AB_inner','winner','guarded','ensemble']
label=['A: 8/4','B: 8/4','Flat','8/4 tuned','A/B inner','Best CV','Near 8/4','Ensemble']
kol=[P[3],P[1],P[5],P[6],P[4],P[0],P[5],P[2]]
fig,axs=plt.subplots(3,3,figsize=(13.4,10.2),layout='constrained')
def title(a,k,s):a.set_title(k+'   '+s,loc='left',fontweight='bold',fontsize=11,pad=9)
def ab(a,k,ps,lab):
    title(a,k,lab)
    xs=np.arange(len(arm))
    for j,(key,C,M) in enumerate(ps):
        vals=[D[key]['arms'][w] for w in arm];sh=(j-(len(ps)-1)/2)*.14
        for i,v in enumerate(vals):
            a.scatter(xs[i]+sh,np.mean(v['seed_R2']),c=C,s=33,marker=M,zorder=3)
            a.scatter(np.repeat(xs[i]+sh,5),v['seed_R2'],c=C,s=14,marker=M,alpha=.27)
        a.scatter([],[],s=30,c=C,marker=M,label=key.replace('_',' '))
    a.axhline(.70,color='#333644',ls='--',lw=1)
    a.set_ylabel(r'Pooled out-of-fold $R^2$');a.set_xticks(xs,label,rotation=30,ha='right')
    a.legend(frameon=False,loc='best',fontsize=8)
ab(axs[0,0],'a',[('legacy_outer',P[3],'o'),('canonical',P[0],'s'),('canonical_alt',P[2],'^')],'Historical and canonical splits')
ab(axs[0,1],'b',[('strict',P[0],'o'),('strict_alt',P[3],'s')],'Unseen chemistry clusters')
a=axs[0,2];title(a,'c','Does more search beat fixed 8/4?')
as0=['winner','guarded','ensemble'];x=np.arange(len(as0))
for j,(s,C,M) in enumerate([('canonical',P[2],'^'),('strict',P[0],'o'),('strict_alt',P[3],'s')]):
    v=[D[s]['arms'][k] for k in as0];p=np.array([q['delta_A'] for q in v]);b0,b1=np.transpose([q['delta_A_CI95'] for q in v])
    a.errorbar(p,x+(j-1)*.18,xerr=[p-b0,b1-p],fmt=M,color=C,capsize=3,label=s.replace('_',' '))
a.axvline(0,c='#333644',lw=1);a.set_yticks(x,['Best CV','Near 8/4','Ensemble']);a.invert_yaxis()
a.set_xlabel(r'Paired $\Delta R^2$ (95% interval)');a.legend(frameon=False,fontsize=8,loc='best')
a=axs[1,0];title(a,'d','Windows chosen in strict folds')
w=J['wavenumbers'];a.step(w,J['band_weights_history'],where='mid',color=P[3],lw=1.3,label='Fixed 8/4')
for k,c,t in [('winner',P[0],'Best CV'),('ensemble',P[2],'Ensemble')]:
    lo,mid,up=D['strict']['chosen_profile_quantiles'][k];a.fill_between(w,lo,up,color=c,alpha=.16)
    a.plot(w,mid,color=c,label=t,lw=1.2)
a.set_xlabel(r'Wavenumber (cm$^{-1}$)');a.set_ylabel('Relative spectral weight');a.legend(frameon=False,fontsize=8)
a=axs[1,1];title(a,'e','Is the winning window repeatable?')
groups=['canonical','canonical_alt','strict','strict_alt','legacy_outer']; n=[]
for k in ('winner','guarded','ensemble'):n.append([D[s]['selections'][k]['n_unique'] for s in groups])
for i,(lab,c) in enumerate(zip(['Best CV','Near 8/4','Ensemble top'],[P[0],P[5],P[2]])):
    a.bar(np.arange(len(groups))+(i-1)*.23,n[i],width=.21,label=lab,color=c)
a.set_xticks(range(len(groups)),['Canon.','Canon. alt','Strict','Strict alt','Historical'],rotation=25,ha='right')
a.set_ylabel('Distinct profiles / 25 folds');a.yaxis.set_major_locator(MaxNLocator(integer=True))
a.legend(frameon=False,fontsize=8)
a=axs[1,2];title(a,'f','Training fit vs held-out performance')
s=D['strict']['arms']
for i,k in enumerate(arm):
    a.plot([0,1],[s[k]['training_R2'],s[k]['R2']],linestyle='-',lw=1,color=kol[i],alpha=.8)
    a.scatter([0,1],[s[k]['training_R2'],s[k]['R2']],color=kol[i],s=18,label=label[i])
a.set_xticks([0,1],['Training','Held out']);a.set_xlim(-.13,1.13);a.set_ylabel(r'$R^2$');a.legend(frameon=False,fontsize=7,ncol=2,loc='center')
a=axs[2,0];title(a,'g','Applicability: closer chemistry first')
j=D['strict']['AD']['coverage'];z=[q['fraction'] for q in j]; twin=a.twinx();twin.spines['right'].set_visible(True)
for i in [0,5,7]:
    a.plot(z,[q['mean_R2'][i] for q in j],'o-',color=kol[i],label=label[i],ms=4)
    twin.plot(z,[q['MAE'][i] for q in j],'--',color=kol[i],alpha=.65)
a.set_xlabel('Coverage by nearest training chemistry');a.xaxis.set_major_formatter(PercentFormatter(1))
a.set_ylabel(r'$R^2$ (solid)');twin.set_ylabel('MAE (dashed)',labelpad=3);a.legend(frameon=False,fontsize=8)
a=axs[2,1];title(a,'h','Which chemical clusters gain?')
v=np.array(D['strict']['AD']['sorted_cluster_SSE_gain_vs_A'][7])
a.bar(np.arange(1,len(v)+1),v,color=np.where(v<0,P[0],P[2]),width=.8)
a.axhline(0,color='#333644',lw=1);a.set_xlabel('Chemical clusters ranked by gain');a.set_ylabel('Ensemble SSE saved vs A')
a=axs[2,2];title(a,'i','Are extreme targets driving error?')
j=D['strict']['AD'];v=[j['extreme_items']/J['N'],j['extreme_SSE_share'][0],j['A_worst_cluster_SSE_share']]
a.barh(range(3),v,color=[P[3],P[0],P[5]])
a.set_yticks(range(3),['Extreme targets\n(cohort share)','Extreme targets\n(A error share)','Largest cluster\n(A error share)'])
a.invert_yaxis();a.xaxis.set_major_formatter(PercentFormatter(1));a.set_xlabel('Fraction of cohort / SSE')
fig.suptitle('MODEL A/B  |  Reweighting full-spectrum FTIR for CO2 permeability',fontsize=15,fontweight='bold')
out=R/'evaluation.png';fig.savefig(out,dpi=600,facecolor='white');plt.close(fig)
with Image.open(out) as i:q=i.convert('RGB').quantize(colors=256)
q.save(out,dpi=(600,600),optimize=True)
