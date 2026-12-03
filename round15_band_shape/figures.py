"""Recreate all panels from the checked-in aggregate JSON."""
import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter, MaxNLocator

R=Path(__file__).resolve().parent
P=json.loads((R/'panel_data.json').read_text())
colors=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
font='Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
plt.rcParams.update({'font.family':font, 'font.size':10,'mathtext.fontset':'custom','mathtext.rm':font,
                     'mathtext.it':font+':italic','mathtext.bf':font+':bold','axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':'#263346','text.color':'#263346'})
a=P['bands']['1120']; x=a['strict']; z=a['strict_alternate']
fig,axes=plt.subplots(3,3,figsize=(12.8,10),layout='constrained')
def title(ax,k,t):ax.set_title(k+'   '+t,loc='left',fontweight='bold',fontsize=11,pad=10)
def dots(ax,pairs,X,Z,labs):
    for i,(S,C,M,L) in enumerate([(X,colors[0],'o','Primary'),(Z,colors[3],'s','Alternate')]):
        avg=np.array([S[p]['delta_R2'] for p in pairs]);low,hi=np.transpose([S[p]['CI95_fixed_OOF'] for p in pairs])
        ax.errorbar(avg,np.arange(len(avg))+(i-.5)*.20,xerr=[avg-low,hi-avg],fmt=M,color=C,capsize=3,label=L)
    ax.axvline(0,color='#728091',lw=1);ax.set_yticks(range(len(labs)),labs);ax.invert_yaxis()
    ax.set_xlabel(r'Paired $\Delta R^2$ (95% interval)');ax.legend(loc='best',fontsize=8,frameon=False)

ax=axes[0,0];title(ax,'a','Held-out CO2 prediction')
names=['missing','base','real','proxy','residual','both']
labels=['Window out','Strength','+ Real shape','+ Proxy shape','+ Residual','+ Proxy & residual']
for i,(S,C,M,L) in enumerate([(x,colors[0],'o','Primary'),(z,colors[3],'s','Alternate')]):
    y=np.array([S['metrics'][p]['R2'] for p in names]);xx=np.arange(len(y))+(i-.5)*.20
    ax.plot(xx,y,M,color=C,label=L)
ax.set_xticks(range(len(labels)),labels,rotation=25,ha='right'); ax.set_ylabel(r'Out-of-fold $R^2$')
ax.legend(frameon=False,fontsize=8)
ax=axes[0,1];title(ax,'b','Matched tests on 1120–1200')
p=['base-missing','real-base','proxy-real','both-proxy','residual-base']
dots(ax,p,x['contrasts'],z['contrasts'],['Strength − no window','Real − strength','Proxy − real','Both − proxy','Residual − strength'])
ax=axes[0,2];title(ax,'c','Band controls: shape vs strength')
p=['1120','width_control','3200']
X={k:P['bands'][k]['strict']['contrasts']['shape_only-base'] for k in p}
Z={k:P['bands'][k]['strict_alternate']['contrasts']['shape_only-base'] for k in p}
dots(ax,p,X,Z,['1120–1200','Equal-width control','3200–3400'])
ax=axes[1,0];title(ax,'d','How much shape does structure recover?')
for i,k in enumerate(p):
    for j,(S,C,M) in enumerate([('strict',colors[0],'o'),('strict_alternate',colors[3],'s')]):
        q=P['bands'][k][S]['spectral']; ax.scatter(np.repeat(i+(j-.5)*.2,len(q['seed_Q2'])),q['seed_Q2'],color=C,alpha=.35,marker=M,s=13)
        ax.scatter(i+(j-.5)*.2,q['Q2'],color=C,marker=M,s=34)
ax.axhline(0,color='#728091',lw=1); ax.set_xticks(range(3),['1120–1200','Equal width','3200–3400']);ax.set_ylabel(r'Shape reconstruction $Q^2$')
ax=axes[1,1];title(ax,'e','Where the shape reconstruction misses')
for S,C,l in [(x,colors[0],'Primary'),(z,colors[3],'Alternate')]:
    ax.plot(a['grid'],S['chemistry']['mean_OOF_residual_RMS_by_wavenumber'],color=C,label=l)
ax.set_xlabel(r'Wavenumber (cm$^{-1}$)');ax.set_ylabel('Residual RMS (unit-norm shape)')
ax.xaxis.set_major_locator(MaxNLocator(5,integer=True));ax.legend(frameon=False,fontsize=8)
ax=axes[1,2];title(ax,'f','Which chemistry tracks the residual?')
labs=P['motif_order']
for i,(S,C,M) in enumerate([(x,colors[0],'o'),(z,colors[3],'s')]):
    for j,q in enumerate(S['chemistry']['strength_adjusted_residual_shape_rho_by_motif']):
        q=[v for v in q if v is not None]
        if q:ax.scatter(q,np.repeat(j+(i-.5)*.18,len(q)),color=C,marker=M,s=17,alpha=.6)
ax.axvline(0,color='#728091',lw=1);ax.set_yticks(range(len(labs)),[v if c else v+' (absent)' for v,c in zip(labs,P['motif_nonzero_Item_counts'])]);ax.invert_yaxis();ax.set_xlabel(r'Spearman $\rho$ (one point per split)')
ax=axes[2,0];title(ax,'g','Applicability: closer chemistry first')
coverage=[q['coverage'] for q in x['AD']['coverage']]
twin=ax.twinx();twin.spines['right'].set_visible(True)
for k,cc in [('base',colors[3]),('real',colors[0])]:
    ax.plot(coverage,[q['R2'][k] for q in x['AD']['coverage']],'o-',color=cc,label=k)
    twin.plot(coverage,[q['MAE'][k] for q in x['AD']['coverage']],'--',color=cc,alpha=.65)
ax.set_xlabel('Cohort coverage (training-neighbor distance)');ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.set_ylabel(r'$R^2$ (solid)');twin.set_ylabel('MAE (dashed)');ax.legend(frameon=False,fontsize=8)
ax=axes[2,1];title(ax,'h','Does one cluster drive the result?')
v=np.array(x['contrasts']['real-base']['group_SSE_delta_sorted']);ax.bar(np.arange(1,len(v)+1),v,width=.8,color=np.where(v>0,colors[2],colors[0]))
ax.axhline(0,color='#728091',lw=1)
ax.set_xlabel('Chemical clusters ranked by gain');ax.set_ylabel('SSE saved by real shape')
p=x['contrasts']['real-base']['posthoc_without_top_favorable_cluster_delta']
ax.text(.04,.91,f'After largest positive cluster: {p:+.3f}',transform=ax.transAxes,fontsize=8)
ax=axes[2,2];title(ax,'i','Extreme targets and error sensitivity')
AD=x['AD'];n=P['n_Items'];labs=['Extreme targets\n(cohort share)','Extreme targets\n(SSE share)','Largest error cluster\n(SSE share)']
val=[AD['extreme_target_count']/n,AD['extreme_target_fraction_real_SSE'],AD['largest_cluster_real_SSE_fraction']]
ax.barh(range(3),val,color=[colors[3],colors[0],colors[5]])
ax.set_yticks(range(3),labs);ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.set_xlabel('Share within full cohort or full SSE')
ax.set_xlim(0,max(val)*1.17)
fig.suptitle('BATH CASE STUDY  |  Is measured FTIR shape replaceable?',fontsize=15,fontweight='bold')
fig.savefig(R/'evaluation.png',dpi=600,facecolor='white')
# Palette quantization keeps the 600 DPI grid and makes the static figure portable.
from PIL import Image
with Image.open(R/'evaluation.png') as im:
    indexed=im.convert('RGB').quantize(colors=256)
indexed.save(R/'evaluation.png',dpi=(600,600),optimize=True)
