"""Render analysis figure solely from result JSON; save sufficient panel_data."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
R=Path('results')
def read(k):return json.loads((R/(k+'.json')).read_text())
def main():
    try: font_manager.findfont('Arial',fallback_to_default=False); font='Arial'
    except ValueError: font='Liberation Sans'
    plt.rcParams.update({'font.family':font,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
       'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold'})
    C=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
    p=read('primary')['summary']; q=read('chemical_blocking')['summary'];c=read('controls');l=read('latent_analysis');r=read('reliability');s=read('calibration')['score']
    names=['full','fine','rdkit','polymer','chain'];labels=['FTIR full','FTIR fine','RDKit','Polymer','Chain']
    fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained');ax=axes.ravel()
    d={}
    def title(a,k,v):a.set_title(f'{k}  {v}',loc='left',fontweight='bold',pad=10)
    x=np.arange(4);R2=[p['metrics'][k]['R2_by_seed'] for k in ('single','anchor','fusion')]+[q['metrics']['fusion']['R2_by_seed']]
    lab=['Best single','FTIR+Chain','Fusion','Chemical\nblock fusion']
    ax[0].boxplot(R2,tick_labels=lab,showmeans=True,widths=.47)
    ax[0].axhline(.7,c='k',ls=':',lw=1);ax[0].set_ylabel('Pooled OOF $R^2$');title(ax[0],'a','Grouped performance by seed')
    d['a']={'labels':lab,'values':R2,'target':.7}
    windows=['1120','1740','3200']; A=[p['contrasts']['axis_restore_'+k] for k in windows];B=[q['contrasts']['axis_restore_'+k] for k in windows]
    for i,ds in enumerate((A,B)):
        est=np.array([a['delta_R2'] for a in ds]);ci=np.array([a['CI90'] for a in ds]).T
        ax[1].errorbar(np.arange(3)+[-.15,.15][i],est,yerr=np.maximum(0,np.stack((est-ci[0],ci[1]-est))),capsize=4,fmt='o',c=C[i],label=['Canonical','Chemical blocks'][i])
    ticks=['1120–1200','1740–1800','3200–3400'];ax[1].set_xticks(range(3),ticks);ax[1].set_xlabel('Wavenumber (cm$^{-1}$)');ax[1].set_ylabel(r'Restoration $\Delta R^2$');ax[1].axhline(0,ls=':',c='k');ax[1].legend(frameon=False,fontsize=9);title(ax[1],'b','Restoring a deleted band with Ridge1')
    d['b']={'labels':ticks,'canonical':A,'chemical':B,'pointwise_CI90':True}
    pc=[l['modalities'][k]['pc1_oof']['r2'] for k in names];ridge=[l['modalities'][k]['ridge_oof']['r2'] for k in names]
    j=np.arange(5)
    ax[2].bar(j-.2,pc,.4,label='PC1',color=C[1]);ax[2].bar(j+.2,ridge,.4,label='Ridge1',color=C[3]);ax[2].set_xticks(j,labels,rotation=18);ax[2].axhline(0,c='k',lw=.6);ax[2].set_ylabel('OOF $R^2$, seed 42');ax[2].legend(frameon=False);title(ax[2],'c','Variance axes vs property axes')
    d['c']={'labels':labels,'pc1':pc,'ridge1':ridge}
    M=np.eye(5)
    for k,v in l['cross_modal'].items():
        a,b=map(names.index,k.split('|'));M[a,b]=M[b,a]=v['linear_cka']['median']
    im=ax[3].imshow(M,vmin=0,vmax=1,cmap='GnBu');ax[3].set_xticks(j,labels,rotation=28);ax[3].set_yticks(j,labels)
    for i in range(5):
        for k in range(5):ax[3].text(k,i,f'{M[i,k]:.2f}',ha='center',va='center',color='white' if M[i,k]>.65 else 'black')
    fig.colorbar(im,ax=ax[3],shrink=.76);title(ax[3],'d','Held-out linear CKA, fold median');d['d']={'labels':labels,'linear_CKA':M.tolist()}
    r0=r['combined'];d0=[r0[k] for k in ('in_domain','out_of_domain')]; ax[4].bar([0,1],[a['mae'] for a in d0],color=[C[2],C[0]],width=.58)
    ax[4].set_xticks([0,1],[f"Within support\n{d0[0]['groups']} groups",f"Low support\n{d0[1]['groups']} groups"])
    ax[4].set_ylabel('Group-balanced MAE (log10 Barrer)');title(ax[4],'e','Applicability domain');d['e']={'within':d0[0],'outside':d0[1]}
    levels=[.8,.9,.95]; v=[s['interval_diagnostics'][str(a)] for a in levels]; cov=[a['coverage_whole_group_fraction'] for a in v]
    ax[5].plot(levels,levels,'k:',label='Ideal');ax[5].plot(levels,cov,'o-',c=C[3],label='Observed');ax[5].set(xlim=(.78,.97),ylim=(.78,1.0),xlabel='Nominal coverage',ylabel='Whole-group coverage');ax[5].legend(frameon=False)
    title(ax[5],'f','Split conformal: coverage, not sharpness');d['f']={'nominal':levels,'observed':cov,'median_width':[a['median_finite_width'] for a in v]}
    fig.suptitle('Five-view CO2 permeability | internal grouped validation',fontsize=16,fontweight='bold')
    fig.savefig(R/'evaluation.png',dpi=600);plt.close(fig)
    payload=json.dumps({'plot_style':{'dpi':600,'font':font,'colors':C},'panel_data':d},indent=1,allow_nan=False)
    assert len(payload.encode())<10_000_000
    (R/'panel_data.json').write_text(payload+'\n')
if __name__=='__main__':main()
