"""Combine two analyses into aggregate replot JSON and one 600 DPI figure."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
COL=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
plt.rcParams.update({'font.family':'Arial' if any(x.name=='Arial' for x in font_manager.fontManager.ttflist) else 'Liberation Sans','font.size':8,'figure.dpi':150,'axes.spines.top':False,'axes.spines.right':False})

def draw(ax,J):
    S=J['schedules']; names=list(S); u=np.arange(5)
    q=['pca5','separate5','joint5','late1','full_linear']
    for s,o,c in zip(names,[-.14,.14],COL):
        vals=[S[s]['scores'][k]['R2'] for k in q]
        ax[0].bar(u+o,vals,.27,color=c,label=s)
    ax[0].set_xticks(u,['PCA 5','Separate 5','Joint 5','Late 1','Full linear']);ax[0].set_ylabel('Held-out R²');ax[0].legend(ncol=2,frameon=False,loc='upper left')
    ax[0].axhline(0,lw=.5,c='grey')
    C=['without_full','without_fine','without_rdkit','without_polymer','without_chain','not_band','no_FWHM']
    N=['Full IR','Fine IR','RDKit','Polymer','Chain','1500–1800','Fine FWHM']
    C,N=zip(*[(k,l) for k,l in zip(C,N) if k in S['A']['scores']])
    cut=len(C); checks=[k+' minus late1' for k in C]
    if 'triangle' in S['A']['scores']:
        checks+=['triangle minus without_chain','betti minus without_chain']; N=(*N,'+ Triangle RBF','+ Betti RBF')
        ax[1].axhline(cut-.5,lw=.45,c='grey',ls='--')
    for s,o,c in zip(names,[-.12,.12],COL):
        v=[S[s]['contrasts'][k] for k in checks]; m=np.array([z['delta'] for z in v]);lo,hi=np.array([z['simul_CI95'] for z in v]).T
        ax[1].errorbar(m,np.arange(len(v))+o,xerr=(m-lo,hi-m),fmt='o',color=c,ms=3.5,elinewidth=.7,capsize=2)
    ax[1].axvline(0,lw=.5,c='grey');ax[1].set_yticks(np.arange(len(N)),N);ax[1].invert_yaxis();ax[1].set_xlabel('Refit deletion / add-back ΔR² (simult. 95% CI)')
    configs=['joint5','joint15','joint40','pca40','full_linear','additive_rbf','joint_rbf']
    labels=['Joint 5','Joint 15','Joint 40','PCA 40','Full lin.','Add. RBF','Joint RBF']
    for s,c in zip(names,COL):
        ax[2].plot(np.arange(len(configs)),[S[s]['scores'][p]['R2'] for p in configs],color=c,marker='o',ms=4)
    ax[2].set_xticks(np.arange(len(configs)),labels,rotation=22,ha='right');ax[2].set_ylabel('Held-out R²')
    dst=['0','1','2','3']
    for s,c in zip(names,COL):
        w=[S[s]['applicability_distance_quartiles'][h] for h in dst]
        ax[3].plot([d['distance_mean'] for d in w],[d['MAE'] for d in w],color=c,marker='o',ms=4)
    ax[3].set_xlabel('Mean nearest train Morgan distance');ax[3].set_ylabel('Late-axis MAE (K)')
    for a in ax:a.grid(axis='y',alpha=.16);a.set_axisbelow(True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('measured','proxy','out'): p.add_argument('--'+k,type=Path,required=True)
    u=p.parse_args()
    J={k:json.loads(v.read_text()) for k,v in [('measured',u.measured),('proxy',u.proxy)]}
    u.out.mkdir(parents=True,exist_ok=True)
    F,A=plt.subplots(2,4,figsize=(15.3,5.8),layout='constrained')
    for row,(k,D) in enumerate(J.items()):
        draw(A[row],D)
        for q,lab in enumerate(['Matched directions','Feature-block tests','Input rank vs. readout','Chemical domain']):
            title=f'{"abcdefgh"[4*row+q]}. {lab}'
            if q==0:title+='\n'+('Measured Bath FTIR' if row==0 else 'Calculated N1 IR proxy')+f" · {D['audit']['n']} items"
            A[row,q].set_title(title,loc='left',fontweight='bold')
    F.suptitle('Atlas 07 · Predictive axes for glass-transition temperature under polymer group holdout',fontweight='bold')
    F.savefig(u.out/'evaluation.png',dpi=600,bbox_inches='tight')
    (u.out/'panel_data.json').write_text(json.dumps(J,indent=2,allow_nan=False)+'\n',encoding='utf-8')
if __name__=='__main__':main()
