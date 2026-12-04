"""Render the grouped R11 full-path experiment from its aggregate JSON."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
H=Path(__file__).resolve().parent
COLORS=('#3C5488','#E64B35')
THREE=[('no_fine','No Fine'),('no_fine_1500',r'No Fine 1500–1800 cm$^{-1}$'),('no_chain','No Chain'),
       ('triangles_only','Triangle Chain'),('betti_only','Betti Chain'),('chain_masks_only','Chain masks only'),
       ('no_fine_no_chain','Neither'),('R11','Full R11')]
LAB=dict(THREE)
def draw(infile, outfile):
    D=json.loads(infile.read_text())['modes']
    NN=[x for x in ('strict','strict_alt') if x in D]
    font='Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
    plt.rcParams.update({'font.family':font,'font.size':10,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
    fig, axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for key,ax,l in zip(NN,axs[0],'ab'):
        Q=D[key]; kk=[k for k,s in THREE]
        a=np.array([Q['metrics'][k]['r2'] for k in kk])
        ci=np.array([Q['metrics'][k]['r2_ci95'] for k in kk])
        yy=np.arange(len(kk))
        ax.errorbar(a,yy,xerr=np.maximum(np.vstack([a-ci[:,0],ci[:,1]-a]),0),fmt='o',c=COLORS[0],capsize=2)
        ax.axvline(Q['metrics']['R11']['r2'],ls='--',c='#777777',lw=1)
        ax.set(yticks=yy,yticklabels=[LAB[k] for k in kk],xlabel=r'Held-out $R^2$',title=f'{l}   R11 all-path refits: '+('A' if key=='strict' else 'B'))
    base=D[NN[0]]
    pp=[k for k,v in base['contrasts'].items() if v['ci95_simultaneous_primary'] is not None]
    ax=axs[1,0]
    for i,key in enumerate(NN):
        q=D[key]['contrasts']; xx=np.array([q[k]['delta_r2'] for k in pp])
        ci=np.array([q[k]['ci95_simultaneous_primary'] for k in pp]); yy=np.arange(len(pp))+.16*(2*i-1)
        ax.errorbar(xx,yy,xerr=np.vstack([xx-ci[:,0],ci[:,1]-xx]),color=COLORS[i],fmt='o',capsize=2,label=('A' if i==0 else 'B'))
    ax.axvline(0,c='#777777',ls='--',lw=1)
    ax.set(yticks=np.arange(len(pp)),yticklabels=[' – '.join(LAB[x] for x in k.split('--')) for k in pp],
           xlabel=r'Paired $\Delta R^2$ (simultaneous 95% CI)',title='c   Prespecified contrasts')
    ax.legend(frameon=False)
    ax=axs[1,1]
    for i,key in enumerate(NN):
        Q=D[key]['metrics']; original=Q['R11']['mae']
        ax.barh(np.arange(len(THREE))+.16*(2*i-1),[Q[k]['mae']-original for k,l in THREE],
                height=.28,color=COLORS[i],label=('A' if i==0 else 'B'))
    ax.axvline(0,c='#777777',ls='--',lw=1)
    ax.set(yticks=np.arange(len(THREE)),yticklabels=[l for k,l in THREE],xlabel=r'$\Delta$ MAE vs R11 (log$_{10}$ Barrer)',title='d   Absolute error sensitivity')
    ax.legend(frameon=False)
    fig.savefig(outfile,dpi=600)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=H/'panel_data.json');p.add_argument('--out',type=Path,default=H/'evaluation.png')
    z=p.parse_args();draw(z.input,z.out)
