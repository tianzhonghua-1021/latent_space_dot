"""Render the Atlas 06 report from the aggregate JSON, without raw data."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

COL=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
NAMES={'morgan':'Morgan', 'motifs':'Chemical motifs','link_graph':'Linked graph','composition':'Composition',
       'joint_2axis':'Joint 2-axis','control_double_weight':'Composition x2',
       'motifs_vs_composition':'Motifs vs composition','link_graph_vs_composition':'Linked graph vs composition'}
def plot(data,path):
    font='Arial' if 'Arial' in {f.name for f in font_manager.fontManager.ttflist} else 'Liberation Sans'
    mpl.rcParams.update({'font.family':font,'font.size':10,'axes.titleweight':'bold',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
    fig,ax=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    tit=['A. Chemistry-group Bath CV','B. New polymers without FTIR',
         'C. Paired gains on new polymers','D. Absolute error and novelty',
         'E. Transfer of property ordering','F. What the frozen axes encode']
    for u,s in zip(ax.ravel(),tit):
        u.set_title(s,loc='left');u.grid(axis='x',alpha=.19);u.set_axisbelow(True)
    P=data['primary'];M=P['metrics'];ks=list(M);yy=np.arange(len(ks))
    names=[NAMES[k] for k in ks]
    ex=[M[k]['R2'] for k in ks]
    ba=[np.mean(data['bath']['nested'][k]) for k in ks]
    for k,v,u in [(ks,ba,ax[0,0]),(ks,ex,ax[0,1])]:
        u.barh(yy,v,color=COL[:len(k)]);u.set_yticks(yy,names);u.invert_yaxis();u.set_xlabel('Out-of-sample $R^2$')
        u.axvline(0,color='#555555',lw=.8)
        u.set_ylim(len(k)-.5,-1.05)
    ax[0,1].text(.98,.97,f"{P['n']} polymers / {P['groups']} clusters",transform=ax[0,1].transAxes,ha='right',va='top',fontsize=9)
    ax[0,0].text(.98,.97,f"{data['bath']['n']} Bath items / {data['bath']['groups']} clusters",transform=ax[0,0].transAxes,ha='right',va='top',fontsize=9)
    u=ax[0,2]
    for i,(k,d) in enumerate(P['contrasts'].items()):
        x=d['delta_R2'];l,h=d['family95']
        u.hlines(i,l,h,color=COL[i],lw=2);u.plot(x,i,'o',c=COL[i])
        c=data['one_per_cluster']['contrasts'][k]['delta_R2']
        u.plot(c,i,'D',color='#444444',mfc='white',ms=4,label='One per cluster' if i==0 else None)
    u.set_yticks(range(len(P['contrasts'])),[f"{NAMES[k]} vs {NAMES[d['baseline']]}" if '_vs_' not in k else NAMES[k]
                                             for k,d in P['contrasts'].items()]);u.invert_yaxis();u.axvline(0,ls=':',c='#444444')
    u.set_xlabel('Paired change in $R^2$ (99% bootstrap CI)');u.legend(fontsize=8)
    u=ax[1,0]
    for k in ('morgan','motifs','link_graph','joint_2axis'):
        u.plot([d['similarity_mean'] for d in P['AD']],[d['MAE'][k] for d in P['AD']],'-o',label=NAMES[k],c=COL[ks.index(k)])
    u.set_ylabel('MAE [log$_{10}$(Barrer)]');u.set_xlabel('Mean nearest Bath Tanimoto per bin');u.legend(fontsize=8)
    u=ax[1,1]
    for i,(k,z) in enumerate(data['secondary_alignment'].items()):
        if z['rho']:
            u.bar(np.arange(3)+(i-1)*.23,list(z['rho'].values()),width=.21,label=['Permeability residual','Diffusivity','Solubility'][i]+f" (n={z['n']})",color=COL[i])
    u.set_xticks(np.arange(3),['Motifs','Link graph','Composition']);u.axhline(0,ls=':',c='#444444')
    u.set_ylabel('Spearman $\u03c1$ (exploratory)');u.set_ylim(-.3,.75);u.legend(fontsize=8,loc='upper center')
    u=ax[1,2]
    z=data['bath']['axes']; m=z['motifs']; h=z['link_graph']
    show=[(name,v,COL[1]) for name,v in sorted(m.items(),key=lambda t:-abs(t[1]))[:3]]
    show+=[(name,v,COL[2]) for name,v in sorted(h.items(),key=lambda t:-abs(t[1]))[:3]]
    u.barh(range(len(show)),[v for _,v,_ in show],color=[c for _,_,c in show])
    u.set_yticks(range(len(show)),[k.replace('_',' ') for k,_,_ in show],fontsize=8.5);u.invert_yaxis();u.axvline(0,c='#444444',lw=.8)
    u.set_xlabel('Largest signed axis coefficients (Bath z scale)')
    fig.suptitle('Atlas 06 | Frozen repeat-graph axes on experimentally measured polymers',weight='bold')
    fig.savefig(path,dpi=600,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();plot(json.loads(a.data.read_text()),a.out)
