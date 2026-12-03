"""Independently reproduce each one-PNG Stage-5 summary from its JSON."""
import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import PercentFormatter
from PIL import Image
P=Path(__file__).resolve().parent
C=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
FINE='FTIR fine_full';CHAIN='Chain';FS=[FINE,CHAIN]
K=[1,3,5,10,20]
LAB=['FTIR full','Fine core','Fine full','RDKit','Pretrained','Chain']
A=['strict','strict_alt','canonical']; T=['Strict A','Strict B','Canonical']
plt.rcParams.update({'font.family':'Arial' if any(q.name=='Arial' for q in font_manager.fontManager.ttflist) else 'Liberation Sans',
                     'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'mathtext.fontset':'dejavusans'})
def new(n,r,c,sub):
    j=json.loads((P/f'{n}_panel_data.json').read_text())
    f,ax=plt.subplots(r,c,figsize=(c*3.95,r*2.7),layout='constrained')
    f.suptitle(f'{n.upper()}  |  {sub}\nBath CO₂ permeability · Held-out polymer groups',fontsize=15,fontweight='bold')
    def title(ix,name):
        a=ax.ravel()[ix];a.set_title(f'{chr(97+ix)}   {name}',loc='left',fontsize=10.8,fontweight='bold',pad=7);return a
    return f,title,j['tests'],j['spaces']
def ends(f,n):
    x=P/f'{n}_summary.png'
    f.savefig(x,dpi=600,facecolor='white');plt.close(f)
    with Image.open(x) as z:q=z.convert('RGB').quantize(colors=256)
    q.save(x,dpi=(600,600),optimize=True)
def legend(a):a.legend(frameon=False,fontsize=7)
def mean(a):return np.nanmean(np.array(a,float),axis=0)
def bar2(a,U,V,labels,lab0='Fine full',lab1='Chain'):
    x=np.arange(len(U));a.bar(x-.16,U,.32,color=C[0],label=lab0);a.bar(x+.16,V,.32,color=C[3],label=lab1)
    a.set_xticks(x,labels,rotation=25,ha='right');legend(a)
def points(a,x,y,c,tag=None,m='o'):
    a.plot(x,y,marker=m,markersize=4,color=c,label=tag)
def forest(a,labels,series,zero=0,xlabel=None):
    x=np.arange(len(labels))
    for k,(V,I,L) in enumerate(series):
        V,I=np.asarray(V,float),np.asarray(I,float);lo,hi=I.T
        # Bootstrap percentiles may both be on one side of the sample estimate.
        y=x+(k-(len(series)-1)/2)*.18
        a.hlines(y,lo,hi,color=C[[0,3,2][k]],alpha=.85,lw=1.35)
        a.scatter(V,y,color=C[[0,3,2][k]],label=L,marker='os^'[k],s=22)
    a.axvline(zero,color='#67788c',lw=.9,ls='--');a.set_yticks(x,labels);a.invert_yaxis()
    if xlabel:a.set_xlabel(xlabel)
    legend(a)
def adplot(a,S):
    tw=a.twinx();tw.spines['right'].set_visible(True)
    for k,col in zip(FS,[C[0],C[3]]):
        p=S[k]['coverage'];x=[q['coverage'] for q in p]
        points(a,x,[q['R2']['HD RBF'] for q in p],col,'Fine' if k==FINE else k)
        tw.plot(x,[q['MAE']['HD RBF'] for q in p],'--',c=col,alpha=.6)
    a.xaxis.set_major_formatter(PercentFormatter(1));a.set_xlabel('Coverage');a.set_ylabel('R² (solid)');tw.set_ylabel('MAE (dashed)');legend(a)
def extreme(a,S):
    bar2(a,[S[k]['extreme_share_SSE'] for k in FS],[S[k]['max_cluster_share_SSE'] for k in FS],
         ['Fine full','Chain'],'Extreme 10%','Worst group');a.yaxis.set_major_formatter(PercentFormatter(1));a.set_ylabel('Share of SSE')
def plot_a():
    f,t,D,sp=new('5a',5,4,'Do local property directions generalize?')
    s=D['strict']['by_space'];R=lambda k,q='strict':D[q]['by_space'][k]
    d=lambda k,col,q='strict':mean([x[col] for x in R(k,q)['fold_diagnostics']])
    gp=lambda k,q='strict':R(k,q)['pairs']
    T0=['Near','Q2','Q3','Far']
    ax=t(0,'Fold-mean signed field alignment')
    ax.bar(range(6),[d(k,'train_geometry')[1] for k in sp],color=C[:6]);ax.set_xticks(range(6),LAB,rotation=25,ha='right');ax.set_ylabel('Share aligned to Ridge1')
    ax=t(1,'Global alignment on held-out points')
    bar2(ax,[d(FINE,'test_axis_cosine',z) for z in A],[d(CHAIN,'test_axis_cosine',z) for z in A],T);ax.set_ylabel('Mean |cosine|')
    ax=t(2,'Angular stability across group refits')
    bar2(ax,[d(FINE,'refit_stability',z) for z in A],[d(CHAIN,'refit_stability',z) for z in A],T);ax.set_ylabel('Signed cosine to full fit')
    ax=t(3,'Local–local coherence by distance')
    for k,col in zip(FS,[C[0],C[3]]):points(ax,T0,d(k,'signed_by_distance_quartile'),col,k.replace('FTIR fine_full','Fine full'))
    legend(ax);ax.set_ylabel('Signed cosine')
    ax=t(4,'Axial coherence by distance')
    for k,col in zip(FS,[C[0],C[3]]):points(ax,T0,d(k,'axial_by_distance_quartile'),col,k.replace('FTIR fine_full','Fine full'))
    legend(ax);ax.set_ylabel('Absolute cosine')
    ax=t(5,'Gradient magnitude eligibility')
    bar2(ax,[d(FINE,'test_gradient_eligibility',z) for z in A],[d(CHAIN,'test_gradient_eligibility',z) for z in A],T);ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax=t(6,'Refit stability vs applicability')
    for k,col in zip(FS,[C[0],C[3]]):points(ax,['<.45','.45–.55','.55–.65','.65–.75','≥.75'],d(k,'refit_stability_by_AD'),col,k.replace('FTIR fine_full','Fine full'))
    ax.set_xlabel('Nearest training Morgan distance');legend(ax)
    ax=t(7,'Gradient magnitude by modality')
    ax.bar(range(6),[d(k,'test_gradient_norm_median') for k in sp],color=C[:6]);ax.set_xticks(range(6),LAB,rotation=25,ha='right');ax.set_ylabel('Fold median gradient norm')
    labels=['Ridge1','Active1','PCA1','Local','Shuffled local']
    for j,k in enumerate([FINE,CHAIN]):
        ax=t(8+j,'Fine full: same eligible pairs' if j==0 else 'Chain: same eligible pairs')
        forest(ax,labels,[(gp(k,z)['rho'],gp(k,z)['CI95'],L) for z,L in zip(A[:2],T[:2])],xlabel='Distance-adjusted rank correlation')
    ax=t(10,'Local vs global on common rows')
    q=['fine','chain']
    bar2(ax,[D[z]['common_endpoints']['fine']['gain_local_ridge'] for z in A],[D[z]['common_endpoints']['chain']['gain_local_ridge'] for z in A],T)
    ax.axhline(0,color='#79869a',lw=1);ax.set_ylabel('Local − Ridge1')
    ax=t(11,'Does Chain benefit more than Fine?')
    forest(ax,T,[([D[z]['common_endpoints']['chain_minus_fine_gain_Ridge'] for z in A],
                  [D[z]['common_endpoints']['CI95_chain_minus_fine_gain_Ridge'] for z in A],'Paired cluster CI')],xlabel='Chain gain − Fine gain')
    ax=t(12,'Training gradient direction energy')
    for k,col in zip(FS,[C[0],C[3]]):
        points(ax,K,d(k,'unit_gradient_energy'),col,k.replace('FTIR fine_full','Fine full'))
        ax.plot(K,d(k,'gradient_energy'),'--',c=col,alpha=.65)
    ax.set_xticks(K);ax.set_ylim(.35,1.05);ax.set_ylabel('Cumulative energy');ax.set_xlabel('Unit (solid) / raw gradients (dashed)');legend(ax)
    ax=t(13,'Gradient effective rank')
    bar2(ax,[d(FINE,'effective_rank_unit',z) for z in A],[d(CHAIN,'effective_rank_unit',z) for z in A],T)
    ax=t(14,'Fine: angle evidence by AD')
    ax=t(14,'Fine full: angle evidence by AD'); bb=gp(FINE)['AD_bins']
    for j,k in enumerate([0,1,3,4]):points(ax,range(5),[None if z['rho'] is None else z['rho'][k] for z in bb],C[j],labels[k])
    ax.set_xticks(range(5),['<.45','.45–.55','.55–.65','.65–.75','≥.75']);legend(ax)
    ax=t(15,'Chain: angle evidence by AD');bb=gp(CHAIN)['AD_bins']
    for j,k in enumerate([0,1,3,4]):points(ax,range(5),[None if z['rho'] is None else z['rho'][k] for z in bb],C[j],labels[k])
    ax.set_xticks(range(5),['<.45','.45–.55','.55–.65','.65–.75','≥.75']);legend(ax)
    ax=t(16,'Low target tail sensitivity')
    bar2(ax,[gp(FINE)['rho'][3],gp(FINE)['exclude_low_tail_posthoc'][3]],[gp(CHAIN)['rho'][3],gp(CHAIN)['exclude_low_tail_posthoc'][3]],['All','Exclude low tail'])
    ax.set_ylabel('Local association')
    ax=t(17,'Shared pair counts')
    ax.bar(range(3),[D[z]['common_endpoints']['fine']['n_pairs'] for z in A],color=C[:3]);ax.set_xticks(range(3),T);ax.set_ylabel('Repeated pair records')
    adplot(t(18,'Coverage / accuracy'),D['strict']['common_AD']);extreme(t(19,'Extreme targets and clusters'),D['strict']['common_AD'])
    ends(f,'5a')
def plot_b():
    f,t,D,sp=new('5b',3,3,'How many directions retain prediction?')
    for j,k in enumerate(FS):
        for i,p in enumerate(A[:2]):
            ax=t(j*3+i,(k.replace('FTIR fine_full','Fine full')+' · '+T[i]));z=D[p][k]['curves']
            for a,c0 in [('Active',C[0]),('PCA',C[3])]:points(ax,K,[z[f'{a}{n}']['R2'] for n in K],c0,a)
            ax.axhline(z['HD RBF']['R2'],color=C[2],ls='--',lw=1,label='HD RBF');ax.axhline(z['Ridge1']['R2'],color=C[5],lw=1,ls=':',label='Ridge1')
            ax.set_xticks(K);ax.set_xlabel('Retained directions');ax.set_ylabel('Out-of-fold R²');legend(ax)
        ax=t(j*3+2,'Active vs HD RBF · '+k.replace('FTIR fine_full','Fine full'))
        series=[]
        for p,L in zip(A[:2],T[:2]):
            z=D[p][k]['curves'];h=[z[f'Active{n}'] for n in K]
            series.append(([x['R2']-z['HD RBF']['R2'] for x in h],[x['delta_HDRBF_CI95'] for x in h],L))
        forest(ax,[str(n) for n in K],series,xlabel='ΔR² vs HD RBF');ax.axvline(-.02,ls=':',color='#8a7181')
    ax=t(6,'Remove Ridge1 and refit')
    z=D['strict'];bar2(ax,[z[FINE]['curves'][k]['R2'] for k in ('HD Ridge','Orthogonal')],[z[CHAIN]['curves'][k]['R2'] for k in ('HD Ridge','Orthogonal')],['HD Ridge','Orthogonal HD'])
    ax.set_ylabel('Out-of-fold R²')
    adplot(t(7,'Coverage / accuracy'),D['strict']['common_AD']);extreme(t(8,'Extreme targets and clusters'),D['strict']['common_AD']);ends(f,'5b')
def plot_c():
    f,t,D,sp=new('5c',3,3,'What is carried by the early directions?')
    z=D['strict'];w=D['strict_alt']
    for i,k in enumerate([FINE,CHAIN,'RDKit']):
        ax=t(i,k.replace('FTIR fine_full','Fine full')+' · signed Ridge loadings')
        d=z['loadings'][k]['top_features'][:6];n=[a['feature'].replace(' | ',' ').replace(' heavy atom','') for a in d]
        x=np.arange(len(n));ax.barh(x,[a['mean_signed_loading'] for a in d],color=C[i]);ax.set_yticks(x,[s[:30] for s in n],fontsize=7)
        ax.invert_yaxis();ax.set_xlabel('Mean signed loading')
    for i,(k,h) in enumerate([(FINE,['intensity','shape','other']),(FINE,['900-1200','1500-1800','2800-3100','3100-3600']),(CHAIN,['N1','N3','N5'])]):
        ax=t(3+i,['Fine family removal','Selected Fine-window removals','Chain blocks removed'][i])
        def vals(s):return [s['drop_controls'][k][j] for j in h]
        forest(ax,h,[([v['point_delta_HDRidge'] for v in vals(s)],[v['delta_HDRidge_CI95'] for v in vals(s)],L) for s,L in [(z,T[0]),(w,T[1])]],xlabel='ΔR² vs whole HD Ridge')
    ax=t(6,'Fine energy across learned axes')
    x=np.arange(3);me=z['active_subspaces_descriptive'][FINE];h=['intensity','shape','other']
    for i,k in enumerate(['Ridge1','Active1','Active2_3']):
        ax.bar(x+(.23*(i-1)),[me[k][j]['energy_fraction'] for j in h],.22,label=k,color=C[i])
    ax.set_xticks(x,h);legend(ax);ax.set_ylabel('Squared loading share')
    adplot(t(7,'Coverage / accuracy'),z['common_AD']);extreme(t(8,'Extreme targets and clusters'),z['common_AD']);ends(f,'5c')
def plot_d():
    f,t,D,sp=new('5d',3,3,'Does a geometry-only router earn its use?')
    for i,k in enumerate(FS):
        ax=t(i,'Strict performance · '+k.replace('FTIR fine_full','Fine full')); arms=['Ridge1','HD Ridge','HD RBF','Active3','Router','CV selector']
        bar2(ax,[D['strict'][k]['arms'][a]['R2'] for a in arms],[D['strict_alt'][k]['arms'][a]['R2'] for a in arms],arms,T[0],T[1]);ax.set_ylabel('Out-of-fold R²')
    ax=t(2,'Router versus nested CV selector')
    forest(ax,LAB,[([D[p][k]['arms']['Router']['R2']-D[p][k]['arms']['CV selector']['R2'] for k in sp],
                   [D[p][k]['arms']['Router']['delta_inner_select_CI95'] for k in sp],L) for p,L in zip(A[:2],T[:2])],xlabel='Paired ΔR²')
    for i,k in enumerate(FS):
        ax=t(3+i,'Route frequencies · '+k.replace('FTIR fine_full','Fine full')); base=np.zeros(3)
        for j,h in enumerate(['Ridge1','HD Ridge','HD RBF','Active3']):
            v=np.array([D[p][k]['route_counts'].get(h,0) for p in A]);ax.bar(T,v,bottom=base,label=h,color=C[j]);base+=v
        ax.set_ylabel('Outer-fold count');legend(ax)
    ax=t(5,'Router versus fixed RBF')
    forest(ax,LAB,[([D[p][k]['arms']['Router']['R2']-D[p][k]['arms']['HD RBF']['R2'] for k in sp],
                   [D[p][k]['arms']['Router']['delta_HDRBF_CI95'] for k in sp],L) for p,L in zip(A[:2],T[:2])],xlabel='Paired ΔR²')
    Z={k:D['strict'][k]['AD'] for k in FS}
    adplot(t(6,'Coverage / accuracy'),Z)
    ax=t(7,'MAE from near to far')
    for k,z,col,name in zip(FS,Z.values(),[C[0],C[3]],['Fine full','Chain']):points(ax,['Near','Q2','Q3','Far'],z['nearest_vs_farthest_quartile_MAE'],col,name)
    ax.set_ylabel('HD RBF MAE');legend(ax)
    extreme(t(8,'Extreme targets and clusters'),Z);ends(f,'5d')
if __name__=='__main__':plot_a();plot_b();plot_c();plot_d()
