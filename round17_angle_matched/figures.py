"""Make one 600-DPI scientific figure from aggregate data only."""
import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import PercentFormatter
from PIL import Image

R=Path(__file__).resolve().parent
D=json.loads((R/'panel_data.json').read_text())
X=D['tests']['strict']['summary'];Y=D['tests']['strict_alt']['summary']; Z=D['reference_3f']
C=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
plt.rcParams.update({'font.family':'Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'Liberation Sans',
                     'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'mathtext.fontset':'dejavusans'})
F,A=plt.subplots(3,3,figsize=(13.2,10.2),layout='constrained')
def title(ax,c,y):ax.set_title(f'{c}   {y}',loc='left',fontweight='bold',fontsize=11,pad=8)
def stats(ax,names,cases,j=0):
    for i,s in enumerate(cases):
        for k,r in enumerate(s):
            if r is None:continue
            col=C[[0,3,2][i%3]]; mm='os^'[i%3]
            v=r['delta' if j==0 else 'hit'];lo,hi=r['conditional_CI95'][j]
            ax.errorbar(v,k+(i-(len(cases)-1)/2)*.20,xerr=[[v-lo],[hi-v]],color=col,fmt=mm,capsize=3)
    ax.axvline(0 if j==0 else .5,ls='--',lw=1,color='#596571');ax.set_yticks(range(len(names)),names);ax.invert_yaxis()
    ax.set_xlabel(r'Change in measured $|\Delta \log_{10} P|$' if j==0 else 'More aligned has larger measured gap')
    if j:ax.xaxis.set_major_formatter(PercentFormatter(1))
def legend(ax,labels):
    for i,s in enumerate(labels):
        ax.scatter([],[],label=s,color=C[[0,3,2][i%3]],marker='os^'[i%3],s=20)
    ax.legend(frameon=False,fontsize=8,loc='best')
ax=A[0,0];title(ax,'a','Same distance, different angle')
ax.annotate('',xy=(2,0),xytext=(0,0),arrowprops={'arrowstyle':'->','color':'#596571','lw':1.4})
v=[(.39,C[0],'B: closer to axis'),(1.28,C[3],'C: farther from axis')]
for phi,col,nm in v:
    p=np.array([np.cos(phi),np.sin(phi)]);ax.plot([0,p[0]],[0,p[1]],color=col,lw=2)
    ax.scatter(*p,color=col,s=30);ax.text(p[0]+.07,p[1],nm,color=col,va='center',fontsize=9)
    t=np.linspace(0,phi,50);r=.29 if phi<1 else .45;ax.plot(r*np.cos(t),r*np.sin(t),color=col)
ax.scatter(0,0,color='k',s=23);ax.text(-.04,-.13,'A: shared anchor');ax.text(1.06,-.12,'Increasing property axis');ax.text(.12,1.28,'Compare both measured gaps',fontsize=9)
ax.set(xlim=(-.1,2.05),ylim=(-.19,1.55),aspect='equal');ax.set_axis_off()
ax=A[0,1];title(ax,'b','Does the property gap get larger?')
stats(ax,['Saved 3f (canonical)','Strict split A','Strict split B'],[[Z['ridge'],X['FTIR full'],Y['FTIR full']]])
ax=A[0,2];title(ax,'c','Is the hypothesis space-dependent?')
spaces=['FTIR full','FTIR fine_full','RDKit','Polymer','Chain','Aligned 3D','Fine aligned 3D']
stats(ax,['FTIR full','FTIR Fine','RDKit','Pretrained','Chain','FTIR aligned 3D','Fine aligned 3D'],[[Q[k] for k in spaces] for Q in [X,Y]]);legend(ax,['Strict A','Strict B'])
ax=A[1,0];title(ax,'d','Distance calipers and structure match')
K=['0.05','FTIR full','0.15','FTIR + Morgan distance matched']
stats(ax,['5%','10% (primary)','15%','10% + Morgan'],[[Q[k] for k in K] for Q in [X,Y]])
ax=A[1,1];title(ax,'e','When does the direction win?')
k=['FTIR full','FTIR fine_full','RDKit','Aligned 3D','Fine aligned 3D']
stats(ax,['FTIR full','FTIR Fine','RDKit','FTIR aligned 3D','Fine aligned 3D'],[[Q[u] for u in k] for Q in [X,Y]],1)
ax=A[1,2];title(ax,'f','Axis and missingness controls')
k=['Active1','PC1','Shuffled-label axis','Fine no-impute sensitivity','Fine missingness alone']
stats(ax,['FTIR Active1','FTIR PC1','FTIR shuffled labels','Fine without imputation','Fine masks only'],[[Q[u] for u in k] for Q in [X,Y]])
ax=A[2,0];title(ax,'g','Applicability of the FTIR Ridge model')
obj=D['tests']['strict']['AD'];t=ax.twinx();t.spines['right'].set_visible(True)
cov=obj['coverage'];p=[q['coverage'] for q in cov]
for i,(col,s) in enumerate(zip([C[0],C[3]],['HD Ridge','Orthogonal Ridge'])):
    ax.plot(p,[z['R2'][i] for z in cov],'-o',c=col,label=s,ms=4)
    t.plot(p,[z['MAE'][i] for z in cov],'--',c=col,alpha=.75)
ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Coverage by training chemistry');ax.set_ylabel(r'$R^2$ (solid)');t.set_ylabel('MAE (dashed)');ax.legend(frameon=False,fontsize=8)
ax=A[2,1];title(ax,'h','Are gains consistent across splits?')
for i,(Q,color) in enumerate([(X,C[0]),(Y,C[3])]):
    for j,key in enumerate(['FTIR full','FTIR fine_full','RDKit','Aligned 3D','Fine aligned 3D']):
        q=Q[key]['seed_delta'];ax.scatter(q,np.repeat(j+(i-.5)*.2,len(q)),s=18,color=color,marker='os'[i])
ax.axvline(0,ls='--',lw=1,color='#596571');ax.set_yticks(range(5),['FTIR full','FTIR Fine','RDKit','FTIR aligned 3D','Fine aligned 3D']);ax.invert_yaxis()
ax.set_xlabel(r'Per-seed change in measured $|\Delta \log_{10} P|$')
ax=A[2,2];title(ax,'i','Extreme targets and worst cluster')
v=[obj['extreme_share_items'],obj['extreme_share_SSE'],obj['largest_cluster_share_SSE']]
ax.barh(range(3),v,color=[C[3],C[0],C[5]]);ax.set_yticks(range(3),['Extreme targets\n(cohort share)','Extreme targets\n(error share)','Largest cluster\n(error share)'])
ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Fraction of cohort / HD Ridge SSE')
F.suptitle('BATH CASE STUDY  |  Does the property angle matter at matched distance?',fontsize=16,fontweight='bold')
p=R/'evaluation.png';F.savefig(p,dpi=600,facecolor='white');plt.close(F)
with Image.open(p) as im:q=im.convert('RGB').quantize(colors=256)
q.save(p,dpi=(600,600),optimize=True)
