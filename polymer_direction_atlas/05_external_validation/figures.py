"""Draw one aggregate figure from the frozen external-test JSON."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager

P=Path(__file__).resolve().parent
Z=json.loads((P/'panel_data.json').read_text())
rr=Z['tests'];R=rr['primary'];A=Z['external_input_audit']
C=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
plt.rcParams.update({'font.family':'Arial' if any(x.name=='Arial' for x in font_manager.fontManager.ttflist) else 'Liberation Sans',
    'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,3,figsize=(12.8,7.0),layout='constrained')
fig.suptitle('POLYMER DIRECTION ATLAS  /  05   |   Frozen structure-only external test',fontsize=14,fontweight='bold')
def panel(i,t):
    x=ax.ravel()[i];x.set_title(f'{chr(97+i)}   {t}',loc='left',fontweight='bold',fontsize=10);return x
AF=Z['bath_fit']['nested_seed_R2'];keys=list(AF)
labels=['Morgan 2D','+ Triangles RBF','+ Triangles linear','+ Betti RBF','+ Full Chain']
sel=np.arange(len(keys))
x=panel(0,'External screening and eligibility')
st=['Measured-label\ninput rows','Screened\nunique units','Cohort frozen\nbefore labels','Primary\nevaluable']
ob=[sum(v for k,v in A.items() if k in ('eligible raw rows','exact Yang overlap','invalid H-capped graph','exact Bath overlap','no valid two-ended pSMILES','near Bath overlap','N5 not constructible / atom limit')),
    Z['eligible_unique'],A['selected'],R['n']]
x.bar(range(4),ob,color=C[:4]);x.set_xticks(range(4),st,fontsize=7.7);x.set_ylabel('Count (rows or materials)')
for i,v in enumerate(ob):x.text(i,v+max(ob)*.015,str(v),ha='center',fontsize=8)
x.set_ylim(0,max(ob)*1.15)
x=panel(1,'Bath-only grouped CV')
g=np.stack([AF[k] for k in keys])
x.barh(sel,g.mean(1),color=C[3],alpha=.8)
for j,row in enumerate(g):x.scatter(row,np.full(len(row),j),s=13,color=C[4])
x.set_yticks(sel,labels);x.invert_yaxis();x.set_xlim(0,max(.50,float(g.max())+.04));x.set_xlabel('R² (nested CV, Bath only)')
x=panel(2,'External prediction performance')
if 'metrics' in R:
    v=[R['metrics'][k] for k in keys];ci=np.array([r['R2_CI95'] for r in v])
    x.hlines(sel,ci[:,0],ci[:,1],color=C[3],lw=1.3);x.scatter([r['R2'] for r in v],sel,c=[C[3],C[0],C[3],C[3],C[3]],s=22)
    x.axvline(0,lw=.8,ls='--',color='gray');x.set_xlabel('Held-out R² (95% CI)')
else:x.text(.05,.5,'Too few test groups',transform=x.transAxes)
x.set_yticks(sel,labels);x.invert_yaxis()
x=panel(3,'Paired gain over Morgan-only')
if 'metrics' in R:
    y=np.arange(4);v=[R['metrics'][k] for k in keys[1:]];ci=np.array([r['delta_R2_CI95'] for r in v])
    x.hlines(y,ci[:,0],ci[:,1],color=C[3],lw=1.3);x.scatter([r['delta_R2'] for r in v],y,c=[C[0],C[3],C[3],C[3]],s=25)
    x.axvline(0,lw=.8,ls='--',color='gray');x.set_xlabel('ΔR² (paired cluster bootstrap, 95% CI)')
    x.set_yticks(y,labels[1:]);x.invert_yaxis()
x=panel(4,'Domain under structure novelty')
if 'AD' in R:
    ds=R['AD'];sx=[r['mean_similarity'] for r in ds]
    for k,txt,col in zip(keys[:2],labels[:2],[C[3],C[0]]):
        x.plot(sx,[r['MAE'][k] for r in ds],'-o',color=col,label=txt)
    x.legend(frameon=False,fontsize=7)
x.set_xlabel('Nearest Bath Morgan similarity (bin mean)');x.set_ylabel(r'MAE (log$_{10}$ Barrer)')
x=panel(5,'Triangle sensitivity to eligibility')
plotlist=[('Strict N3 + N5',rr['primary']),('Repeat-unit screen only',rr['original_screen'])]
if 'n3_exploratory' in Z:
    plotlist += [('N3 only, matched*',Z['n3_exploratory']['N3_matched']),('N3 only, expanded*',Z['n3_exploratory']['N3_expanded'])]
for i,(lab,v) in enumerate(plotlist):
    if 'metrics' not in v:continue
    p=v['metrics']['triangle_RBF'];x.hlines(i,*p['delta_R2_CI95'],lw=1.2,color=C[3]);x.scatter([p['delta_R2']],[i],c=C[0] if i<2 else C[2],s=24)
x.axvline(0,lw=.8,ls='--',color='gray');x.set_xlabel('ΔR² (95% CI); * exploratory')
x.set_yticks(range(len(plotlist)),[f'{lab} (n={v["n"]})' for lab,v in plotlist],fontsize=7.6);x.invert_yaxis()
fig.savefig(P/'evaluation.png',dpi=600,facecolor='white')
