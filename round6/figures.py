"""Rebuild the Round 6 diagnostic figure from aggregate JSON."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager

P=Path(__file__).resolve().parent
def read(p):
    return json.loads((P/p).read_text())
S=read('paper_transfer_results.json')
M=read('metadata_controls_results.json')
palette=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try:
    font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:
    font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(9,6.4),layout='constrained')
a,b,c,d=ax.ravel()
splits=['canonical','chemical']
sl=['Canonical groups','Chemical clusters']
sets=[(S,'locked_round3','Locked R3'),(S,'row_weighted_no_paper','Equal structure weight'),
      (S,'paper_intercept','Paper offset'),(M,'plus_metadata_committee','R3 + metadata'),
      (M,'catboost_ftir_pca','PCA + CatBoost'),(M,'catboost_ftir_pca_family','PCA + family + CatBoost')]
xx=np.arange(2)
rows=[]
for i,(src,k,n) in enumerate(sets):
    v=[src[s][k]['mean_r2'] for s in splits]
    rows.append({'label':n,'r2':v})
    a.bar(xx+(i-2.5)*.125,v,width=.12,label=n,color=palette[i])
a.axhline(.7,ls=':',c='#555555',lw=1);a.set(xticks=xx,xticklabels=sl,ylim=(0,1.05),ylabel='Mean pooled OOF $R^2$')
a.legend(frameon=False,ncols=2,fontsize=7,loc='upper center')
effects=[]
for i,(src,k,n) in enumerate(sets[1:4]):
    for j,s in enumerate(splits):
        q=src[s][k];r=q['delta_r2_from_locked']; l,h=q['paired_fixed_OOF_delta_CI90'];y=i+(j-.5)*.21
        b.hlines(y,l,h,color=palette[j+2],lw=1.6)
        b.scatter([r],[y],marker=['o','s'][j],color=palette[j+2],s=20,label=sl[j] if i==0 else None)
        effects.append(dict(label=n,split=sl[j],delta=r,ci90=[l,h],y=y))
b.axvline(0,ls=':',c='#555555');b.set(yticks=np.arange(3),yticklabels=[t[2] for t in sets[1:4]],xlabel=r'$\Delta R^2$ vs. locked R3');b.invert_yaxis()
bx=[-.01,-.005,0,.005,.010]
b.set_xticks(bx,labels=['−0.010','−0.005','0','0.005','0.010'])
b.legend(frameon=False,fontsize=7)
hh=S['external_prior']['held_paper_diagnostic'];hl=['All pairs','Unseen structure','Seen structure']
hx=np.arange(3)
hr={}
for i,(k,n) in enumerate([('row_weighted_no_paper','No offset'),('paper_intercept','Paper offset')]):
    rr=[hh[j]['row_MAE'][k] for j in ['all','unseen_structure','seen_structure']];hr[n]=rr
    c.bar(hx+(i-.5)*.28,rr,width=.26,label=n,color=palette[i+2])
c.set(xticks=hx,xticklabels=hl,ylabel='MAE (log₁₀ Barrer)',ylim=(0,.83));c.legend(frameon=False,fontsize=7)
p=S['provenance'];cnt=[[p['retained_measurements'],p['explicit_temperature_rows']],[p['structures'],p['explicit_temperature_structures']]]
for i,n in enumerate(['All screened','Explicit temperature']):
    vals=[z[i] for z in cnt];d.bar(xx+(i-.5)*.24,vals,width=.22,label=n,color=palette[i])
    for m,y in zip(xx,vals):d.text(m+(i-.5)*.24,y+5,str(y),ha='center',fontsize=8)
d.set(xticks=xx,xticklabels=['Measurements','Unique structures'],ylabel='Count',ylim=(0,370));d.legend(frameon=False,fontsize=7)
for p,t in zip([a,b,c,d],['a  Same full cohort, different model arms','b  Paired changes from the locked model',
                       'c  External held-publication check','d  Temperature coverage in Yang data']):
    p.set_title(t,loc='left',fontweight='bold')
fig.suptitle('Round 6 | Cross-publication offsets and materials metadata',fontsize=13,fontweight='bold')
fig.savefig(P/'evaluation.png',dpi=600)
result={'plot_style':{'font':font,'dpi':600,'palette':palette},'panel_data':{'a':{'split_labels':sl,'rows':rows,'threshold':.7},'b':{'effects':effects,'x_ticks':bx},
        'c':{'labels':hl,'row_MAE':hr,'n_pairs':[hh[j]['n_pairs'] for j in ['all','unseen_structure','seen_structure']]},
        'd':{'labels':['Measurements','Unique structures'],'columns':['All screened','Explicit temperature'],'counts':cnt}}}
s=json.dumps(result,indent=1,allow_nan=False)+'\n'
assert len(s.encode())<10_000_000
(P/'panel_data.json').write_text(s)
