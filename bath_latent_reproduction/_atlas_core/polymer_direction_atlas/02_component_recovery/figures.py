"""Render the one aggregate Atlas 02 figure from panel_data.json."""
import os
from pathlib import Path
import json
import numpy as np
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import PercentFormatter
from PIL import Image

P=Path(os.environ.get('ATLAS_STAGE_OUT', Path(__file__).resolve().parents[3]/'atlas02'))
J=json.loads((P/'atlas02.json').read_text())
A=J['tests']['strict'];B=J['tests']['strict_alt'];F=J['score_order']
C=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
sch=['Strict A','Strict B']
plt.rcParams.update({'font.family':'Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'Liberation Sans',
                     'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
f,ax=plt.subplots(3,4,figsize=(16.3,9.5),layout='constrained')
f.suptitle('POLYMER DIRECTION ATLAS  /  02   |   Which components can replace each other?',fontsize=15,fontweight='bold')
def a(i,s):
 t=ax.ravel()[i];t.set_title(f'{chr(97+i)}   {s}',loc='left',pad=9,fontweight='bold',fontsize=10.5);return t
def lg(x):x.legend(frameon=False,fontsize=7)
def forest(x,lab,series,label='Paired ΔR²',ci='CI95'):
 for n,(rr,L) in enumerate(series):
  iy=np.arange(len(lab))+(n-(len(series)-1)/2)*.18
  I=np.array([q[ci] for q in rr]);col=C[[0,3,2][n]]
  x.hlines(iy,I[:,0],I[:,1],lw=1.35,color=col);x.scatter([q['delta'] for q in rr],iy,color=col,s=20,marker='os^'[n],label=L)
 x.axvline(0,lw=.85,ls='--',color='#75869a')
 x.set_yticks(range(len(lab)),lab);x.invert_yaxis();x.set_xlabel(label);lg(x)
x=a(0,'What the frozen score is using')
forest(x,F,[([S['removal']['frozen']['single'][k] for k in F],L) for S,L in zip((A,B),sch)],'ΔR² after zeroing component')
x=a(1,'Can the score recover after refit?')
forest(x,F,[([S['removal']['refit']['single'][k] for k in F],L) for S,L in zip((A,B),sch)],'ΔR², simultaneous 95% intervals','simultaneous_CI95')
x=a(2,'Refit within the R11 committee')
forest(x,F,[([S['removal']['stack_refit']['single'][k] for k in F],L) for S,L in zip((A,B),sch)],'ΔR² vs full replacement')
labels=list(A['removal']['refit']['paired'])
x=a(3,'Double removal before vs after refit')
forest(x,labels,[([A['removal'][z]['paired'][k]['joint_drop'] for k in labels],L) for z,L in [('frozen','Frozen A'),('refit','Refit A')]],'ΔR², same held-out clusters')
x=a(4,'Refit recovery at fixed prior weight')
forest(x,F,[([Q['removal']['fixed_prior'][k]['recovery_vs_frozen'] for k in F],L) for Q,L in zip((A,B),sch)],
       'ΔR² vs frozen deletion')
x=a(5,'Can one score recover another?')
m=np.array([[A['recovery'][k][j]['Q2'] if k!=j else np.nan for j in F+['all_other']] for k in F])
cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#e9eef5')
im=x.imshow(m,aspect='auto',vmin=-.8,vmax=.8,cmap=cmap)
x.set_xticks(range(6),F+['All other'],rotation=20,ha='right',fontsize=8);x.set_yticks(range(5),F,fontsize=8)
x.set_xlabel('Predictor');x.set_ylabel('Omitted score')
for i in range(5):
 for j in range(6):
  if np.isfinite(m[i,j]):x.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if m[i,j]>.57 or m[i,j]<-.53 else '#233347')
f.colorbar(im,ax=x,shrink=.65,pad=.02,label='Held-out Q²')
x=a(6,'Restore with a learned score proxy')
forest(x,F,[([S['recovery'][k]['all_other']['imputed_addback'] for k in F],L) for S,L in zip((A,B),sch)],'ΔR² vs frozen zero fill')
x=a(7,'Shapley allocation of gain')
forest(x,F,[([S['removal']['refit']['shapley'][k] for k in F],L) for S,L in zip((A,B),sch)],'Allocations of gain over no view + prior')
x=a(8,'Actual score component magnitudes')
u=np.arange(5)
for i,Q in enumerate((A,B)):
 x.bar(u+(i-.5)*.32,np.sqrt(Q['components']['component_squares']),.30,color=C[[0,3][i]],label=sch[i])
x.set_xticks(u,F,rotation=23,ha='right');x.set_ylabel('Held-out RMS in log₁₀ Barrer');lg(x)
x=a(9,'Named features vs prediction components')
D=A['components']['named_probes']
p=['raw FTIR mean 1120-1200','raw FTIR mean 3200-3400','fine: 2800-3100 Area','fine: 3100-3600 Area','rdkit: rd_HeavyAtoms','chain: N5_inter_repeat_contact_fraction_4A_mean']
p=[k for k in p if k in D]; M=np.array([D[k] for k in p],float)
im=x.imshow(M,aspect='auto',vmin=-1,vmax=1,cmap='RdBu_r')
x.set_xticks(range(5),F,rotation=27,ha='right',fontsize=8)
x.set_yticks(range(len(p)),[k.replace('raw FTIR mean ','FTIR ').replace('fine: ','').replace('rdkit: rd_','').replace('chain: N5_inter_repeat_contact_fraction_4A_mean','N5 contact 4A')[:25] for k in p],fontsize=7)
f.colorbar(im,ax=x,shrink=.66,label='Held-out ρ')
x=a(10,'Coverage by training chemistry')
tw=x.twinx();tw.spines['right'].set_visible(True)
for co,k,L in [(C[2],'r11','Locked R11'),(C[0],'refit_31','All five'),(C[3],'refit_15','Without Chain')]:
 v=A['AD']['coverage'];cv=[q['coverage'] for q in v]
 x.plot(cv,[q['R2'][k] for q in v],'-o',c=co,ms=3,label=L)
 tw.plot(cv,[q['MAE'][k] for q in v],'--',c=co,alpha=.65)
x.xaxis.set_major_formatter(PercentFormatter(1));x.set_xlabel('Coverage');x.set_ylabel('R² (solid)');tw.set_ylabel('MAE (dashed)');lg(x)
x=a(11,'Full-score error concentration');q=A['AD']
x.barh(range(3),[q['extreme_share_items'],q['extreme_SSE'],q['worst_group_SSE']],color=[C[3],C[0],C[5]])
x.set_yticks(range(3),['Extreme targets\n(cohort)','Extreme targets\n(SSE)','Worst group\n(SSE)']);x.invert_yaxis()
x.xaxis.set_major_formatter(PercentFormatter(1))
p=P/'atlas02.png';f.savefig(p,dpi=600,facecolor='white');plt.close(f)
with Image.open(p) as im:q=im.convert('RGB').quantize(colors=256)
q.save(p,dpi=(600,600),optimize=True)
