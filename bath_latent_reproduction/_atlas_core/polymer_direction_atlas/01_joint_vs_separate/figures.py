"""Render one figure using only panel_data.json."""
import os
from pathlib import Path
import json
import numpy as np
from matplotlib import pyplot as plt,font_manager
from matplotlib.ticker import PercentFormatter
from PIL import Image
P=Path(os.environ.get('ATLAS_STAGE_OUT', Path(__file__).resolve().parents[3]/'atlas01'));J=json.loads((P/'atlas01.json').read_text())
A=J['tests']['strict'];B=J['tests']['strict_alt'];G=J['tests']['canonical'];ks=J['budgets']
C=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148','#8491B4']
plt.rcParams.update({'font.family':'Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'Liberation Sans',
                     'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
f,ax=plt.subplots(3,4,figsize=(15,9.6),layout='constrained')
def a(i,s):
 t=ax.ravel()[i];t.set_title(f'{chr(97+i)}   {s}',loc='left',pad=8,fontweight='bold',fontsize=10.3);return t
def lg(x):x.legend(frameon=False,fontsize=7)
def curves(x,q,mode,root=False):
 M=q['metrics'];stem='R' if root else ''
 for col,t in [(C[0],'joint'),(C[3],'separate')]:
  x.plot(ks,[M[mode+'_'+t+stem+str(k)]['R2'] for k in ks],'-o',ms=4,color=col,label=t)
 if not root:
  x.plot(ks,[M[mode+'_pca'+str(k)]['R2'] for k in ks],':s',ms=3,color=C[5],label='PCA')
  x.scatter(5,M[mode+'_balanced5']['R2'],color=C[2],marker='D',s=24,label='one per view')
 x.axhline(M['r11']['R2'],color=C[2],lw=1,ls='--',label='locked R11')
 x.axhline(M[mode+'_five_full']['R2'],color=C[6],lw=1,ls=':',label='full 5 views')
 x.set_xticks(ks);x.set_xlabel('Total direction budget');x.set_ylabel('Out-of-fold R²');lg(x)
def forest(x,lab,F,label='Paired ΔR²'):
 for n,(k,L) in enumerate(F):
  y=np.arange(len(lab))+(n-(len(F)-1)/2)*.19
  I=np.asarray([q['CI95'] for q in k]);col=C[[0,3,2][n]]
  x.hlines(y,I[:,0],I[:,1],lw=1.25,color=col);x.scatter([q['delta'] for q in k],y,color=col,s=17,marker='os^'[n],label=L)
 x.axvline(0,lw=.9,ls='--',color='#708396');x.set_yticks(range(len(lab)),lab);x.invert_yaxis();x.set_xlabel(label);lg(x)
curves(a(0,'Standalone · strict A'),A,'branch')
curves(a(1,'Standalone · strict B'),B,'branch')
curves(a(2,'Stack replacement · strict A'),A,'stack')
curves(a(3,'Stack replacement · strict B'),B,'stack')
x=a(4,'Joint − separate at equal k')
forest(x,[str(k) for k in ks],[([Q['contrasts']['branch'][str(k)] for k in ks],s) for Q,s in [(A,'Strict A'),(B,'Strict B')]])
x=a(5,'Ridge-axis sensitivity at equal k')
forest(x,[str(k) for k in ks],[([Q['contrasts']['ridge_directions_branch'][str(k)] for k in ks],s) for Q,s in [(A,'Strict A'),(B,'Strict B')]])
x=a(6,'First joint direction: block weights')
D=A['decomposition']
for i,(n,s) in enumerate([('axis1_energy','PLS'),('ridge_first_axis_energy','Ridge'),('axis2_to5_energy','PLS 2–5')]):
 x.bar(np.arange(5)+(i-1)*.21,D[n],width=.20,color=C[i],label=s)
x.set_xticks(range(5),['FTIR','Fine','RDKit','Polymer','Chain'],rotation=22,ha='right');x.set_ylabel('Squared coefficient share');lg(x)
x=a(7,'Backmap to separate directions')
x.bar(np.arange(5)-.16,D['own_joint_block_vs_own_first_cosine'],width=.31,color=C[1],label='First PLS')
x.bar(np.arange(5)+.16,D['ridge_first_vs_own_first_cosine'],width=.31,color=C[3],label='First Ridge');lg(x)
x.set_xticks(range(5),['FTIR','Fine','RDKit','Polymer','Chain'],rotation=22,ha='right');x.set_ylim(0,1.12)
x.set_ylabel('Absolute cosine within each modality')
x=a(8,'Ablate one direction or a whole block')
k=['drop_contrast','drop_matched','drop_fine','drop_ftir','drop_both']
forest(x,['Fine contrast','Matched direction','Fine','FTIR','Fine & FTIR'],[([Q['contrasts']['drop_controls_branch'][n] for n in k],s) for Q,s in [(A,'Strict A'),(B,'Strict B')]],'ΔR² vs full five-view branch')
x=a(9,'Ridge components vs named observations')
p=[0,3,4,5,6,7]
extras=['rdkit: rd_HeavyAtoms','chain: N5_inter_repeat_contact_fraction_4A_mean']
p += [D['probe_names'].index(k) for k in extras if k in D['probe_names']]
M=np.array(D['ridge_probe_rank_correlations'],float)
M=M[p];im=x.imshow(M,aspect='auto',vmin=-1,vmax=1,cmap='RdBu_r')
x.set_yticks(range(len(p)),[D['probe_names'][i].replace('raw FTIR mean ','FTIR ').replace('fine: ','')[:22] for i in p],fontsize=7)
x.set_xticks(range(5),['FTIR','Fine','RDKit','Polymer','Chain'],rotation=35,ha='right',fontsize=8)
f.colorbar(im,ax=x,shrink=.68,label='Held-out ρ')
x=a(10,'Applicability vs training chemistry');tw=x.twinx();tw.spines['right'].set_visible(True)
for c,k,L in [(C[2],'r11','R11'),(C[0],'branch_joint5','Joint 5'),(C[3],'branch_separate5','Separate 5')]:
 q=A['AD']['coverage'];R=[r['coverage'] for r in q]
 x.plot(R,[r['R2'][k] for r in q],'-o',c=c,ms=3,label=L)
 tw.plot(R,[r['MAE'][k] for r in q],'--',c=c,alpha=.65)
x.xaxis.set_major_formatter(PercentFormatter(1));x.set_xlabel('Coverage (nearest chemistry first)');x.set_ylabel('R² (solid)');tw.set_ylabel('MAE (dashed)');lg(x)
x=a(11,'R11 error is not uniform'); n=A['AD']
x.barh(range(3),[n['extreme_fraction'],n['extreme_error_share'],n['max_group_error_share']],color=[C[3],C[0],C[5]])
x.set_yticks(range(3),['Extreme values\n(cohort)','Extreme values\n(SSE)','Worst cluster\n(SSE)']);x.invert_yaxis();x.xaxis.set_major_formatter(PercentFormatter(1))
f.suptitle('POLYMER DIRECTION ATLAS  /  01   |   Separate axes or joint axes?',fontsize=15,fontweight='bold')
out=P/'atlas01.png';f.savefig(out,dpi=600,facecolor='white');plt.close(f)
with Image.open(out) as im:q=im.convert('RGB').quantize(colors=256)
q.save(out,dpi=(600,600),optimize=True)
