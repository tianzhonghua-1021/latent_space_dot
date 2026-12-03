"""Render six panels and write self-contained plotting data."""
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager

P=Path(__file__).resolve().parent
def read(s):
    p=P/(s+'.json')
    if p.exists():return json.loads(p.read_text())
    with gzip.open(str(p)+'.gz','rt',encoding='utf-8') as f:return json.load(f)
A=read('fixed_final'); H=read('property_confirmed'); C=read('chemical'); Q=read('probe')
colors=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try:
    font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,
                     'mathtext.fontset':'dejavusans'})
fig,ax=plt.subplots(3,2,figsize=(11,10.2),layout='constrained'); a,b,c,d,e,f=ax.ravel()
D={}
splits=['canonical','chemical']; splitlabels=['Repeat-unit grouping','Chemical-cluster grouping']
test={'Fine: front 8 PCs':'front8','Fine: tail after 8 PCs':'tail8','Fine: missingness':'fine_mask',
      'Fine: tail shape':'fine_tail_shape','Full FTIR: CO₂ axis':'full_co2_axis','FTIR axis + Fine tail':'axis_plus_tail'}
data=[]
for i,(label,key) in enumerate(test.items()):
    for j,s in enumerate(splits):
        x=A[s]['arms'][key]; y=i+(j-.5)*.22; lo,hi=x['paired_fixed_OOF_delta_CI90']
        a.hlines(y,lo,hi,color=colors[j+2],lw=1.8)
        a.scatter(x['delta_r2_from_locked'],y,c=colors[j+2],s=19,marker='os'[j],label=splitlabels[j] if i==0 else None)
        data.append({'label':label,'split':splitlabels[j],'y':y,'point':x['delta_r2_from_locked'],'range90':[lo,hi],'R2':x['mean_r2']})
a.axvline(0,c='#555555',ls=':',lw=1)
a.set(yticks=np.arange(len(test)),yticklabels=list(test),ylim=(len(test)+.45,-.5),xlabel='Change in pooled CO₂ $R^2$ vs. R3')
a.legend(loc='lower right',frameon=False,fontsize=7)
D['a']={'estimates':data}
rows=['fingerprint_1120','amide_I','carbonyl_1740','CH_stretch','OH_NH_3200','Fine 900-1200 RMS width','Fine 1500-1800 Area']
row_names=['1120–1200','1590–1690','1740–1800','2800–3000','3200–3400','Fine 900–1200 width','Fine 1500–1800 area']
cols=['rdkit__RBF','polymer__RBF','chain__RBF','structure__linear','structure__RBF','structure__pca8','structure__tail8','ftir_outside__RBF','fine_outside__RBF']
names=['RDKit\nRBF','Polymer\nRBF','Chain\nRBF','All struct.\nlinear','All struct.\nRBF','All struct.\nPC 1–8','All struct.\nPC tail','Other FTIR\nRBF','Other Fine\nRBF']
M=np.array([[Q['chemical']['cross_recovery'][k][t]['r2'] for t in cols] for k in rows])
im=b.imshow(M,cmap='RdBu',vmin=-.7,vmax=.7,aspect='auto')
b.set(yticks=np.arange(len(rows)),yticklabels=row_names,xticks=np.arange(len(cols)),xticklabels=names)
b.tick_params(axis='x',labelsize=6.8)
for i,j in np.ndindex(M.shape):b.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',fontsize=6.5,color='white' if abs(M[i,j])>.47 else 'black')
fig.colorbar(im,ax=b,label='Held-out spectral $R^2$',shrink=.8)
D['b']={'rows':row_names,'cols':names,'R2':M.tolist(),'color_lim':[-.7,.7]}
B={'1120–1200':'fingerprint_1120','1490–1580':'amide_II','1740–1800':'carbonyl_1740','3200–3400':'OH_NH_3200'}
T=[]
for i,(label,key) in enumerate(B.items()):
    for j,(arm,lab) in enumerate([('drop','Drop'),('replace_shared','Restore shared'),('replace_private','Restore private')]):
        q=H['chemical']['matched_core'][f'{key}__{arm}']; y=i+(j-1)*.22; lo,hi=q['paired_fixed_OOF_delta_CI90']
        c.hlines(y,lo,hi,color=colors[j],lw=1.6)
        c.scatter(q['delta_r2_from_locked'],y,c=colors[j],s=20,marker='os^'[j],label=lab if i==0 else None)
        T.append({'band':label,'arm':lab,'y':y,'delta':q['delta_r2_from_locked'],'CI90':[lo,hi]})
c.axvline(0,c='#555555',ls=':',lw=1)
c.set(yticks=np.arange(len(B)),yticklabels=list(B),ylim=(len(B)+.3,-.48),xlabel='Change in CO₂ $R^2$ vs. matched FTIR + Chain core')
c.legend(loc='lower right',frameon=False,fontsize=7,ncols=2)
D['c']={'estimates':T,'matched_core':H['chemical']['matched_core']['core8']['mean_r2']}
K=C['spectra']; w=K['w'];d.axvspan(1740,1800,color='#aaa9a6',alpha=.18)
for i,(k,s) in enumerate(K['curves'].items()):
    lo,med,hi=s['quartiles'];d.plot(w,med,color=colors[i],lw=1.5,label=k.replace('_',' ') + f" (g={s['n_clusters']})")
    d.fill_between(w,lo,hi,color=colors[i],alpha=.11,lw=0)
d.set(xlabel=r'Wavenumber (cm$^{-1}$)',ylabel='Scaled absorbance')
d.legend(frameon=False,fontsize=7)
D['d']={**K,'shaded_window':[1740,1800]}
methods=['RDKit','Pretrained','Chain']
checks=['fingerprint_1120','carbonyl_1740','Fine 1500-1800 Area','Fine 3100-3600 Area','unexplained_CO2']
J=[]
for i,key in enumerate(checks):
    for j,m in enumerate(methods):
        h=C['conditional_property_directions'][m][key]; lo,hi=h['CI90_pointwise'];y=i+(j-1)*.19
        e.hlines(y,lo,hi,color=colors[j+2],lw=1.4)
        e.scatter(h['rho'],y,c=colors[j+2],s=17,marker='os^'[j],label=m if i==0 else None)
        J.append({'row':key,'direction':m,'y':y,'rho':h['rho'],'CI90':[lo,hi]})
e.axvline(0,c='#555555',ls=':',lw=1)
e.set(yticks=np.arange(len(checks)),yticklabels=['1120–1200','1740–1800','Fine 1500–1800 area','Fine 3100–3600 area','CO₂ residual'],
      ylim=(len(checks)+.45,-.5),xlabel='Held-out Spearman ρ after removing motif effects')
e.legend(loc='lower right',ncols=3,fontsize=7,frameon=False)
D['e']={'estimates':J}
J={}
for i,(k,label) in enumerate([('OH_NH_3200','3200–3400 / RDKit'),('fingerprint_1120','1120–1200 / Chain'),('Fine 1500-1800 Area','Fine area / all structure')]):
    r=C['variance_concentration'][k]; yy=[v['r2'] for v in r]; x=[v['n_removed_in_diagnostic'] for v in r]
    f.plot(x,yy,c=colors[i],marker='os^'[i],lw=1.3,label=label)
    J[label]={'removed_groups':x,'OOF_R2':yy,'removed_variance_fraction':[v['removed_fraction_of_full_endpoint_SS'] for v in r]}
f.axhline(0,c='#555555',ls=':',lw=1)
f.set(xticks=[0,1,3],xlabel='High-variance groups omitted only for sensitivity',ylabel='Held-out spectral $R^2$')
f.legend(frameon=False,fontsize=7,loc='lower left')
D['f']=J
for o,title in zip(ax.ravel(),['a  Which directions improve CO₂ prediction?','b  Recoverability is a different target',
                              'c  Measured band vs. recovered or private signal','d  The 1740 window can cut the carbonyl shoulder',
                              'e  Property directions after motif adjustment','f  Spectral scores can be dominated by one group']):
    o.set_title(title,loc='left',fontweight='bold')
fig.savefig(P/'evaluation.png',dpi=600)
data=json.dumps({'dpi':600,'font':font,'palette':colors,'panel_data':D},ensure_ascii=False,indent=1,allow_nan=False)+'\n'
assert len(data.encode())<10_000_000
(P/'panel_data.json').write_text(data)
