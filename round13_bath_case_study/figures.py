"""Draw the Bath case study and save numerical panel data."""
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
P=Path(__file__).resolve().parent
def read(n):
    q=P/(n+'.json')
    if q.exists():return json.loads(q.read_text())
    with gzip.open(str(q)+'.gz','rt',encoding='utf-8') as f:return json.load(f)
C=read('cat'); R=read('restore_final_Ridge'); A=read('restore_final_CatBoost')
Q=read('recovery');F=read('fine'); I=read('interaction_alternate'); ST=read('structure_control')
colors=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(3,2,figsize=(11,10),layout='constrained')
a,b,c,d,e,f=ax.ravel(); panel={}

S=['canonical','chemical']; Slabel=['Repeat-unit grouping','Chemical clusters']
y0=np.arange(2)
D={}
for i,(l,k) in enumerate([('Full FTIR + family','Cat_locked'),('Three bands only','Cat_in_only'),('Outside three bands','Cat_out_only'),('Outside + measured Fine','Cat_out_plus_Fine')]):
    v=[C[s]['vs_Cat_full'][k]['mean_r2'] for s in S];D[l]=v
    a.bar(y0+(i-1.5)*.16,v,width=.15,label=l,color=colors[i])
a.set(xticks=y0,xticklabels=Slabel,ylim=(0,.39),ylabel='Mean pooled CatBoost $R^2$')
a.legend(fontsize=7,frameon=False,ncols=2,loc='upper center')
panel['a']={'groupings':Slabel,'R2':D}

def intervals(axis,mat,keys,labels,methods):
    out=[]
    for i,(k,l) in enumerate(zip(keys,labels)):
        for j,(name,M) in enumerate(zip(methods,mat)):
            q=M[k]; x=q['delta_r2_from_locked']; lo,hi=q['paired_fixed_OOF_delta_CI90']; y=i+(j-.5)*.19
            axis.hlines(y,lo,hi,color=colors[j+2],lw=1.6)
            axis.scatter(x,y,c=colors[j+2],s=17,marker='os'[j],label=name if i==0 else None)
            out.append({'label':l,'method':name,'y':y,'delta':x,'CI90':[lo,hi]})
    axis.axvline(0,c='#666666',lw=1,ls=':')
    axis.set(yticks=np.arange(len(keys)),yticklabels=labels,ylim=(len(keys)+.25,-.55))
    axis.legend(frameon=False,fontsize=7,loc='lower right')
    return out

pan=intervals(b,[A['chemical']['28']['vs_outside'],R['chemical']['28']['vs_outside']],
              ['strength','position_width','shape','baseline','mask'],
              ['Strength','Position and width','Shape and shoulder','Baseline','Missingness'],
              ['CatBoost','Ridge'])
b.set(xlabel='Change in CO₂ $R^2$ after restoring Fine families')
panel['b']={'buffer_cm1':28,'records':pan}

rr=Q['chemical']['recovery']
rows=['1120|positive_area','1120|rms_width','1740|positive_area','1740|imbalance','parent_CO|positive_area','3200|raw_level','3200|positive_area','3200|rms_width']
lrows=['1120 positive area','1120 RMS width','1740 positive area','1740 asymmetry','1710–1760 positive area','3200 mean level','3200 positive area','3200 RMS width']
cols=['rdkit__RBF','polymer__RBF','chain__RBF','structure__RBF','motifs__RBF','FTIR_outside__RBF']
cname=['RDKit','Pretrained','Chain','Structure','Motifs','Other FTIR']
D=[[rr.get(key,{}).get(k,{}).get('r2') for k in cols] for key in rows]
M=np.array([[np.nan if z is None else z for z in r] for r in D])
im=c.imshow(np.ma.masked_invalid(M),cmap='RdBu',vmin=-.8,vmax=.8,aspect='auto')
for i,j in np.ndindex(M.shape):
    c.text(j,i,f'{M[i,j]:.2f}' if np.isfinite(M[i,j]) else 'n/a',ha='center',va='center',
           color='white' if np.isfinite(M[i,j]) and abs(M[i,j])>.5 else 'black',fontsize=7)
c.set(yticks=np.arange(len(rows)),yticklabels=lrows,xticks=np.arange(len(cols)),xticklabels=cname)
c.tick_params(axis='x',labelsize=7)
fig.colorbar(im,ax=c,shrink=.8,label='Held-out spectral $R^2$')
panel['c']={'rows':lrows,'latent_spaces':cname,'R2':D,'scale':[-.8,.8]}

k=['measured_Fine','recoverable_Fine','recoverable_and_residual','pca_structure','direct_and_measured_Fine']
labels=['Measured Fine','Structure-recoverable','Recoverable + residual','Direct structure PCA','Direct structure + measured Fine']
panel['d']={'buffer_cm1':28,'records':intervals(d,[ST['chemical']['vs_outside']],
              k,labels,['CatBoost']),
              'outside_only_R2':ST['chemical']['vs_outside']['out_only']['mean_r2']}
d.set(xlabel='Change in CO₂ $R^2$ vs. guarded outside base')

k=['1120|positive_area|ester','1120|positive_area|ether','1740|raw_level|ester','1740|signed_area|ester',
   'parent_CO|positive_area|ester','3200|positive_area|NH']
ln=['1120 area vs. ester','1120 area vs. ether','1740 mean vs. ester','1740 signed area vs. ester',
    '1710–1760 area vs. ester','3200 area vs. N–H']
data=[]
for j,(q,l) in enumerate(zip(k,ln)):
    p=Q['chemistry_focus'][q];lo,hi=p['CI90_pointwise'];u=p['rho']
    e.hlines(j,lo,hi,color=colors[j//2],lw=1.8);e.scatter(u,j,color=colors[j//2],s=19)
    data.append({'label':l,'rho':u,'CI90':[lo,hi],'n':p['n']})
e.axvline(0,c='#666666',lw=1,ls=':')
e.set(yticks=np.arange(len(k)),yticklabels=ln,ylim=(len(k)-.45,-.55),xlabel='Spearman ρ with repeat-unit motif density')
panel['e']={'estimates':data}

r={}
for j,(k,l) in enumerate([('raw_level','Mean raw level'),('positive_area','Positive area'),('rms_width','RMS width'),('apex_position','Internal peak position')]):
    v=[Q['qc'][a][k]['available_items'] for a in ['1120','1740','3200','parent_CO']];r[l]=v
    f.bar(np.arange(4)+(j-1.5)*.17,v,width=.16,color=colors[j],label=l)
f.axhline(124,color='#555555',ls=':',lw=1)
groups=['1120–1200','1740–1800','3200–3400','1710–1760']
f.set(xticks=np.arange(4),xticklabels=groups,ylim=(0,164),ylabel='Items with a measurable feature',xlabel=r'Wavenumber window (cm$^{-1}$)')
f.legend(fontsize=7,frameon=False,ncols=2,loc='upper center')
panel['f']={'windows_cm1':groups,'items':r,'cohort_n':124}
for axis,title in zip(ax.ravel(),['a  A paper-style CatBoost case study','b  What restores signal after removal?',
                                 'c  Which Fine features can be recovered?','d  Compare the split against direct structure',
                                 'e  Chemical checks: position changes meaning','f  Peak shapes often cannot be measured']):
    axis.set_title(title,loc='left',fontweight='bold')
fig.savefig(P/'evaluation.png',dpi=600)
q=json.dumps({'palette':colors,'png_dpi':600,'font':font,'panel_data':panel},ensure_ascii=False,indent=1,allow_nan=False)+'\n'
assert len(q.encode())<10_000_000
(P/'panel_data.json').write_text(q)
