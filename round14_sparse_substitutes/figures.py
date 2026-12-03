"""Plot spectrum recovery, CO2 replacement, activation reduction, and applicability."""
import gzip,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
P=Path(__file__).resolve().parent
def read(k):
    p=P/(k+'.json')
    if p.exists():return json.loads(p.read_text())
    with gzip.open(str(p)+'.gz','rt',encoding='utf8') as f:return json.load(f)
A=read('results'); T=read('alternate'); H=read('strict_reference')
C=read('compress'); D=read('compress_alternate'); F=read('card')
colors=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#7E6148']
try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
except ValueError:font='Liberation Sans'
plt.rcParams.update({'font.family':font,'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(3,2,figsize=(10.9,10.2),layout='constrained');a,b,c,d,e,f=ax.ravel()
bands=['1120','1740','3200']; labels=['1120–1200','1740–1800','3200–3400']; pl={}

pred=[]; cols=['Exterior raw','Exterior baseline-corrected','Interior raw','Interior baseline-corrected']
for j,(k,h) in enumerate([('exterior_pair','raw'),('exterior_pair','centered_profile'),('interior_pair','raw'),('interior_pair','centered_profile')]):
    yy=[T['chemical']['spectral'][v][k]['endpoints'][h]['R2'] for v in bands];pred.append(yy)
    a.bar(np.arange(3)+(j-1.5)*.17,yy,width=.16,label=cols[j],color=colors[j])
a.axhline(0,color='#666666',lw=1,ls=':')
a.set(xticks=np.arange(3),xticklabels=labels,ylim=(-.20,1.1),ylabel='Held-out spectral $R^2$')
a.legend(frameon=False,fontsize=7,ncols=2,loc='upper center')
pl['a']={'window':labels,'R2':dict(zip(cols,pred))}
table={}
for j,(k,l) in enumerate([('drop','Omit one'),('real','Use measured'),('exterior_pair','Exterior pair'),('interior_pair','Interior pair')]):
    v=[A['chemical']['matched_single_removal'][z]['all_measured' if k=='real' else ('drop_'+z if k=='drop' else z+'_'+k)]['mean_r2'] for z in bands]
    b.bar(np.arange(3)+(j-1.5)*.18,v,width=.17,label=l,color=colors[j])
    table[l]=v
b.set(xticks=np.arange(3),xticklabels=labels,ylim=(0,.70),ylabel='Mean CO₂ $R^2$')
b.legend(frameon=False,fontsize=7,ncols=2,loc='upper center')
pl['b']={'windows':labels,'R2':table,'grouping':'strict chemistry clusters'}
forest=[]
for j,(M,L) in enumerate([(A,'Nested selection'),(T,'Frozen recipe / other folds'),(H,'No shared flank reference')]):
    for i,z in enumerate(bands):
        R=M['chemical']['matched_single_removal'][z][z+'_exterior_pair']; y=i+(j-1)*.20
        delta=R['delta_r2_from_locked'];lo,hi=R['paired_fixed_OOF_delta_CI90']
        c.hlines(y,lo,hi,color=colors[j+2],lw=1.7);c.scatter(delta,y,color=colors[j+2],s=17,marker='os^'[j],label=L if i==0 else None)
        forest.append({'window':labels[i],'protocol':L,'y':y,'delta':delta,'CI90':[lo,hi]})
c.axvline(0,color='#666666',lw=1,ls=':')
c.set(yticks=np.arange(3),yticklabels=labels,ylim=(3.08,-.62),xlabel='Change in CO₂ $R^2$ vs. leaving the window absent')
c.legend(frameon=False,fontsize=7,loc='lower right')
pl['c']={'estimates':forest}
e0=[]
m=['PC1','PC2','PC4','mean_slope','PLS2']
name=['1 principal component','2 principal components','4 principal components','Mean + slope','2 CO₂-guided PLS scores']
for i,(k,l) in enumerate(zip(m,name)):
    for j,(x,p) in enumerate([(C,'Standard split schedule'),(D,'Alternate split schedule')]):
        R=x['chemical']['all_vs_measured']['all_'+k]; y=i+(j-.5)*.19;m0=R['delta_r2_from_locked'];lo,hi=R['paired_fixed_OOF_delta_CI90']
        d.hlines(y,lo,hi,color=colors[j+2],lw=1.7);d.scatter(m0,y,color=colors[j+2],s=17,marker='os'[j],label=p if i==0 else None)
        e0.append({'mode':l,'split':p,'y':y,'delta':m0,'CI90':[lo,hi]})
d.axvline(0,ls=':',c='#666666',lw=1);d.axvline(-.02,ls='--',c='#aaa9a6',lw=1)
d.set(yticks=np.arange(len(m)),yticklabels=name,ylim=(len(m)+.20,-.6),xlabel='Change in CO₂ $R^2$ vs. all three measured windows')
d.legend(frameon=False,fontsize=7,loc='lower right')
pl['d']={'estimates':e0,'descriptive_margin':-.02}
q=[]
for i,z in enumerate(bands):
    g=F[z]['exterior_pair']
    for j,k in enumerate(g['features']):
        v=g['beta_summary_not_a_universal_formula']['raw']['standardized_beta_q10_50_90']
        lo,mid,hi=[r[j] for r in v]; y=i+(j-.5)*.26
        e.hlines(y,lo,hi,color=colors[j+1],lw=1.7);e.scatter(mid,y,color=colors[j+1],s=22,marker='os'[j],label=['Outside Fine','Structure descriptor'][j] if i==0 else None)
        q.append({'window':z,'feature':k,'y':y,'q10_50_90':[lo,mid,hi]})
e.axvline(0,color='#666666',ls=':',lw=1)
e.set(yticks=np.arange(3),yticklabels=labels,ylim=(3.15,-.7),xlabel='Standardized coefficient for mean absorbance')
e.legend(frameon=False,fontsize=7,loc='lower right',ncols=2)
pl['e']={'coefficients':q}
lo=['lowest_third','highest_third']; names=['All measured','No windows','Exterior pairs','Interior pairs']
V={}
for j,(k,l) in enumerate(zip(['all_measured','all_removed','all_exterior_pair','all_interior_pair'],names)):
    z=[T['chemical']['AD'][lab]['MAE'][k] for lab in lo]
    f.bar(np.arange(2)+(j-1.5)*.16,z,width=.15,color=colors[j],label=l);V[l]=z
f.set(xticks=[0,1],xticklabels=['Least supported third','Most supported third'],ylim=(0,max(max(x) for x in V.values())*1.40),ylabel=r'CO₂ OOF MAE (log$_{10}$ Barrer)')
f.legend(frameon=False,fontsize=7,ncols=2,loc='upper center')
pl['f']={'bins':lo,'R2_metric_is_not_used_here':'MAE','MAE':V,
         'outside_train_cosine_ranges':[T['chemical']['AD'][k]['training_cosine_range'] for k in lo]}
for x,title in zip(ax.ravel(),['a  Reconstructing level is not reconstructing shape','b  Replace just one window in the same model',
                               'c  Can information from outside restore the loss?','d  Compression still requires a measured window',
                               'e  Signs of the frozen two-variable recipes','f  Errors outside the familiar spectral domain']):
    x.set_title(title,loc='left',fontweight='bold')
fig.savefig(P/'evaluation.png',dpi=600)
raw=json.dumps({'font':font,'palette':colors,'dpi':600,'panel_data':pl},ensure_ascii=False,indent=1,allow_nan=False)+'\n'
assert len(raw.encode())<10_000_000
(P/'panel_data.json').write_text(raw)
