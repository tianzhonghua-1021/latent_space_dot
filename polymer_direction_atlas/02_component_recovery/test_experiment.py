"""Can reproduce 01 rank-one predictor; exact deletion, restoration and Shapley."""
import numpy as np
from experiment import scalar_axis,regress,mix_decomp,maskmat,FULL,S,AL,a,wf,predict_scores,summary
rng=np.random.default_rng(827)
T=rng.normal(size=(80,5));T-=T.mean(0)
V=rng.normal(size=(25,5));pt=rng.normal(size=len(T));pv=rng.normal(size=len(V));y=T@np.arange(5)+pt+rng.normal(size=len(T))
u,q,w=scalar_axis(T,V,y-pt,maskmat(FULL))
rr=a.pls_axes(T,y-pt,1,shrink=.12)[:,0]
np.testing.assert_allclose(u.sum(1),T@rr/np.sqrt(sum(a.WGT)),atol=1e-12)
np.testing.assert_allclose(q.sum(1),V@rr/np.sqrt(sum(a.WGT)),atol=1e-12)
R=regress(u,q,y,pt,pv)
from scipy.linalg import eigh
K=u.sum(1)[:,None]*u.sum(1);J=q.sum(1)[:,None]*u.sum(1)
eig,B=eigh(K);inv=1/(np.maximum(eig,0)[:,None]+AL)
smooth=lambda x:((J@B*(B.T@(x-x.mean()))[None,:])@inv).T+x.mean()
rst=(smooth(y)[:,None,:]+S[None,:,None]*(pv-smooth(pt))[:,None,:]).reshape(-1,len(pv))
np.testing.assert_allclose(R,rst,atol=1e-9)
for j,p in enumerate(R):
 h,c,_=mix_decomp(u,q,y,pt,pv,j)
 np.testing.assert_allclose(h+c.sum(1),p,atol=1e-10)
 k=2;omit=FULL^(1<<k)
 np.testing.assert_allclose(h+c[:,maskmat(omit)].sum(1)+c[:,k],p,atol=1e-10)
# Predictor recovers an omitted score from a perfect training partner up to shrinkage.
t=rng.normal(size=(100,5));v=rng.normal(size=(30,5));t[:,1]=2*t[:,0];v[:,1]=2*v[:,0]
m=predict_scores(t,v,1,[0]);assert 1-np.mean((m-v[:,1])**2)/v[:,1].var()>.99
print('PASS: exact 01 Ridge axis and R11 rank-one smoother, exact add-back, train-only replacement')
