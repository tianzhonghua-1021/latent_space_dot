"""Toy audits for feature/Gram equivalence, axis definitions, capacity and removals."""
import numpy as np
from experiment import coordinates,normalize,pls_axes,greedy,rm,pair
from scipy.spatial.distance import cdist
rng=np.random.default_rng(209)
U=rng.normal(size=(32,6));V=rng.normal(size=(12,6))
K=np.exp(-cdist(U,U,'sqeuclidean')/5);J=np.exp(-cdist(V,U,'sqeuclidean')/5)
x,z=coordinates(K,J); np.testing.assert_allclose(pair(x,z)[0],K,atol=1e-9);np.testing.assert_allclose(pair(x,z)[1],J,atol=1e-9)
a,b=normalize(U,V);a1,b1=normalize(U+.6*U[:,[1]],V+.6*V[:,[1]])
y=U[:,0]*2-U[:,1]+1
p=pls_axes(np.c_[a,a1],y,5);r=pls_axes(np.c_[a,a1],y,5,.12)
np.testing.assert_allclose(p.T@p,np.eye(5),atol=1e-10);np.testing.assert_allclose(r.T@r,np.eye(5),atol=1e-10)
da,db=pls_axes(a,y,5),pls_axes(a1,y,5)
for u,v in [(p[:6,0],da[:,0]),(p[6:,0],db[:,0])]:
 assert abs((u@v)/np.linalg.norm(u))>1-1e-10
c,k=greedy([a,a1],[da,db],y,5)
assert c.sum()==5 and len(k)==5
u=da[:,0];p,q=rm(a,b,u)
np.testing.assert_allclose(p@u,0,atol=1e-10)
np.testing.assert_allclose(p+np.outer(a@u,u),a,atol=1e-12)
print('PASS: kernel reconstruction and held-out extension; axes orthonormal; same budget; Fine removal and exact add-back')
