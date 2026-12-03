"""Deterministic checks: held-out triangle matching, target-free selection, reversal invariance."""
import numpy as np
from angles import matrix, make_matches, stats_by_group
P=np.array([[0,0],[1,0],[0,1],[0,1.3]])
ids=np.arange(4);G=ids.copy()
D,C,L=matrix(P,np.array([1.,0.]),P,G)
M=make_matches(ids,np.array([0,2,0,0.]),G,D,C,L,np.zeros(4))
q=M[M[:,0]==0]
assert len(q)==1 and tuple(q[0,1:3])==(1,2)
assert q[0,3]==2 and q[0,4]==1 and q[0,7]==0
s=make_matches(ids,np.array([0,0,2,3.]),G,D,C,L,np.zeros(4))
np.testing.assert_allclose(s[:,:3],M[:,:3])
np.testing.assert_allclose(make_matches(ids,np.array([0,-2,0,0.]),G,D,C,-L,np.zeros(4)),M)
GG=np.array([0,0,1,2]);p=make_matches(ids,np.array([0,2,0,0.]),GG,D,C,L,np.zeros(4))
assert not np.any([len(set(GG[x.astype(int)]))!=3 for x in p[:,:3]])
r=stats_by_group([q],G,extra=False)
assert r['delta']==2 and r['hit']==1 and r['distance_adjusted_delta']==2
print('PASS: matched geometry, anchor/group isolation, label-independent selection, axial sign invariance')
