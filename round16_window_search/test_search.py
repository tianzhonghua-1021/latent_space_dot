"""Numerical and provenance checks for the combiner and anchor profiles."""
import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from search import bank, prep, all_predictions, historical_chain, historical, FIXA, FIXB
from search import load, old_modules, b

p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a=p.parse_args()
X,y,g,ids,w,_,_=load(a.source)
X={'FTIR':X['full'],'Chain':historical_chain(a.source,ids)}
mods=old_modules(a.source);F,R,P,_,_=bank(w)
np.testing.assert_allclose(P[1],1)
np.testing.assert_allclose(P[0],np.where((w>=1120)&(w<=1200),8,np.where((w>=3200)&(w<=3400),4,1)))
assert len({x.tobytes() for x in P})==len(P)
with threadpool_limits(1):
    for t,v in b.split(g,5,981)[:2]:
        L=mods[-1].build(*mods[:3],X,w,t,v)[0]
        Q=all_predictions(prep(mods,X,w,t,v,F),R,y[t],indices=[0,1,7])
        for j,k,al in [(FIXA,'Model A',10),(FIXB,'Model B',30)]:
            np.testing.assert_allclose(Q[0,j],mods[-1].fit(L[k],y[t],al)[0],atol=5e-10,rtol=1e-10)
    h=historical(a.source,mods,w,F,R)
    assert max(v['max_abs_refit_error'] for v in h.values())<2e-6
print(f'PASS: {len(P)} unique positive profiles, 19h original OOF match to 2e-6, disjoint canonical split A/B equivalence')
