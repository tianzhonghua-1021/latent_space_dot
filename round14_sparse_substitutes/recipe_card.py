"""Describe fixed two-coordinate mappings with foldwise standardized coefficients."""
import argparse
import json
from pathlib import Path
import numpy as np
import substitutes as s
from substitutes import d,BANDS,IN_FEAT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','alternate','out']: p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();d.RDLogger.DisableLog('rdApp.*')
    alt=json.loads(a.alternate.read_text())
    with d.threadpool_limits(1):
        Z=s.row_data(s.get_spectral(a.source));G,_=d.neighborhood(Z['g'])
        R={}
        for b,q in alt['frozen_recipes'].items():
            R[b]={}
            for arm in ['exterior_pair','interior_pair']:
                names=q[arm].split(' + ')
                if arm.startswith('interior'):
                    x=Z['I'][b][:,IN_FEAT.index(names[0].split(':')[-1])]
                else:x=Z['E'][:,Z['nl'].index(names[0])]
                y=Z['S'][:,Z['sl'].index(names[1])]
                X=np.column_stack([x,y])
                target={q:Y.mean(1) for q,Y in Z['Y'][b].items()}
                output={}
                for k,v in target.items():
                    D=[]
                    for seed in alt['seeds']:
                        for t,u in d.b.split(G,5,seed):
                            T,V,_=s.transform(X,t,u); response=v[t]-v[t].mean()
                            if response.std()<1e-9:continue
                            z=np.linalg.solve(T.T@T+np.eye(2)*(s.MAP_PEN*len(t)),T.T@response/response.std())
                            D.append(z)
                    D=np.stack(D)
                    output[k]={'standardized_beta_q10_50_90':np.quantile(D,[.1,.5,.9],axis=0),
                               'positive_fraction_folds':(D>0).mean(0)}
                R[b][arm]={'features':names,'beta_summary_not_a_universal_formula':output,
                            'n_rows_finite_each_feature':np.isfinite(X).sum(0)}
        d.dump(a.out,R)
if __name__=='__main__':main()
