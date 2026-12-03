"""Estimate where the fixed R3 error must fall; not a learned model or test filter."""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[1])]
import numpy as np
import pandas as pd
from data import load,neighborhood
from audits import dump

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    _,y,g,ids,*_=load(a.source)
    chem,_=neighborhood(g)
    root=Path(__file__).resolve().parents[1]
    r3=json.loads((root/'round3/weighted_fusion_results.json').read_text())
    meta=pd.read_csv(a.source/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv',dtype={'Item':str})
    family=meta.set_index('Item').loc[ids]['Chemical Family'].fillna('Unknown').str.strip().to_numpy()
    q=float(np.square(y-y.mean()).sum())
    out={'purpose':'Retrospective triage using locked OOF outcomes. Error removal is an oracle accounting identity, not a model, experiment, test-label repair, useful group count guarantee, or prospective inference rule.'}
    for lab,G in [('canonical',g),('chemical',chem)]:
        z=r3[lab]['plot_inputs']
        assert np.array_equal(z['id'],ids) and np.allclose(z['y'],y)
        pred=np.asarray(z['prediction_by_seed']['blend_0.3'])
        signed=pred-y
        sse=np.square(signed).mean(0)
        total=sse.sum();base=1-total/q
        budget=(.70-base)*q
        group_rows=[]
        for k in np.unique(G):
            r=np.flatnonzero(G==k)
            group_rows.append({'items':ids[r].tolist(),'families':dict(Counter(family[r])),
                               'dominant_residual_sign':'over' if signed[:,r].mean()>0 else 'under',
                               'SSE_fraction':sse[r].sum()/total,'oracle_R2_gain':sse[r].sum()/q})
        ordered=sorted(group_rows,key=lambda a:a['oracle_R2_gain'],reverse=True)
        P=next(x for x in ordered if '193' in x['items'])
        out[lab]={'baseline_R2':base,'fraction_current_SSE_needed_for_0_70':budget/total,
                  'fraction_SSE_unexplained_by_perfect_PVA_group_needed':max(budget-P['oracle_R2_gain']*q,0)/(total-P['oracle_R2_gain']*q),
                  'perfect_PVA_containing_group_R2_oracle':base+P['oracle_R2_gain'],
                  'largest_existing_errors':ordered[:8],
                  'minimum_n_current_groups_to_hit_0_70_if_error_zero_elsewhere_unchanged':int(np.searchsorted(np.cumsum([z['oracle_R2_gain'] for z in ordered]),.70-base)+1)}
    dump(a.out,out)
if __name__=='__main__':
    main()
