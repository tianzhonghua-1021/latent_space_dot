"""Sensitivity: retain 129 labeled Items, treating unavailable fine blocks as missing."""
import argparse,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from audits import dump
from data import load, FILES, neighborhood
import benchmark as b
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args()
    X,y,g,ids,w,names,_=load(a.source)
    d=json.loads((a.source/FILES[0]).read_text(encoding='utf-8-sig'));z=d['cohort']
    ids_all=list(map(str,z['item_ids'])); by={str(x['Item']):x['canonical_psmiles'] for x in d['source']['chain']['Item_audit']}
    g_all=np.array([by.get(i) or 'Item:'+i for i in ids_all]); y_all=np.array(z['actual_log10_barrer'],float)
    XX={k:np.array(d['reconstructed_Item_blocks'][name],float) for k,name in [('full','FTIR'),('rdkit','RDKit'),('polymer','Polymer'),('chain','Chain')]}
    XX['fine']=np.full((len(y_all),X['fine'].shape[1]),np.nan); XX['fine'][[ids_all.index(i) for i in ids]]=X['fine']
    # Additional Items have no fine block from the immutable matched-cohort tensor.
    with threadpool_limits(1):
        curves,*_=b.run(XX,y_all,g_all,w,names)
        c,_=neighborhood(g_all);z,*_=b.run(XX,y_all,c,w,names)
        dump(a.out/'cohort_sensitivity.json',{'n':len(y_all),'groups':len(set(g_all)),'chemical_groups':len(set(c)),
             'assumption':'Rows not in Stage 3a have unavailable fine features in this sensitivity; does not reconstruct them.',
             'primary_grouping':b.scores(curves,y_all,g_all,2000),'chemical_grouping':b.scores(z,y_all,c,2000)})
if __name__=='__main__':main()
