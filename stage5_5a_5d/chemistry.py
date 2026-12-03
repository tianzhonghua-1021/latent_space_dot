"""Post-fit, descriptive multi-axis chemistry audit; no predictive selection."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
import core as c
from audits import dump

def main():
    z=argparse.ArgumentParser(description=__doc__);z.add_argument('--source',type=Path,required=True)
    z.add_argument('--panel',type=Path,default=Path(__file__).with_name('5c_panel_data.json'));a=z.parse_args()
    d=c.paths(a.source);y=d['y'];g=d['groups'];cg,_=c.neighborhood(g)
    j=json.loads(a.panel.read_text())
    with threadpool_limits(1):
        for mode,G,seeds in [('strict',cg,c.PRI),('strict_alt',cg,c.ALT),('canonical',g,c.CAN)]:
            out=defaultdict(lambda:defaultdict(list))
            for sc,s in enumerate(seeds):
                splits=c.e.splits(G,np.arange(len(y)),5,s) if mode=='canonical' else c.b.split(G,5,s)
                for fi,(t,v) in enumerate(splits):
                    for nm in ('FTIR fine_full','Chain'):
                        i=c.SP.index(nm);X=d['A'][i];cv=d['coverage'][i]
                        Q=c.teacher(X,y,G,t,v,cv,c.opt_seed(s,fi))
                        cols=c.e.prepare(X,t,v,cv,c.OPT)['feature_indices']
                        groups=c.optional_masks(d['names'][i],nm)
                        W={'Ridge1':Q['w'][None,:],'Active1':Q['active'][:1],'Active2_3':Q['active'][1:3]}
                        for label,B in W.items():
                            energy=np.mean(B**2,axis=0)
                            out[nm][label].append({key:[float(energy[h[cols]].sum()),float(h[cols].mean())] for key,h in groups.items()})
            R={}
            for nm,v in out.items():
                R[nm]={}
                for k,m in v.items():
                    f={key:np.mean([r[key] for r in m],axis=0) for key in m[0]}
                    R[nm][k]={key:{'energy_fraction':x,'available_dimension_fraction':q,'relative_to_dimension_share':float(x/q) if q>0 else None}
                               for key,(x,q) in f.items()}
            j['tests'][mode]['active_subspaces_descriptive']=R
    draft=a.panel.with_suffix('.tmp');dump(draft,j)
    # Files used for figures contain aggregate results only.
    assert draft.stat().st_size<10_000_000
    draft.replace(a.panel)

if __name__=='__main__':main()
