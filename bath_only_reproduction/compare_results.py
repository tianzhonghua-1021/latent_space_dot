"""Compare the headline numbers in the new local JSONs with the reference run."""
from pathlib import Path
from argparse import ArgumentParser
import json
import math

ROOT=Path(__file__).resolve().parent
ATLAS={
    '01':('r11','branch_joint5','branch_separate5','branch_lateR5to1'),
    '02':('refit_31','refit_29','refit_15','r11'),
    '03':('full',),
    '04':('atlas02','R11','R11_tri','full|linear'),
}
def metrics(root=ROOT):
    def load(path):return json.loads((root/path).read_text(encoding='utf-8'))
    out={}
    raw=load('outputs/raw/raw_replay.json')
    assert raw['checks_passed']
    out['raw']=raw['archive']
    old=load('outputs/legacy/legacy.json')
    out['legacy']={}
    for k,v in old['schedules'].items():
        out['legacy'][k]={
            'fine_axis':v['property']['fine']['metrics']['ridge_axis']['R2'],
            'backmap':{m:z['whole_spectrum_pooled_Q2'] for m,z in v['backmap'].items()},
            'angles':{m:z['fraction_high_angle_alignment_has_larger_delta_y'] for m,z in v['angle'].items()}}
    for n,arms in ATLAS.items():
        out['atlas'+n]={k:{m:v['metrics'][m]['R2'] for m in arms}
                       for k,v in load(f'atlas{n}/atlas{n}.json')['tests'].items()}
    out['atlas08']={k:{'full_r2':v['full_r2'],'delta_r2':{m:z['increment']['delta_r2'] for m,z in v['contrast'].items()}}
                    for k,v in load('atlas08/atlas08.json')['tests'].items()}
    out['atlas09']={k:{m:z['r2'] for m,z in v['metrics'].items()}
                    for k,v in load('atlas09/atlas09.json')['modes'].items()}
    return out

def diff(a,b,tol,where=''):
    if isinstance(a,dict):
        assert isinstance(b,dict) and a.keys()==b.keys(), (where,'missing metric')
        return [x for k in a for x in diff(a[k],b[k],tol,where+'/'+k)]
    if isinstance(a,(float,int)) and isinstance(b,(float,int)) and math.isfinite(a) and math.isfinite(b):
        d=abs(a-b)
        return [(where,a,b,d)] if (d!=0 if type(a) is int and type(b) is int else d>tol) else []
    assert a==b,(where,a,b)
    return []

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--tol',type=float,default=5e-5)
    args=p.parse_args()
    assert 0<args.tol<=.01
    ref=json.loads((ROOT/'reference/metrics.json').read_text(encoding='utf-8'))
    changes=diff(ref,metrics(),args.tol)
    for path,e,v,d in changes:print(f'{path}: reference={e:.9g}, local={v:.9g}, absolute difference={d:.3g}')
    if changes:raise SystemExit(f'{len(changes)} headline metrics differ. Read the printed paths before accepting the run.')
    print(f'PASS: headline metrics are within {args.tol:g} of the verified reference.')
if __name__=='__main__':main()
