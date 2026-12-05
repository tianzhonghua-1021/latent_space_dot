"""Assemble one JSON per Atlas test with primary and sensitivity runs, checking cross-test parity."""
import argparse, json, math
from pathlib import Path
from PIL import Image
from run_atlas import HERE, PRIMARY

SETTINGS=('chemistry_bath714','chemistry_alt_bath714','source_bath714','chemistry_common714')
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
def compare(a,b):
    assert len(a)==len(b)==5
    assert max(abs(x-y) for x,y in zip(a,b))<1e-7,(a,b)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=HERE/'results')
    p.add_argument('--features',type=Path,default=HERE/'.local')
    p.add_argument('--out',type=Path,default=HERE/'atlas_results')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    F={x:{n:read(a.runs/f'atlas{n:02d}_{x}.json') for n in PRIMARY} for x in SETTINGS}
    for x,allj in F.items():
        first=allj[1]
        assert all(v['status']=='complete' and not v['smoke'] and v['n']==first['n'] and v['item_ids']==first['item_ids'] and v['fold_groups']==first['fold_groups'] for v in allj.values()),x
        compare(first['metrics']['r11']['seed_R2'], allj[9]['metrics']['R11']['r2_seed'])
        compare(first['metrics']['r11']['seed_R2'], allj[2]['metrics']['r11']['seed_R2'])
        compare(allj[2]['metrics']['refit_31']['seed_R2'],allj[3]['metrics']['full']['seed_R2'])
        for v in allj[8]['geometry'].values():
            assert v['exact_error']<1e-8 and v['independent_schur_error']<1e-8
    for n in PRIMARY:
        q=a.out/f'atlas{n:02d}';q.mkdir(exist_ok=True)
        v=dict(F[SETTINGS[0]][n],sensitivity_runs={k:F[k][n] for k in SETTINGS[1:]},
               cross_stage_checks='Matched material IDs and folds; Atlas 01,02,09 R11 and Atlas 02/03 full-specification predictions agree by seed.')
        f=q/f'atlas{n:02d}.json'
        f.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
        assert f.stat().st_size<=10_000_000
    for name in ('spectral_baseline','spectral_backmapping','monomer_sensitivity'):
        q=a.out/name;q.mkdir(exist_ok=True)
        (q/f'{name}.json').write_bytes((a.runs/f'{name}.json').read_bytes())
    f=read(a.features/'feature_audit.json')
    counts={str(n):sum(int(r['generation_records'][i]['converged']>=3) for r in f['chain'].values()) for i,n in enumerate((1,3,5))}
    psmiles={v:c['Item_audit'][0].get('canonical_psmiles') for v,c in f['chain'].items()}
    f['chain']={v:[{k:r[k] for k in ('N','status','force_field','requested','embedded','finite','converged','topology_conformers','error')} for r in c['generation_records']] for v,c in f['chain'].items()}
    f.update(chain_at_least_three_conformers=counts,canonical_psmiles=psmiles)
    (a.out/'feature_audit.json').write_text(json.dumps(f,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (a.out/'cohort.csv').write_bytes((a.features/'cohort.csv').read_bytes())
if __name__=='__main__': main()
