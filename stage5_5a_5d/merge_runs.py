"""Merge three independent executions for rendering. No model fitting."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('inputs',type=Path,nargs='+');p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args()
R={}
for n in ('5a','5b','5c','5d'):
    path=f'{n}_panel_data.json';v=[json.loads((z/path).read_text()) for z in a.inputs]
    head={k:u for k,u in v[0].items() if k!='tests'}
    for x in v:assert {k:u for k,u in x.items() if k!='tests'}==head
    vals={k:r for x in v for k,r in x['tests'].items()}
    assert set(vals)=={'strict','strict_alt','canonical'}
    R[n]=dict(head,tests=vals)
for n,r in R.items():
    if n!='5d':
        for k,v in r['tests'].items():
            ad={q:R['5d']['tests'][k][q]['AD'] for q in ('FTIR fine_full','Chain')}
            v['common_AD']=ad
    text=json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
    assert len(text.encode())<10_000_000
    (a.out/f'{n}_panel_data.json').write_text(text,encoding='utf-8')
