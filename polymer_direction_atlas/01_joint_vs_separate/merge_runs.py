from pathlib import Path
import argparse,json
p=argparse.ArgumentParser(description='Merge completed protocol results before rendering.')
p.add_argument('parts',nargs='+',type=Path)
p.add_argument('--out',type=Path,default=Path(__file__).with_name('panel_data.json'));a=p.parse_args()
out=None
for q in a.parts:
 x=json.loads(q.read_text())
 if out is None:out=x;continue
 for j,v in x.items():
  if j!='tests':assert out[j]==v
 for k,v in x['tests'].items():
  assert k not in out['tests'];out['tests'][k]=v
assert set(out['tests'])=={'strict','strict_alt','canonical'}
s=json.dumps(out,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n';assert len(s.encode())<10_000_000
a.out.write_text(s)
