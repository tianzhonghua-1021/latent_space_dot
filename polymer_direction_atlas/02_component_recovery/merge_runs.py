"""Merge subgroup schedule results; no refitting."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('parts',nargs='+',type=Path)
p.add_argument('--out',type=Path,default=Path(__file__).with_name('panel_data.json'));a=p.parse_args()
out=None
for path in a.parts:
 j=json.loads(path.read_text())
 if out is None:out=j;continue
 assert all(j[k]==out[k] for k in j if k!='tests')
 for k,r in j['tests'].items():
  assert k not in out['tests'];out['tests'][k]=r
assert set(out['tests'])=={'strict','strict_alt','canonical'}
val=json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
assert len(val.encode())<10_000_000
a.out.write_text(val)
