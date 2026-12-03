"""Merge independently evaluated legacy held-out splits into the new group audit."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('legacy',type=Path)
p.add_argument('--panel',type=Path,default=Path(__file__).with_name('panel_data.json'))
a=p.parse_args()
main=json.loads(a.panel.read_text())
legacy=json.loads(a.legacy.read_text())
assert {k:v for k,v in main.items() if k!='validation'}=={k:v for k,v in legacy.items() if k!='validation'}
main['validation']['legacy_outer']=legacy['validation']['legacy_outer']
text=json.dumps(main,indent=1,allow_nan=False)+'\n'
assert len(text.encode())<=10_000_000
a.panel.write_text(text)
