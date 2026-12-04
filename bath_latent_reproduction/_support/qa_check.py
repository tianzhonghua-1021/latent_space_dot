"""Check that each entry point produced a readable JSON and a genuine PNG."""
from PIL import Image
from _support.replay import ROOT, EXPERIMENTS, ATLAS
import json

def main():
    for stage in (*EXPERIMENTS,*ATLAS):
        folder=ROOT/stage
        expected={stage+'.json',stage+'.png'}
        if {p.name for p in folder.iterdir()}!=expected:
            raise ValueError(f'{stage}: expected just {sorted(expected)}')
        js=folder/(stage+'.json')
        report=json.loads(js.read_text(encoding='utf-8'))
        if not isinstance(report,dict) or js.stat().st_size>10_000_000:
            raise ValueError(f'{stage}: invalid JSON object or over 10 MB')
        with Image.open(folder/(stage+'.png')) as im:
            if im.format!='PNG' or min(im.size)<100:
                raise ValueError(f'{stage}: invalid PNG format or size')
            im.verify()
        print(f'PASS {stage}')
if __name__=='__main__':
    main()
