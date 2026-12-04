"""Merge aggregate-only shards and check shared baselines and subsets."""
import argparse,json
from pathlib import Path
from numpy.testing import assert_allclose

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--main',nargs=3,type=Path,required=True)
    p.add_argument('--trees',nargs=2,type=Path,required=True)
    p.add_argument('--coverage',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('panel_data.json'))
    a=p.parse_args()
    read=lambda p:json.loads(p.read_text())
    q=read(a.main[0])
    for p in a.main[1:]:
        v=read(p);assert v['source']==q['source'] and not q['tests'].keys()&v['tests'].keys()
        q['tests'].update(v['tests'])
    trees={}
    for p in a.trees:trees.update(read(p))
    cover=read(a.coverage)
    assert set(q['tests'])=={'strict','strict_alt','canonical'}
    assert set(trees)==set(cover)=={'strict','strict_alt'}
    for k in trees:
        dest=q['tests'][k]
        for rep in ('axes5','axes40','full'):
            nm=rep+'|linear'
            assert_allclose(dest['metrics'][nm]['seed_R2'],trees[k]['metrics'][nm]['seed_R2'],rtol=0,atol=1e-8)
        for fr,cur in cover[k].items():
            for m,z in cur['models'].items():
                assert_allclose(z['R2']['random'],dest['learning'][m][fr]['R2'],rtol=0,atol=1e-8)
        dest['readout_stress']=trees[k];dest['matched_cover']=cover[k]
    a.out.write_text(json.dumps(q,ensure_ascii=False,indent=2)+'\n')
    assert a.out.stat().st_size<=10_000_000

if __name__=='__main__':main()
