"""Recreate a self-contained matched-triplet viewer from the Round 17 test folds."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from angles import PRI, b, load, make_matches, matrix, neighborhood

def example_rows(source):
    _,y,g,ids,_,_,audit=load(source)
    q=next(source.glob('5_latent_3e_*.py'))
    spec=importlib.util.spec_from_file_location('round17original',q)
    e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
    d=e.load(SimpleNamespace(input_1a=next((source/'5_latent_1a_outputs').glob('*.json')),
                             input_3a=next((source/'5_latent_3a_outputs').glob('*.json')),target='CO2'))
    assert np.array_equal(d['ids'],ids)
    cg,n=neighborhood(g);assert n==0 and len(set(cg))==88
    opts=SimpleNamespace(scaling_mode='stable',scale_floor_relative=.001,z_limit=5.,
                         alphas=[.001,.01,.1,1.,10.,100.],gamma_factors=[.125,.5,1.,2.,8.])
    i=e.SPACES.index('FTIR fine_full')
    X=d['A'][i]; cov=d['coverage'][i]
    rows=[]; ran=set()
    with threadpool_limits(1):
        for seed in PRI:
            for fi,(t,v) in enumerate(b.split(cg,5,seed)):
                Z,T=e.prepare(X,t,v,cov,opts)['hd']
                h,l,a,*_=e.tune_teacher(X,y,cg,t,cov,opts,seed*1009+fi*37+17,3)
                p=e.coordinates(Z,T,y[t],opts.gamma_factors[h],opts.alphas[l],opts.alphas[a])
                O=Z-np.outer(Z@p['w'],p['w']); W=np.vstack([p['w'],e.basis(O)[0][:2]])
                assert np.allclose(W@W.T,np.eye(3),atol=1e-8)
                z3,t3=Z@W.T,T@W.T
                ix,iy=np.triu_indices(len(t),1);ds=pdist(z3)[cg[t[ix]]!=cg[t[iy]]]
                scale=np.median(ds[ds>1e-10])
                D,C,L=matrix(t3,[1,0,0],z3,cg[t])
                pos={k:i for i,k in enumerate(v)}
                mt=make_matches(v,y[v],cg[v],D,C,L,np.zeros(len(v)))
                for r in mt:
                    A,B,C0=map(int,r[:3]);a0,b0,c0=(pos[j] for j in (A,B,C0))
                    assert len(set(cg[[A,B,C0]]))==3 and set([A,B,C0]).isdisjoint(t)
                    x=(t3[[b0,c0]]-t3[a0])/scale
                    dr=np.linalg.norm(x,axis=1); theta=np.degrees(np.arccos(np.clip(abs(x[:,0])/dr,0,1)))
                    assert np.allclose(dr,[D[a0,b0],D[a0,c0]],atol=1e-10)
                    assert np.allclose(abs(x[:,0])/dr,r[9:11],atol=1e-10)
                    token=(A,*sorted((B,C0)))
                    rows.append((token,{'seed':seed,'fold':fi+1,'vectors':x.tolist(),
                                       'distances':dr.tolist(),'angles':theta.tolist(),'gaps':r[5:7].tolist(),
                                       'mismatch':abs(r[7]),'advantage':r[3]}))
    return rows,audit['commit']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'5_latent_4f3_property_oriented_3d.html')
    a=p.parse_args()
    rows,source=example_rows(a.source)
    agg=(HERE.parent/'panel_data.json').read_bytes();j=json.loads(agg)
    assert source==j['source']
    assert len(rows)==j['tests']['strict']['summary']['Fine aligned 3D']['N_triplet_records'],len(rows)
    # Real illustrative rows. Choose the nearest magnitude to the median within each
    # sign group, among the tighter 3% matches with separated drawing angles.
    small=[(k,r) for k,r in rows if r['mismatch']<=.03 and r['angles'][1]-r['angles'][0]>=18]
    assert small
    picked=[]; used=set()
    for sign,title in [(1,'正例'),(-1,'反例'),(0,'最近等距')]:
        pool=[(k,r) for k,r in small if k not in used and (sign==0 or sign*r['advantage']>0)]
        assert pool
        if sign:
            med=np.median([r['advantage'] for _,r in pool])
            k,r=min(pool,key=lambda z:(abs(z[1]['advantage']-med),z[1]['mismatch'],z[0]))
        else:k,r=min(pool,key=lambda z:(z[1]['mismatch'],z[0]))
        used.add(k);picked.append(dict(r,mode=title))
    pd=[]
    for k in ('strict','strict_alt'):
        s=j['tests'][k]['summary']
        pd.append({m:{x:s[m][x] for x in ('delta','hit','conditional_CI95','N_triplet_records')} for m in ('Fine aligned 3D','FTIR fine_full')})
    pay={'provenance':source,'aggregate_sha256':hashlib.sha256(agg).hexdigest(),'n':j['cohort']['Items'],'groups':j['cohort']['chemistry_clusters'],
         'cases':picked,'scores':pd}
    template=(HERE/'viewer_template.html.in').read_text()
    assert template.count('/*__DATA__*/')==1
    a.out.write_text(template.replace('/*__DATA__*/',json.dumps(pay,ensure_ascii=False,separators=(',',':'),allow_nan=False)),encoding='utf-8')
    print('Matched records:',len(rows))
    print(json.dumps(picked,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
