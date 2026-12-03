"""Aggregate the read-only Stage 4 snapshot without copying raw values or per-item predictions."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np

SNAPSHOT='9218986b20eb091280555819399a18e371e64319'
FILES=('4a','4b','4c','4d','4e','4f1','4f2')

def arrays(root):
    V={};h={}
    for s in FILES:
        p,= [z for z in (root/f'5_latent_{s}_outputs').glob('*.json') if not z.name.endswith('_ad.json')]
        blob=p.read_bytes(); V[s]=json.loads(blob); h[s]=hashlib.sha256(blob).hexdigest()
    return V,h

def r2(y,P):
    return np.mean(1-np.square(np.asarray(P)-y).mean(-1)/np.var(y),axis=0)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('source',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args()
    x,h=arrays(a.source); c=x['4e']['cohort']; y=np.asarray(c['CO2_log10_barrer'])
    for k,z in x.items():
        assert all(z['cohort'][key]==c[key] for key in ('item_ids','canonical_groups')),k
        assert np.allclose(z['cohort']['CO2_log10_barrer'],y,atol=5e-9,rtol=0),k  # 4e JSON rounding
        assert z['parameters']['seeds']==x['4e']['parameters']['seeds'],k
    for k in ('4f1','4f2'):assert x[k]['reference_4e']['sha256']==h['4e']
    for k in ('4e','4f1','4f2'):
        assert x[k]['oof']['outer_fold_id']==x['4e']['oof']['outer_fold_id']
        p=x[k]['panel_data']
        if k=='4e':
            assert np.allclose(r2(y,x[k]['oof']['baseline']),np.array(p['metrics']['mean'])[:,0,0],atol=2e-8,rtol=0)
            assert np.allclose(r2(y,x[k]['oof']['selected']),np.array(p['selected_metrics']['mean'])[:,0],atol=2e-8,rtol=0)
        else:
            assert np.allclose(r2(y,x[k]['oof']['predictions']),np.array(p['metrics']['mean'])[:,:,0],atol=2e-8,rtol=0)
    def group_tail(z):
        d=z['panel_data']['application_domain'];s=np.array(d['item_SSE_share'][-1][-1])
        ma=np.array(d['quartile_MAE']['mean'][-1][-1]);ii=np.argsort(s)[::-1][:3]
        return {'top_error_items':[{'Item':c['item_ids'][i],'fraction_of_SSE':float(s[i])} for i in ii],
                'coverage':d['coverage']['mean'][-1],
                'quartile_MAE':ma.tolist(),'tail_error_share':d['target_SSE_share'][-1][-1]}
    E=x['4e']['panel_data'];e=E['direct_component_and_control_contrasts'][1]
    def contrast(i):
        return {'contrast':e['labels'][i],'delta_R2':e['delta_R2']['mean'][i],'CI95':e['ci95'][i],
                'candidate_R2':E['metrics']['mean'][1][e['candidate_indices'][i]][0],
                'reference_R2':E['metrics']['mean'][1][e['reference_indices'][i]][0]}
    out={'source_commit':SNAPSHOT,'source_result_sha256':h,'n_items':len(y),'n_groups':len(set(c['canonical_groups'])),
         'seeds':x['4e']['parameters']['seeds'],'results':{}}
    R=out['results']
    for k in ('4a','4b','4c'):
        p=x[k]['panel_data'];R[k]={'nested_selected_R2':p['nested_selected_metrics']['mean'][0]}
    R['4b']['benchmarks']={j:v[0] for j,v in zip(x['4b']['panel_data']['models'],x['4b']['panel_data']['metrics']['mean'])}
    R['4c']['benchmarks']={j:v[0] for j,v in zip(x['4c']['panel_data']['models'],x['4c']['panel_data']['metrics']['mean'])}
    p=x['4d']['panel_data'];R['4d']={s:{j:v[0] for j,v in zip(p['models'],q)} for s,q in zip(p['spaces'],p['metrics']['mean'])}
    R['4e']={'baseline_R2':np.array(E['metrics']['mean'])[:,0,0].tolist(),
             'nested_R2':np.array(E['selected_metrics']['mean'])[:,0].tolist(),
             'nested_delta_CI95':E['selected_ci95_vs_full'],
             'anchor_removal_R2_in_FTIR_Chain':{str(x['4e']['windows'][i]['lo']):E['metrics']['mean'][1][j][0]
               for j,s in enumerate(x['4e']['candidates']) for i in x['4e']['anchor_indices'] if s['window']==i and s['kind']=='scan' and s['part']=='Removed'},
             'component_contrasts':[contrast(i) for i,s in enumerate(e['labels']) if 'replace x1' in s or ('1120' in s and 'x8' in s and 'equal-energy' in s)],
             'AD':group_tail(x['4e'])}
    for k in ('4f1','4f2'):
        p=x[k]['panel_data']
        R[k]={'combined_structure_R2':{j:v[0] for j,v in zip(p['models'],p['metrics']['mean'][-1])},
              'combined_structure_CI95_vs_HD':dict(zip(p['models'],p['ci95_vs_baseline'][-1])),
              'AD':group_tail(x[k])}
    R['4f1']['combined_structure_R2_spectral_recovery_selected']=dict(zip(x['4f1']['panel_data']['bands'],x['4f1']['panel_data']['recovery_R2']['mean'][-1][-1]))
    p=x['4f2']['panel_data']
    R['4f2']['all_structure_joint_spectral_similarity']={j:q[-1] for j,q in zip(p['models'],p['alignment_rho']['mean'][-1])}
    R['4f2']['combined_anchor_vs_control_CI95']=p['anchor_minus_control_CI'][-1]
    a.out.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

if __name__=='__main__':main()
