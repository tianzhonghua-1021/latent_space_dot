"""Package adapter. All experimental calculations run in the original scripts."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from _atlas_core import runner

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / '_support'
BATH = ROOT / 'Bath'
PIN = BATH / 'pinned'
PNG = runner.PNG_SIGNATURE
EXPERIMENTS = {
    '4_latent_18c': '4_latent_18c_ftir_wavenumber_recovery_visualization',
    '4_latent_19f': '4_latent_19f_focused_kernel_refinement',
    '4_latent_19g': '4_latent_19g_kernel_latent_space_interpretation',
    '4_latent_19h': '4_latent_19h_overfitting_audit_and_ftir_landscape',
    '4_latent_19i': '4_latent_19i_chain_recoverable_residual_audit',
    '5_latent_3c': '5_latent_3c_property_subspace_decomposition',
    '5_latent_4f1': '5_latent_4f1_band_local_latent_audit',
    '5_latent_4f3': '5_latent_4f3_property_oriented_coordinate_system',
    '5_latent_4f4': '5_latent_4f4_property_direction_angular_geometry',
}
ATLAS = ('atlas01','atlas02','atlas03','atlas04','atlas08','atlas09')
BATH_HELPERS = {
    '19a': '4_latent_19a_property_learnability_audit.py',
    '19b': '4_latent_19b_full_spectrum_conditional_learnability.py',
}
HELPERS = {
    'script': '4_latent_13b_identity_property_gap_audit.py',
    '14e': '4_latent_14e_virtual_descriptor_discovery.py',
    '14f': '4_latent_14f_residual_learnability_audit.py',
    '16a': '4_latent_16a_pairwise_difference_regression.py',
    '19c': '4_latent_19c_performance_first_optimization.py',
}
REF = {
    '19e': '4_latent_19e_focused_multiple_kernel_optimization',
    '3b': '5_latent_3b_property_direction_alignment',
    '4e': '5_latent_4e_band_resolved_property_information_audit',
    **{k.split('_')[-1]:v for k,v in EXPERIMENTS.items()},
}
def reference(name, fresh=True):
    stem = REF[name]
    stage = '_'.join(stem.split('_')[:3])
    p = ROOT / stage / f'{stage}.json'
    return p if fresh and p.is_file() else PIN / (stem + '.json')

def argpairs(entries):
    return [str(v) for key,value in entries.items() for v in (f'--{key}', value)]

def arguments(stage):
    n = stage.split('_')[-1]
    if stage.startswith('5'):
        d = {'root': BATH,
             'input-1a': BATH / '5_latent_1a_outputs/5_latent_1a_data_space_audit.json',
             'input-3a': BATH / '5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json'}
        if n=='3c': d['input-3b'] = reference('3b')
        if n in ('4f1','4f3'): d['reference-4e'] = reference('4e')
        if n=='4f4': d['reference-4f3'] = reference('4f3')
        return [*argpairs(d),'--allow-font-fallback']
    d = {'input-dir': BATH/'2_spec_stage1_reproduction',
         'manifest':PIN/'4_latent_14f_residual_learnability_audit.json',
         'embedding-npz':PIN/'polymer_4_latent.npz',
         'reference-17e':PIN/'4_latent_17e_recovered_chain_benchmark.json'}
    for k in ('script','14e','14f','16a'):
        d[f'reference-{k}'] = SRC / HELPERS[k]
    for k in {'18c':(), '19f':('18c','19a','19b','19c'), '19g':('18c','19a','19b','19f'),
              '19h':('18c','19a','19b','19g'), '19i':('18c','19a','19b','19g','19h')}[n]:
        d[f'reference-{k}'] = SRC / (BATH_HELPERS.get(k) or HELPERS.get(k) or REF[k]+'.py')
    if n in ('19f','19g','19h','19i'):
        ref = {'19f':'19e','19g':'19f','19h':'19g','19i':'19h'}[n]
        d[f'reference-{ref}-json'] = reference(ref)
    return argpairs(d)

def environment():
    return {**os.environ, 'PYTHONUTF8':'1', 'PYTHONDONTWRITEBYTECODE':'1', 'PYTHONPATH':str(ROOT),
            'MPLBACKEND':'Agg','MPLCONFIGDIR':str(runner.SESSIONS/'mpl'),
            **{k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','LOKY_MAX_CPU_COUNT')}}

def launch(stage, py, env):
    stem = EXPERIMENTS[stage]
    with tempfile.TemporaryDirectory(prefix=stage+'-',dir=runner.SESSIONS) as td:
        tmp = Path(td)
        subprocess.run([str(py), str(SRC/(stem+'.py')), *arguments(stage),
                        '--threads','1','--out-dir',str(tmp)], cwd=ROOT, env=env, check=True)
        jsons = list(tmp.glob('*.json')); pngs = list(tmp.glob('*.png'))
        if len(jsons)!=1 or len(pngs)!=1:
            raise RuntimeError(f'{stage}: expected exactly one JSON and PNG, got {jsons}, {pngs}')
        json.loads(jsons[0].read_text(encoding='utf-8'))
        with pngs[0].open('rb') as f:
            if f.read(8)!=PNG:
                raise RuntimeError(f'{stage}: invalid PNG')
        target=ROOT/stage
        target.mkdir(exist_ok=True)
        for f in (*jsons,*pngs):
            os.replace(f, target/(stage+f.suffix))

def options(p):
    p.add_argument('--no-install',action='store_true',help='Require pinned dependencies already installed.')

def cli(stage):
    p=argparse.ArgumentParser(description=f'Refit and reproduce {stage} on Bath.')
    options(p)
    args=p.parse_args()
    env=environment()
    runner.SESSIONS.mkdir(exist_ok=True)
    runner.verify_inputs()
    py=runner.interpreter(args,env)
    launch(stage,py,env)
    print(f'{stage}: wrote {stage}.json and {stage}.png',flush=True)
