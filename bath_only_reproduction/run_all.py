"""Bath-only CO2 replay: verify raw data, run the legacy controls and Atlas."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
from _atlas_core import runner

ROOT = Path(__file__).resolve().parent
ORDER = ('raw', 'legacy', '01', '02', '03', '04', '08', '09')
SRC = runner.INPUT / 'bath'

def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--only', choices=ORDER, nargs='+', help='Run only these stages, in the normal order.')
    p.add_argument('--jobs', type=int, default=min(3, os.cpu_count() or 1), help='Atlas 04 jobs, 1–6.')
    p.add_argument('--no-install', action='store_true', help='Require the exact packages in the active Python.')
    args = p.parse_args()
    if not 1 <= args.jobs <= 6: p.error('--jobs must be 1–6')
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE':'1', 'PYTHONUTF8':'1', 'MPLBACKEND':'Agg',
           'MPLCONFIGDIR':str(runner.SESSIONS/'mpl'), 'PYTHONPATH':str(ROOT),
           **{k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
                               'NUMEXPR_NUM_THREADS','LOKY_MAX_CPU_COUNT')}}
    runner.SESSIONS.mkdir(exist_ok=True)
    runner.verify_inputs()
    py=runner.interpreter(args,env)
    def run(script,*argv):
        subprocess.run([str(py),str(ROOT/script),*map(str,argv)],cwd=ROOT,env=env,check=True)
    for stage in ORDER:
        if args.only is not None and stage not in args.only:continue
        print(f'=== Bath stage {stage} ===',flush=True)
        if stage=='raw':
            run('raw/raw_replay.py','--source',SRC,'--out',ROOT/'outputs/raw/raw_replay.json')
        elif stage=='legacy':
            run('legacy/test_run.py')
            run('legacy/run.py','--source',SRC,'--core',runner.CORE,'--out',ROOT/'outputs/legacy')
        else:
            idx={1:0,2:1,3:2,4:3}.get(int(stage))
            folder=runner.STAGES[idx] if idx is not None else {8:'08_joint_direction_audit',9:'09_r11_whole_path'}[int(stage)]
            tests='test_diagnostics.py' if stage=='04' else 'test_experiment.py'
            run(runner.CORE/'polymer_direction_atlas'/folder/tests)
            run(f'atlas{stage}.py','--no-install','--jobs',args.jobs)
    if args.only is None and (ROOT/'reference/metrics.json').is_file():
        run('compare_results.py')
if __name__=='__main__':main()
