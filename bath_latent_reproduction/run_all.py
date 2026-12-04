"""Refit the 15 Bath latent-space experiments in dependency order."""
from __future__ import annotations
import argparse
import subprocess
import time
from _atlas_core import runner
from _support import replay

ORDER = (*replay.EXPERIMENTS, *replay.ATLAS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',nargs='+',choices=ORDER, help='Run only the chosen experiments, in dependency order.')
    p.add_argument('--jobs',type=int,default=3,choices=range(1,7),help='Number of parallel jobs in Atlas 04.')
    p.add_argument('--list',action='store_true',help='List experiments without executing them.')
    replay.options(p)
    a=p.parse_args()
    if a.list:
        print('\n'.join(ORDER))
        return
    replay.runner.SESSIONS.mkdir(exist_ok=True)
    replay.runner.verify_inputs()
    env=replay.environment()
    py=runner.interpreter(a,env)
    failed=[]
    for stage in (s for s in ORDER if a.only is None or s in a.only):
        start=time.monotonic()
        print(f'=== {stage} ===',flush=True)
        try:
            if stage in replay.ATLAS:
                subprocess.run([str(py),str(replay.ROOT/(stage+'.py')),'--no-install','--jobs',str(a.jobs)],
                               cwd=replay.ROOT,env=env,check=True)
            else:
                replay.launch(stage,py,env)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
            failed.append(stage)
            print(f'FAIL {stage}: {e}',flush=True)
        else:
            print(f'PASS {stage} ({time.monotonic()-start:.1f} s)',flush=True)
    if failed:
        p.exit(1,'Failed (other stages continued): '+', '.join(failed)+'\n')

if __name__=='__main__':
    main()
