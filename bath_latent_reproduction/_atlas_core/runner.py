"""Portable Python entry points for the four independently reproducible Atlas stages."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import venv

CORE = Path(__file__).resolve().parent
ROOT = CORE.parent
INPUT = ROOT
FROZEN = CORE / "_baseline"
STAGES = ("01_joint_vs_separate", "02_component_recovery", "03_feature_backmapping", "04_bottleneck_diagnosis")
MODES = ("strict", "strict_alt", "canonical")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SESSIONS = CORE / ".cache"

def reference_path(stage):
    name = f"atlas{stage:02d}"
    # Prefer newly generated results. Independent execution still works with a
    # small pinned replay fixture containing only the referenced aggregate values.
    fresh = ROOT / name / (name + ".json")
    return fresh if fresh.is_file() else FROZEN / (name + ".json")

def verify_inputs():
    m = json.loads((CORE / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in m["sha256"].items():
        f = (ROOT if relative.startswith("Bath/") else CORE) / relative
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Input missing or changed: {relative}. Extract a clean copy of the ZIP.")

def run(py, script, *argv, env):
    subprocess.run([str(py), str(script), *map(str, argv)], cwd=CORE, env=env, check=True)

def _pins():
    return dict(line.split("==",1) for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#"))

def interpreter(args, env):
    version = sys.version_info[:2]
    if version not in ((3, 11), (3, 12)) or struct.calcsize("P") != 8:
        raise RuntimeError("Use 64-bit Python 3.11 or 3.12 (Windows: py -3.11 or py -3.12).")
    pins = _pins()
    def match():
        for pkg, ver in pins.items():
            try:
                if importlib.metadata.version(pkg) != ver:
                    return False
            except importlib.metadata.PackageNotFoundError:
                return False
        return True
    if match():
        return Path(sys.executable)
    if args.no_install:
        raise RuntimeError("Pinned dependencies are missing. Run: python -m pip install -r requirements.txt")
    # Keep 3.11 and 3.12 environments separate, including when users switch
    # interpreters in a previously extracted copy of the archive.
    where = CORE / f".venv-{version[0]}.{version[1]}"
    py = where / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    stamp = where / ".atlas-requirements.sha256"
    fingerprint = hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()
    if py.is_file() and stamp.is_file() and stamp.read_text(encoding="ascii").strip() == fingerprint:
        return py
    print("Preparing the local Atlas virtual environment; first setup needs PyPI access.", flush=True)
    if not py.is_file():
        venv.EnvBuilder(with_pip=True).create(str(where))
    local_env = dict(env)
    local_env.pop("PYTHONPATH", None)
    subprocess.run([str(py), "-m", "pip", "install", "--only-binary=:all:", "-r", str(ROOT/"requirements.txt")],
                   cwd=ROOT, check=True, env=local_env)
    stamp.write_text(fingerprint+"\n",encoding="ascii")
    return py

def run_stage(stage, py, args, here, tmp, env):
    prefix=f"atlas{stage:02d}"
    base=["--source",INPUT/"Bath"]
    result=tmp/(prefix+".json")
    if stage in (8,9):
        run(py,here/'experiment.py',*base,'--out',result,env=env)
        return
    if stage<=3:
        run(py, here/"experiment.py", *base, "--out", result, env=env)
    else:
        def task(job):
            script, mode, out = job
            print(f"[{prefix}] {script} {mode or 'strict coverage'}", flush=True)
            mode_args=["--mode",mode] if mode else []
            run(py, here/script, *base, *mode_args, "--out", out, env=env)
        main=[tmp/f"core_{k}.json" for k in MODES]
        stress=[tmp/f"stress_{k}.json" for k in MODES[:2]]
        coverage=tmp/"coverage.json"
        jobs=[("experiment.py",m,o) for m,o in zip(MODES,main)]
        jobs += [("readout_stress.py",m,o) for m,o in zip(MODES[:2],stress)]
        jobs += [("coverage_check.py",None,coverage)]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(task,jobs))
        run(py, here/"merge_runs.py", "--main", *main, "--trees", *stress, "--coverage", coverage,
            "--out", result, env=env)
    report=json.loads(result.read_text(encoding="utf-8"))
    assert set(report["tests"])==set(MODES)
    assert all(len(v["seeds"])==5 for v in report["tests"].values())
    assert result.stat().st_size < 10_000_000

def cli(stage):
    p=argparse.ArgumentParser(description=f"Regenerate atlas{stage:02d}/atlas{stage:02d}.json and .png.")
    p.add_argument("--no-install",action="store_true",help="Do not install missing pinned dependencies.")
    p.add_argument("--jobs",type=int,default=min(3,os.cpu_count() or 1),help="Parallel parts for Atlas 04 (1–6).")
    p.add_argument("--plot-only",action="store_true",help="Regenerate PNG from this stage's already-generated JSON.")
    args=p.parse_args()
    if not 1<=args.jobs<=6: p.error("--jobs must be between 1 and 6.")
    prefix=f"atlas{stage:02d}"
    here=CORE/"polymer_direction_atlas"/({8:"08_joint_direction_audit",9:"09_r11_whole_path"}[stage] if stage in (8,9) else STAGES[stage-1])
    target=ROOT/prefix
    SESSIONS.mkdir(exist_ok=True)
    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","PYTHONUTF8":"1","MPLBACKEND":"Agg","MPLCONFIGDIR":str(SESSIONS/"mpl"),
         "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","LOKY_MAX_CPU_COUNT":"1"}
    # Explicitly include the extracted package when analytics are launched from a different current directory.
    old=env.get("PYTHONPATH")
    env["PYTHONPATH"]=str(ROOT)+(os.pathsep+old if old else "")
    try:
        if not args.plot_only:verify_inputs()
        py=interpreter(args,env)
        if py != Path(sys.executable):env["PYTHONPATH"]=str(ROOT)
        with tempfile.TemporaryDirectory(prefix=f"{prefix}-",dir=SESSIONS) as work:
            tmp=Path(work)
            if args.plot_only:
                src=target/(prefix+".json")
                if not src.is_file():raise RuntimeError(f"First run: python {prefix}.py")
                shutil.copyfile(src,tmp/src.name)
            else:
                print(f"[{prefix}] Running all three split schedules",flush=True)
                run_stage(stage,py,args,here,tmp,env)
            pic=tmp/(prefix+".png")
            if stage in (8,9):
                run(py,here/"figures.py","--data" if stage==8 else "--input",tmp/(prefix+".json"),"--out",pic,env=env)
            else:
                run(py,here/"figures.py",env={**env,"ATLAS_STAGE_OUT":str(tmp)})
            with pic.open("rb") as fh:
                if fh.read(8)!=PNG_SIGNATURE:raise RuntimeError("Invalid generated PNG.")
            target.mkdir(exist_ok=True)
            if not args.plot_only:os.replace(tmp/(prefix+".json"),target/(prefix+".json"))
            os.replace(pic,target/pic.name)
        print(f"[{prefix}] Done: {prefix}/{prefix}.json and {prefix}/{prefix}.png",flush=True)
    except (RuntimeError,OSError,subprocess.CalledProcessError) as e:
        p.exit(1,f"{prefix}: {e}\n")
