# CO₂ permeability: five-view grouped benchmark

Latest: [round 3 model and evidence guide](round3/METHODS_AND_FIGURES.zh.md). Read [round 2: externally supervised structure axis](round2/REPORT.zh.md) for the current result. The axis passes paired 90% internal criteria in two split designs, but overall R² is below 0.70 and no independent paired FTIR/CO₂ cohort has confirmed it. [Round 1 report](REPORT.zh.md), [frozen evaluation protocol](PROTOCOL.md), and [baseline artifacts](results/) remain available.

## Reproduce

Use Python 3.12 and the specified source revision. This repository contains code and reported outputs, not copies of the original data or model weights. Use separate directories, and never push changes to the input repository.

```bash
git clone --depth 1 https://github.com/tianzhonghua-1021/latent_space_tmp.git ../source_latent
git -C ../source_latent remote set-url --push origin DISABLED
git -C ../source_latent rev-parse HEAD
# Expected 41a4f0f0be81e208abc978e8ede9af6dfb2fbdb6
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
python benchmark.py --source ../source_latent
python audits.py --source ../source_latent --permutations 99
python source_checks.py --source ../source_latent
python extension.py --source ../source_latent
python axis_controls.py --source ../source_latent
python cohort_sensitivity.py --source ../source_latent
python continuous_weights.py --source ../source_latent
python figures.py
python -m unittest -v test_protocol.py
```

`data.py` rejects a different commit or changed feature bytes, verifies the Stage 1a–3a linkage and scores log10(Barrer). `source_checks.py` also checks the original FTIR files and label table. Spectra/graphs are not copied. Feature artifacts were built by the prior pipeline from raw inputs; this work does not independently regenerate every chain conformer or encoder output. `results/reproduction_oof.json` stores predictions/fold assignments in Stage 3a Item order (not raw inputs). Results are internal to one previously explored dataset. See the report for uncertainty limitations and sensitivity analyses.

Figure: `results/evaluation.png` (600 DPI). `results/panel_data.json` contains data for each panel. Arial is preferred; the tested host substitutes Liberation Sans when Arial is unavailable.
