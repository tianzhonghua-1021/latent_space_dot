# Round 3

**Status: no success claim.** Read [model construction and evidence guide](METHODS_AND_FIGURES.zh.md). This round evaluates weighted multimodal kernel learners and a conservative stacked committee; it uses the prior Bath cohort and benchmarks, not a new independent test. The 0.7 continuation target is scored on repeated full-cohort grouped predictions, never on one seed.

Use the pinned [source revision](../PROTOCOL.md), project dependencies, and Yang 0.70 file prepared as in [round 2](../round2/README.md). For PolyVERSE, download the pinned source CSV linked in the guide and use the original file.

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python round3/weighted_fusion.py --source ../source_latent --external /path/Yang70.csv
python round3/chain_cache_test.py --source ../source_latent --external /path/Yang70.csv
python round3/support_gated.py --source ../source_latent --external /path/Yang70.csv
python round3/polyverse_axes.py --source ../source_latent --external /path/Yang70.csv --polyverse /path/master_transport_2025_08_13.csv
python round3/bath_auxiliary.py --source ../source_latent --external /path/Yang70.csv
python round3/figures_round3.py
```

[evaluation.png](evaluation.png) is exported at 600 DPI. [panel_data.json](panel_data.json) contains the values for each panel.
