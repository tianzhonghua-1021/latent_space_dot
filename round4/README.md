# Round 4: train-only external gas scores

Tested measured PolyVERSE He/H₂/O₂/N₂/CH₄ transfer, an external-only standardized mean of five gas heads, and an external CO₂−CH₄ contrast as scalar residual corrections to intact Model A + Yang. The contrast subtracts structure-level medians and is not assumed to be from identical membrane protocols. No test sample's measured gas label is an input. External rows were screened against all Bath structures using capped and uncapped exact / Morgan matching, as in Round 3.

The nested selector scored **0.606 canonical / 0.513 chemical R²**, versus the same held-out Model A + Yang baseline **0.613 / 0.549**. One auxiliary choice did not become a robust general-purpose improvement. The Round-3 committee remains the best checkpoint, **0.639 / 0.596**. This stage tested scalar scores, not a learned multi-output geometry or an independently matched FTIR/CO₂ test set.

Reproduce from the analysis repository root:

```bash
python round4/external_gas_axes.py --source ../source_latent --external /path/Yang70.csv --polyverse /path/master_transport_2025_08_13.csv
```

Use the pinned sources and setup from [Round 3](../round3/README.md). [Results](external_gas_results.json).
