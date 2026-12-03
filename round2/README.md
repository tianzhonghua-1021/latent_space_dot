# Round 2: residual axes and measured external transfer

See [the report](REPORT.zh.md), [external data audit](external_audit.md), [follow-up protocol](followup_protocol.md), and [panel values](panel_data.json). It is an internal result on the same Bath cohort. No raw measurements or proprietary pretrained checkpoints are copied. Source remains read-only.

From the analysis repository root, using the root requirements and the pinned read-only source:

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
python round2/raw_spectra.py --source ../source_latent --out round2/raw_spectra_results.json
python round2/residual_axes.py --source ../source_latent --out round2
```

Get original inputs from [CaltechDATA](https://data.caltech.edu/records/hend5-jzt61) or the identical pinned [Yang CSV](https://github.com/jsunn-y/PolymerGasMembraneML/blob/30981d71e1e3f12a057e009cd79f119bc659c7f5/datasets/datasetA_imputed_all.csv) and [Dryad's original archive](https://datadryad.org/api/v2/versions/281147/download). See `prepare_external.py` and `external_audit.md` for provenance and checks. Prepare into explicit directories outside both repositories at thresholds 0.70, 0.60 and 0.50:

```bash
python round2/prepare_external.py --source ../source_latent --yang /path/datasetA_imputed_all.csv \
  --dryad /path/Perm_Data-1.csv --dryad-refs /path/Perm_Data_refs-1.csv --threshold 0.70 --out /path/ext70
# Repeat with --threshold .60 --out /path/ext60 and --threshold .50 --out /path/ext50.
python round2/transfer_prior.py --source ../source_latent --external /path/ext70/yang_structures_morgan_lt_0.70.csv
python round2/confirm_transfer.py --source ../source_latent --external /path/ext70/yang_structures_morgan_lt_0.70.csv \
  --external_combined /path/ext70/capped_combined_structures_morgan_lt_0.70.csv \
  --external_strict /path/ext60/capped_combined_structures_morgan_lt_0.60.csv
python round2/prior_stability.py --source ../source_latent --external /path/ext70/yang_structures_morgan_lt_0.70.csv \
  --external_060 /path/ext60/yang_structures_morgan_lt_0.60.csv --external_050 /path/ext50/yang_structures_morgan_lt_0.50.csv
python round2/confidence_sensitivity.py --source ../source_latent --external /path/ext70/yang_structures_morgan_lt_0.70.csv
python round2/figures_round2.py
```
