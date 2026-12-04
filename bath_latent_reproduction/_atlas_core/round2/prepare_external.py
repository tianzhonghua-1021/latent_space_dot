"""Prepare measured training-only CO2 labels; never retrieve or modify source files.

Yang: 10.22002/D1.20048, all_datasets/datasetA_imputed_all.csv;
author mirror at https://github.com/jsunn-y/PolymerGasMembraneML/tree/30981d71e1e3f12a057e009cd79f119bc659c7f5/datasets.
Dryad (optional): 10.5061/dryad.5x69p8dbm, use the original Perm_Data-1.csv
and Perm_Data_refs-1.csv from https://datadryad.org/api/v2/versions/281147/download.
Writes only to an explicitly supplied external working directory, not either repository.
Neither dataset is a separate FTIR/permeability validation set.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator

EXPECTED = {
    "bath": "8c2e49de16cb32e201dc15ece2c1eb1fb6ff3ccb3a5610bb390f66916b0c7453",
    "bath_audit": "0112fd2a2bf2147749385e29cfbf1c8bdd8cee7b998f3d2e45dfb96a285155bc",
    "yang": "496df857061e09dcaee50c1aaeae931635cc53fe631ae1e040035569df0195b8",
    "dryad": "6a5afa49c822b47fd6044e1d4662c80362fdc030daf343c99479daeb6de205e2",
    "dryad_refs": "338ede497175e89f92dfcdd30088dddf39d3313578264846fffb5b902ed4e8b1",
}
BASELINE = {
    "yang_structures_morgan_lt_0.70.csv": (167, "7c73cc4c401ad70563c4d00efa7c72330bb1bc8d170a5612be0b5f6a510dbd1c"),
    "capped_combined_structures_morgan_lt_0.70.csv": (607, "1d6e0fbe8781aabd4117ab191882b3617756ad79bdac3a0b186ff05207de2521"),
}
SOURCE_LINKS = {
    "Bath": "https://doi.org/10.15125/BATH-01709",
    "Yang_dataset": "https://doi.org/10.22002/D1.20048",
    "Yang_article": "https://doi.org/10.1126/sciadv.abn9545",
    "Dryad_dataset": "https://doi.org/10.5061/dryad.5x69p8dbm",
    "Dryad_article": "https://doi.org/10.1016/j.memsci.2024.122563",
    "Dryad_methods_for_units": "https://www.osti.gov/pages/servlets/purl/2338112",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paper_id(s):
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()[:16] if s.strip() else ""


def molecule(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None or not m.GetNumAtoms() or len(Chem.GetMolFrags(m)) != 1:
        return None
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
        if a.GetAtomicNum() == 0:
            a.SetIsotope(0)
    return m


def key(m, iso=False):
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=iso)


def capped(m):
    """Remove wildcard endpoints consistently, leaving RDKit to set implicit H."""
    try:
        r = Chem.RWMol(m)
        for i in sorted((a.GetIdx() for a in r.GetAtoms() if a.GetAtomicNum() == 0), reverse=True):
            r.RemoveAtom(i)
        z = r.GetMol()
        Chem.SanitizeMol(z)
        return Chem.RemoveHs(z) if z.GetNumAtoms() else None
    except (ValueError, RuntimeError, OverflowError):
        return None


def name_aliases(x):
    if not isinstance(x, str):
        return set()
    aliases = [x, *x.split(",")]
    fixed = (re.sub(r"[^a-z0-9]", "", v.lower()) for v in aliases)
    return {v for v in fixed if len(v) > 4}


def measured(frame):
    y = pd.to_numeric(frame["CO2"], errors="coerce")
    selected = np.isfinite(y) & y.gt(0)
    frame = frame.loc[selected].copy()
    frame["log10_barrer"] = np.log10(y.loc[selected])
    return frame


class Bath:
    def __init__(self, metadata, audit):
        meta = pd.read_csv(metadata, dtype={"Item": str})
        aud = json.loads(audit.read_text(encoding="utf-8-sig"))
        self.names = set().union(*(name_aliases(x) for x in meta.Polymer))
        self.generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
        rows = list(zip(meta.Item, meta.SMILES))
        rows += [(str(r["Item"]), r["canonical_psmiles"]) for r in aud["source"]["chain"]["Item_audit"]]
        mols = {}
        for item, smi in rows:
            m = molecule(smi)
            if m is not None:
                mols.setdefault((item, key(m, True)), m)
        self.summary = {"metadata_items": len(meta), "parseable_items": len({x for x, y in mols})}
        self.exact = {key(m) for m in mols.values()}
        self.fps = [self.generator.GetFingerprint(m) for m in mols.values()]
        caps = [v for m in mols.values() if (v := capped(m)) is not None]
        self.cap_exact = {key(m) for m in caps}
        self.cap_fps = [self.generator.GetFingerprint(m) for m in caps]
        if not self.fps or not self.cap_fps:
            raise ValueError("No comparable Bath fingerprints")

    def screen(self, m, name, threshold, cap=False):
        if self.names & name_aliases(name):
            return "name_overlap"
        exact, fps = (self.cap_exact, self.cap_fps) if cap else (self.exact, self.fps)
        if key(m) in exact:
            return "canonical_overlap"
        if max(DataStructs.BulkTanimotoSimilarity(self.generator.GetFingerprint(m), fps)) >= threshold:
            return "morgan_overlap"
        return None


def prepare_yang(path, bath, threshold):
    data = measured(pd.read_csv(path))
    if data.empty or not np.isfinite(data["log10_CO2"]).all():
        raise ValueError("Measured Yang logs missing or not finite")
    err = float(np.max(np.abs(data["log10_CO2"] - data["log10_barrer"])))
    if err > 1e-6:
        raise ValueError(f"Raw/log10 Yang target mismatch; maximum error {err:.6g}")
    raw, cp = [], []
    audit = Counter()
    for r in data.itertuples(index=False):
        m = molecule(r.Smiles)
        if m is None:
            audit["invalid_structure"] += 1
            continue
        why = bath.screen(m, r.Name, threshold)
        if why:
            audit[why] += 1
            continue
        pid = paper_id(r.Reference) if isinstance(r.Reference, str) else ""
        raw.append((key(m), pid, r.log10_barrer))
        cap = capped(m)
        if cap is not None and pid and not bath.screen(cap, r.Name, threshold, cap=True):
            cp.append((key(cap), pid, r.log10_barrer))
    raw = pd.DataFrame(raw, columns=["smiles", "paper_key", "log10_barrer"])
    cp = pd.DataFrame(cp, columns=raw.columns)
    first = raw.groupby(["smiles", "paper_key"], as_index=False).log10_barrer.median()
    agg = first.groupby("smiles").log10_barrer.agg(["median", "size", "min", "max"]).reset_index()
    agg = agg.rename(columns={"median": "log10_barrer", "size": "paper_count"})
    agg["source"] = "Yang2022"
    if agg.empty:
        raise ValueError("No Yang records passed screening")
    return agg, cp, {
        "measured_rows": len(data), "retained_rows": len(raw), "retained_structures": len(agg),
        "source_groups_capped": len(cp), "raw_log10_max_absolute_discrepancy": err, "rejections": dict(audit),
    }


def prepare_dryad(path, references, bath, threshold):
    refs = pd.read_csv(references, encoding="cp1252", header=None, usecols=[0, 1], dtype=str)
    rids = refs[0].str.extract(r"^(\d+)")[0]
    def cited(s):
        if not isinstance(s, str) or not re.sub(r"^\d+\.\)\s*", "", s).strip():
            return ""
        return paper_id(s)
    names = {i: cited(r) for i, r in zip(rids, refs[0]) if pd.notna(i)}
    data = measured(pd.read_csv(path, encoding="cp1252", usecols=range(11), dtype=str))
    rows, audit = [], Counter()
    for _, r in data.iterrows():
        m = molecule(r.SMILES)
        m = capped(m) if m is not None else None
        if m is None:
            audit["invalid_structure"] += 1
            continue
        pid = names.get(r["Ref."], "")
        why = bath.screen(m, r.Polymer, threshold, cap=True)
        if not pid or why:
            audit[why or "unresolved_reference"] += 1
            continue
        rows.append((key(m), pid, r.log10_barrer))
    table = pd.DataFrame(rows, columns=["smiles", "paper_key", "log10_barrer"])
    if table.empty:
        raise ValueError("No Dryad records passed screening")
    return table, {"measured_rows": len(data), "retained_rows": len(rows),
                   "retained_structures": table.smiles.nunique(), "rejections": dict(audit)}


def combine(y, d):
    frames = pd.concat([d.assign(source="Shastry2024"), y.assign(source="Yang2022")])
    u = frames.drop_duplicates(["smiles", "paper_key", "log10_barrer", "source"])
    u = u.groupby(["source", "smiles", "paper_key"], as_index=False).log10_barrer.median()
    u = u.groupby(["source", "smiles"], as_index=False).log10_barrer.median()
    u = u.groupby("smiles", as_index=False).log10_barrer.median()
    # Preserve the label emitted in the original audited CSV, including its spelling.
    return u.assign(source="Yang2022_ShastRy2024_capped")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True, help="Read-only Bath source checkout")
    cli.add_argument("--yang", type=Path, required=True, help="Unmodified datasetA_imputed_all.csv")
    cli.add_argument("--dryad", type=Path, help="Optional original Perm_Data-1.csv")
    cli.add_argument("--dryad-refs", type=Path, help="Original Perm_Data_refs-1.csv, required with --dryad")
    cli.add_argument("--out", type=Path, required=True, help="Explicit directory outside both source and code repositories")
    cli.add_argument("--allow-unverified", action="store_true", help="Permit inputs whose bytes do not match audited SHA-256")
    cli.add_argument("--threshold", type=float, choices=[.50,.60,.70], default=.70)
    a = cli.parse_args(argv)
    if bool(a.dryad) != bool(a.dryad_refs):
        cli.error("--dryad and --dryad-refs must be supplied together")
    source, out = a.source.resolve(), a.out.resolve()
    repo_root = Path(__file__).resolve().parents[1]
    if any(out.is_relative_to(p) for p in (source, repo_root)):
        cli.error("--out must be outside the Bath and analysis repository directories")
    inputs = {
        "bath": source / "2_spec_stage1_reproduction/data/bath1709/Dataset.csv",
        "bath_audit": source / "5_latent_1a_outputs/5_latent_1a_data_space_audit.json",
        "yang": a.yang,
    }
    if a.dryad:
        inputs.update(dryad=a.dryad, dryad_refs=a.dryad_refs)
    hashes = {k: sha(v) for k, v in inputs.items()}
    mismatch = [k for k, v in hashes.items() if v != EXPECTED[k]]
    if mismatch and not a.allow_unverified:
        cli.error("Input SHA-256 mismatch: " + ", ".join(mismatch) + "; use the original files or explicit --allow-unverified")
    names = [f"yang_structures_morgan_lt_{a.threshold:.2f}.csv"]
    if a.dryad:
        names.append(f"capped_combined_structures_morgan_lt_{a.threshold:.2f}.csv")
    selected_paths = [out / n for n in [*names, "external_prep_manifest.json"]]
    if any(p.exists() or p.is_symlink() for p in selected_paths):
        cli.error("Refusing to overwrite output files; use an empty working directory")
    RDLogger.DisableLog("rdApp.error")
    bath = Bath(inputs["bath"], inputs["bath_audit"])
    first, yang_capped, summary = prepare_yang(a.yang, bath, a.threshold)
    result = [first]
    manifest = {
        "training_only": True, "links": SOURCE_LINKS, "input_sha256": hashes, "unverified_inputs": mismatch,
        "python_packages": {"rdkit": rdBase.rdkitVersion, "numpy": np.__version__, "pandas": pd.__version__},
        "morgan_radius": 2, "morgan_bits": 2048, "similarity_exclusion_threshold": a.threshold,
        "target": "log10 of measured positive CO2 permeability in Barrer",
        "bath": bath.summary, "yang": summary, "outputs": {},
    }
    if a.dryad:
        d, summary = prepare_dryad(a.dryad, a.dryad_refs, bath, a.threshold)
        manifest["dryad"] = summary
        result.append(combine(yang_capped, d))
    out.mkdir(parents=True, exist_ok=True)
    for path, table in zip(selected_paths, result):
        # Explicit LF allows exact reference reproduction on Windows as well.
        with path.open("x", encoding="utf-8", newline="") as f:
            table.to_csv(f, index=False, lineterminator="\n")
        n, reference_sha = BASELINE.get(path.name, (None, None))
        actual_sha = sha(path)
        manifest["outputs"][path.name] = {
            "rows": len(table), "sha256": actual_sha, "reference_rows": n,
            "matches_reference_sha256": (reference_sha == actual_sha) if reference_sha else None,
        }
        if reference_sha and not mismatch and (n != len(table) or reference_sha != actual_sha):
            warnings.warn(f"{path.name}: different from audited reference (check library versions and manifest)")
    with selected_paths[-1].open("x", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(json.dumps(manifest["outputs"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
