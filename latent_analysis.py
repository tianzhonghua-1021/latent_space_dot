"""Fold-isolated, descriptive geometry and property-axis diagnostics.

run() consumes one complete outer partition. Analyses in this module do not
constitute an independent test of a model selected on these outer outcomes.
"""
from itertools import combinations
import warnings
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

BANDS = ((1120., 1200.), (1740., 1800.), (3200., 3400.))


def _corr(x, y, ranks=False):
    x, y = np.asarray(x, float), np.asarray(y, float)
    use = np.isfinite(x) & np.isfinite(y)
    x, y = x[use], y[use]
    if len(x) < 3:
        return None
    if ranks:
        x, y = rankdata(x), rankdata(y)
    x, y = x - x.mean(), y - y.mean()
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / den) if den > 1e-14 else None


def _unit(x):
    n = np.linalg.norm(x)
    return x / n if n > 1e-14 else np.zeros_like(x)


def _scores(y, pred):
    good = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[good], pred[good]
    result = {"n": len(y), "spearman": _corr(y, pred, ranks=True), "r2": None}
    sst = ((y - y.mean()) ** 2).sum() if len(y) else 0
    if sst > 0:
        result["r2"] = float(1 - ((y - pred) ** 2).sum() / sst)
    return result


def _short_stats(x):
    x = [float(t) for t in x if t is not None and np.isfinite(t)]
    return {"n": len(x), "median": float(np.median(x)) if x else None,
            "min": min(x) if x else None, "max": max(x) if x else None}


def _finite_list(x):
    return [float(t) if np.isfinite(t) else None for t in np.ravel(x)]


def _fit_scale(a, tr, guard=True):
    raw = a[tr]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(raw, axis=0)
        observed_range = np.nanmax(raw, axis=0) - np.nanmin(raw, axis=0)
    med = np.nan_to_num(med)
    keep = np.isfinite(observed_range) & (observed_range > 1e-12)
    v = np.where(np.isfinite(raw), raw, med)
    mu = v.mean(0)
    sigma = v.std(0)
    sigma[~keep | (sigma < 1e-12)] = 1.0
    if guard:
        scale_floor = np.maximum(1e-3*np.abs(v).max(axis=0),1e-8)
        sigma = np.maximum(sigma, scale_floor)
    z = (np.where(np.isfinite(a), a, med) - mu) / sigma
    if guard:
        z = np.clip(z,-6,6); z -= z[tr].mean(axis=0)
    z[:, ~keep] = 0
    return z, sigma, keep


def _center_gram(g):
    return g - g.mean(0)[None, :] - g.mean(1)[:, None] + g.mean()


def _allowed(groups):
    return groups[:, None] != groups[None, :]


def _neighborhood(da, db, allowed, k=5):
    scores = []
    for i in range(len(da)):
        valid = np.flatnonzero(allowed[i])
        ki = min(k, len(valid))
        if not ki:
            continue
        # Fractional membership at the k-th boundary avoids favorable index
        # tie-breaking for constant, zero, or duplicate-distance rows.
        def memberships(d):
            vals = d[i, valid]
            lim = np.partition(vals, ki - 1)[ki - 1]
            tied = np.isclose(vals, lim, rtol=1e-9, atol=1e-12)
            strict = (vals < lim) & ~tied
            w = strict.astype(float)
            w[tied] = (ki - strict.sum()) / tied.sum()
            return w
        scores.append(float(np.dot(memberships(da), memberships(db)) / ki))
    return float(np.mean(scores)) if scores else None


def _geometry(za, zb, ga):
    if len(za) < 4:
        return {}
    da, db = cdist(za, za), cdist(zb, zb)
    allow = _allowed(ga)
    mask = np.triu(allow, k=1)
    ag, bg = _center_gram(za @ za.T), _center_gram(zb @ zb.T)
    norm = np.linalg.norm(ag) * np.linalg.norm(bg)
    nn = _neighborhood(da, db, allow)
    return {"n": len(za), "n_between_group_pairs": int(mask.sum()),
            "linear_cka": float(np.sum(ag * bg) / norm) if norm > 1e-14 else None,
            "distance_spearman": _corr(da[mask], db[mask], ranks=True),
            "knn_overlap_fractional_at_ties": nn}


def _ridge_direction(z_train, y_train):
    # The kernel is divided by the number of informative features so that a
    # fixed preset penalty is not automatically weaker in wider modalities.
    p = max(1, int(np.any(z_train != 0, axis=0).sum()))
    kernel = z_train @ z_train.T / p
    a = solve(kernel + np.eye(len(kernel)) * 0.10,
              y_train - y_train.mean(), assume_a="pos", check_finite=False)
    return z_train.T @ a / p


def _pc1(z_train):
    g = z_train @ z_train.T
    vals, vecs = np.linalg.eigh(g)
    if not len(vals) or vals[-1] <= 1e-14:
        return np.zeros(z_train.shape[1])
    return _unit(z_train.T @ vecs[:, -1])


def _band_summary(wave, coefficients, supports, axis):
    if not coefficients:
        return {}
    B = np.asarray(coefficients)
    usable = np.asarray(supports, bool)
    # In each fold B is a unit direction in fixed original intensity units,
    # NOT each fold's different z-score coordinates. No causal interpretation.
    mean_dir = B.mean(0)
    amp = np.abs(mean_dir)
    signal_cut = float(np.percentile(amp, 90))
    # Window comparison excludes coordinates unavailable in any train fold.
    common = np.all(usable, axis=0)
    agg = {}
    for low, high in BANDS:
        w = np.isfinite(wave) & (wave >= low) & (wave <= high)
        selected = common & w
        frac, enrich = [], []
        for b in B:
            den = float(np.dot(b, b))
            ss = float(np.dot(b[selected], b[selected]))
            frac.append(ss / den if den > 0 else None)
            enrich.append((ss / selected.sum()) / (den / len(b))
                          if den > 0 and selected.any() else None)
        important = selected & (amp >= max(signal_cut, 1e-14))
        signs = np.sign(B[:, important])
        denom = (np.abs(signs) > 0).sum(0)
        agreement = np.abs(signs.sum(0)) / np.maximum(1, denom)
        agg[f"{int(low)}-{int(high)}"] = {
            "grid_points": int(w.sum()), "stable_observed_points": int(selected.sum()),
            "ridge_energy_fraction": _short_stats(frac),
            "ridge_energy_per_point_vs_global": _short_stats(enrich),
            "high_amplitude_points_count": int(important.sum()),
            "high_amplitude_points_same_sign_fraction": _short_stats((1 + agreement) / 2),
        }
    agg["panel_data"] = {
        "wavenumber": _finite_list(wave),
        "fold_mean_direction": _finite_list(mean_dir),
        "fold_direction_std": _finite_list(B.std(0)),
        "fold_sign_consensus_signed": _finite_list(np.sign(B).mean(0)),
        "tested_ridge_axis": axis,
    }
    return agg


def run(X, y, groups, outer, seed=42, wavenumbers=None, feature_names=None, guard=True):
    """Return JSON-friendly diagnostics without fitting anything on held-out labels."""
    y, groups = np.asarray(y, float).reshape(-1), np.asarray(groups).reshape(-1)
    if len(groups) != len(y) or not np.isfinite(y).all():
        raise ValueError("groups/y length mismatch, or y not finite")
    n = len(y)
    outer = [(np.asarray(tr, int), np.asarray(te, int)) for tr, te in outer]
    if not outer or not np.array_equal(np.sort(np.concatenate([te for _, te in outer])), np.arange(n)):
        raise ValueError("outer must be a complete, nonrepeating test partition")
    for tr, te in outer:
        if len(tr) < 2 or np.intersect1d(tr, te).size or set(groups[tr]).intersection(groups[te]):
            raise ValueError("invalid outer split or group leakage")
    arrays = {}
    for key, value in X.items():
        value = np.asarray(value, float)
        if value.ndim != 2 or len(value) != n or not value.shape[1]:
            continue
        arrays[str(key)] = np.where(np.isfinite(value), value, np.nan)
    fold_values = {k: [] for k in arrays}
    geo = {f"{a}|{b}": [] for a, b in combinations(arrays, 2)}
    obs = {k: np.isfinite(v).any(1) for k, v in arrays.items()}
    oof = {k: np.full((3, n), np.nan) for k in arrays}
    raw_unit = {k: [] for k in arrays}
    standardized_unit = {k: [] for k in arrays}
    supports = {k: [] for k in arrays}
    for fid, (tr, te) in enumerate(outer):
        fold = {}
        for k, arr in arrays.items():
            z, scale, keep = _fit_scale(arr, tr, guard)
            fold[k] = z[te]
            b = _ridge_direction(z[tr], y[tr])
            # Dy/Dx = (Dy/Dz) / sigma for unclipped points. Unit-normalize only after mapping
            # into common native coordinates; these are same modality only.
            raw_unit[k].append(_unit(b / scale))
            standardized_unit[k].append(_unit(b))
            supports[k].append(keep)
            pc = _pc1(z[tr])
            ps = z[tr] @ pc
            denom = float(np.dot(ps, ps))
            slope = float(np.dot(ps, y[tr] - y[tr].mean()) / denom) if denom > 1e-14 else 0.
            good = te[obs[k][te]]
            oof[k][0, good] = y[tr].mean() + z[good] @ b
            oof[k][1, good] = y[tr].mean() + (z[good] @ pc) * slope
            oof[k][2, good] = z[good] @ _unit(b)
            angle = abs(float(np.dot(_unit(b), pc))) if np.linalg.norm(b) and np.linalg.norm(pc) else None
            ydist = np.abs(y[te, None] - y[None, te])
            mask = np.triu(_allowed(groups[te]) & np.outer(obs[k][te], obs[k][te]), k=1)
            d = cdist(z[te], z[te])
            fold_values[k].append({
                "fold": fid, "n_train": len(tr), "n_test_observed": len(good),
                "informative_features": int(keep.sum()), "ridge_pc1_abs_cosine": angle,
                "distance_vs_target_delta_spearman": _corr(d[mask], ydist[mask], ranks=True),
                "ridge_test": _scores(y[good], oof[k][0, good]),
                "pc1_test": _scores(y[good], oof[k][1, good]),
                "ridge_train": _scores(y[tr], y[tr].mean() + z[tr] @ b)
            })
        for a, b in combinations(arrays, 2):
            t = obs[a][te] & obs[b][te]
            entry = _geometry(fold[a][t], fold[b][t], groups[te][t])
            if entry:
                entry.update({"fold": fid, "ridge_oof_score_rank_correlation_in_fold":
                              _corr(oof[a][0, te[t]], oof[b][0, te[t]], ranks=True)})
                geo[f"{a}|{b}"].append(entry)
    spectrum = {}
    modal = {}
    for k in arrays:
        B = np.asarray(raw_unit[k])
        gram = B @ B.T
        valid_axes = np.linalg.norm(B, axis=1) > 0
        tri = np.triu(np.outer(valid_axes, valid_axes), k=1)
        Z = np.asarray(standardized_unit[k])
        support = np.asarray(supports[k], bool)
        named = list((feature_names or {}).get(k, []))
        if len(named) != arrays[k].shape[1]:
            named = [f"feature_{i}" for i in range(arrays[k].shape[1])]
        mean_energy = (Z**2).mean(0)
        strong = np.flatnonzero(support.all(0) & (mean_energy > 1e-14))
        strong = sorted(strong, key=lambda i: (-mean_energy[i], i))[:12]
        top_features = [{
            "index": int(i), "name": str(named[i]),
            "mean_standardized_direction_energy": float(mean_energy[i]),
            "median_signed_loading": float(np.median(Z[:, i])),
            "fold_positive_fraction": float((Z[:, i] > 0).mean()),
            "fold_negative_fraction": float((Z[:, i] < 0).mean()),
        } for i in strong]
        modal[k] = {
            "n_eligible": int(obs[k].sum()), "n_features": arrays[k].shape[1],
            "mean_feature_observed_fraction": float(np.isfinite(arrays[k]).mean()),
            "ridge_oof": _scores(y, oof[k][0]), "pc1_oof": _scores(y, oof[k][1]),
            "ridge_fold_axis_signed_cosine_native_units": _short_stats(gram[tri]),
            "fold_diagnostics": fold_values[k],
            "top_standardized_direction_features_exploratory": top_features,
            "panel_data": {"fold_axis_cosine_matrix": gram.tolist(),
                           "ridge_oof_prediction": _finite_list(oof[k][0]),
                           "pc1_oof_prediction": _finite_list(oof[k][1])},
        }
        if k == "full" and wavenumbers is not None:
            wave = np.asarray(wavenumbers, float).reshape(-1)
            if len(wave) == arrays[k].shape[1]:
                spectrum = _band_summary(wave, raw_unit[k], supports[k], _finite_list(oof[k][0]))
            else:
                spectrum = {"status": "wavenumber length differs from full feature dimension"}
    pairs = {}
    for k, vals in geo.items():
        pairs[k] = {"fold_diagnostics": vals}
        for metric in ("linear_cka", "distance_spearman", "knn_overlap_fractional_at_ties",
                       "ridge_oof_score_rank_correlation_in_fold"):
            pairs[k][metric] = _short_stats([row.get(metric) for row in vals])
        a, b = k.split("|")
        pairs[k]["pooled_oof_ridge_score_rank_correlation"] = _corr(oof[a][0], oof[b][0], ranks=True)
    return {"seed_metadata": int(seed), "scale_floor_and_clip": bool(guard), "modalities": modal, "cross_modal": pairs,
            "spectral_windows": spectrum,
            "limitations": [
                "Fixed ridge penalty and one locked split partition; these are descriptive diagnostic axes, not confirmatory effects.",
                "Signed fold cosines compare unit gradients in the same modality's native feature coordinates after undoing each fold's scaling; units cannot be compared across modalities.",
                "Cross-modal geometry uses only held-out paired samples under transforms fit on training rows, with no target-driven alignment; CKA retains same-group rows, distance ranks and kNN exclude within-group comparisons.",
                "Completely missing modality rows never enter that modality's test diagnostics; partial missing values use training medians. Geometry retains any consequences of partial missingness.",
                "Near-collinear wavenumbers can share or trade coefficient weight. Band enrichment and directions are neither band ablation nor proof of causation. Bootstrap or holdout evidence for predictive gain must come from a separately locked comparison.",
                "Named feature rankings compare fold-standardized direction energy and permit descriptive chemical clustering only, not per-feature causal or inferential claims.",
                "Fold training sets overlap, so fold sign agreement is a stability description, never a probability of finding a transferable direction."
            ]}
