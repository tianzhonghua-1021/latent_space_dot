"""Exploratory raw-spectrum revisit on immutable original record IDs.

From latent_space_dot: python round2/raw_spectra.py --source ../source_latent
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark as b
from data import FILES, load, neighborhood
from extension import evaluate, fitpath

GRID = np.arange(700., 3900.1, 5.)
FOCUS = ((1120., 1200.), (1740., 1800.), (3200., 3400.))
ANCHOR = [('fullW', 1.), ('chain35', .1)]


def _sha(buf):
    return hashlib.sha256(buf).hexdigest()


def original(source, ids, w, X, y):
    base = source / '2_spec_stage1_reproduction'
    bath = base / 'data/bath1709'
    folder = base / 'sources/ftir_prior/data'
    cache = json.loads((source / FILES[0]).read_text(encoding='utf-8-sig'))
    s = cache['source']
    for filename, field in [('graphs.csv', 'graphs_sha256'), ('Dataset.csv', 'Dataset_sha256')]:
        buf = (bath / filename).read_bytes()
        if s[field] not in (_sha(buf), _sha(buf.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))):
            raise ValueError(f'source mismatch: {filename}')
    with (bath / 'graphs.csv').open(encoding='utf-8-sig', newline='') as f:
        pairs = list(csv.reader(f))
    with (bath / 'Dataset.csv').open(encoding='utf-8-sig', newline='') as f:
        items = list(csv.DictReader(f))
    if len(set(r['Item'] for r in items)) != len(items) or len(set(row[0] for row in pairs)) != len(pairs):
        raise ValueError('duplicate Item or spectrum ID')
    item = {r['Item']: r for r in items}
    if not np.allclose([np.log10(float(item[k]['CO2'])) for k in ids], y, rtol=0, atol=1e-10):
        raise ValueError('target disagreement')
    n = len(y); byid = dict(zip(ids, range(n)))
    records, historical = [[] for _ in ids], [[] for _ in ids]
    ids_seen = []
    for sid, iid in pairs:
        if iid not in byid:
            continue
        path = folder / f'{int(sid)}.csv'
        if _sha(path.read_bytes()) != s['spectra_sha256'][str(int(sid))]:
            raise ValueError(f'raw record hash mismatch {sid}')
        arr = np.loadtxt(path, delimiter=',')
        arr = arr[np.argsort(arr[:, 0]), :2]
        if not np.isfinite(arr).all() or np.any(np.diff(arr[:, 0]) <= 0):
            raise ValueError(f'invalid raw record {sid}')
        if not (arr[0, 0] <= GRID[0] and arr[-1, 0] >= GRID[-1]):
            raise ValueError(f'incomplete coverage on locked physical grid for {sid}')
        i = byid[iid]
        records[i].append(np.interp(GRID, arr[:, 0], arr[:, 1]))
        historical[i].append(interp1d(arr[:, 0], arr[:, 1], kind='nearest',
                                       bounds_error=False, fill_value='extrapolate')(w))
        ids_seen.append(int(sid))
    if set(ids_seen) != set(s['spectrum_ids']).intersection(int(si) for si, i in pairs if i in byid):
        raise ValueError('raw record membership differs from the artifact')
    counts = np.array([len(z) for z in records])
    if np.min(counts) < 1:
        raise ValueError('missing a spectrum for at least one Item in the analysis cohort')
    err = np.max(np.abs(np.stack([np.mean(z, axis=0) for z in historical])-X['full']))
    if err > 5.01e-9:  # Stage 1a serializes reconstructed means to eight decimals.
        raise ValueError(f'raw nearest-interpolated pooling != cached benchmark; error {err}')
    K = ['mean', 'median_shape', 'median_derivative', 'derivative_of_mean', 'replicate_shape_iqr', 'replicate_derivative_iqr', 'replicate_window_iqr']
    out = {k: [] for k in K}
    for z in records:
        z = np.asarray(z)
        smooth = gaussian_filter1d(z, 3, axis=1, mode='nearest')
        broad = gaussian_filter1d(z, 24, axis=1, mode='nearest')
        shape = smooth - broad
        shape /= np.maximum(np.sqrt(np.mean(shape**2, axis=1, keepdims=True)), 1e-8)
        deriv = np.gradient(shape, GRID, axis=1) * 100
        M = smooth.mean(0)-broad.mean(0)
        M /= max(np.sqrt(np.mean(M**2)), 1e-8)
        foldshape = np.median(shape, axis=0)
        foldderiv = np.median(deriv, axis=0)
        diff = np.full(len(GRID), np.nan)
        diffs = (np.diff(np.quantile(shape, [.25, .75], axis=0), axis=0)[0],
                 np.diff(np.quantile(deriv, [.25, .75], axis=0), axis=0)[0]) if len(z) >= 3 else (diff, diff)
        bands = [val[(GRID >= lo) & (GRID <= hi)].mean() for val in diffs for lo, hi in FOCUS]
        for key, a in zip(K, (z.mean(0), foldshape, foldderiv, np.gradient(M, GRID)*100, *diffs, bands)):
            out[key].append(a)
    metadata = {'raw_trace_count': len(ids_seen), 'items_ge3_replicates': int(np.sum(counts >= 3)),
                'items_single_trace': int(np.sum(counts == 1)), 'cached_mean_max_absolute_difference': float(err),
                'grid': {'start_cm1': GRID[0], 'end_cm1': GRID[-1], 'step_cm1': 5.},
                'history_replay': 'Original Bath SID→Item table, SHA256-verified records, no spectra outside cohort. Legacy near interpolation and extrapolation replayed solely to confirm cached means; new blocks use linear interpolation without any extrapolation on fixed grid.',
                'replicate_caveat': 'Spectra sharing Item need not be true repeated measurements under identical conditions. Dispersion may reflect sample source, protocol, or processing differences, not just experimental noise.'}
    return {k: np.stack(a) for k, a in out.items()}, counts, np.array([item[k]['Chemical Family'].strip() for k in ids]), metadata


def build(X, y, t, v, w, names, raw, counts):
    T, V, j = b.transform(X['full'], t, v, mincov=.75)
    g = w[j]
    wt = np.ones(len(g))
    wt[(g >= 1120) & (g <= 1200)] = np.sqrt(8)
    wt[(g >= 3200) & (g <= 3400)] = 2.
    B = {'fullW': b.kernel(T * wt, V * wt, 'linear')}
    T, V, j = b.transform(X['chain'], t, v, mincov=.75)
    m = np.array([k.startswith(('N3_', 'N5_')) for k in names['chain']])[j]
    B['chain35'] = b.kernel(T[:, m], V[:, m], 1)
    c = np.log1p(counts)
    Tc, Vc, _ = b.transform(c[:, None], t, v)
    B['acquisition_count_control'] = b.kernel(Tc, Vc, 'linear')
    for key, A in raw.items():
        T, V, j = b.transform(A, t, v, mincov=.45 if 'iqr' in key else .85)
        # For spread summaries remove the training-only linear dependence on
        # number of available traces, fit on eligible training records only.
        # Give no feature signal for unavailable Item spread; compare a
        # count-only control separately rather than rewarding availability.
        if 'iqr' in key:
            tr_ok, val_ok = counts[t] >= 3, counts[v] >= 3
            xtr, xva = c[t], c[v]
            if T.shape[1] and np.sum(tr_ok) > 2:
                cm = xtr[tr_ok].mean()
                vm = T[tr_ok].mean(0)
                slope = (xtr[tr_ok] - cm) @ (T[tr_ok] - vm) / max(np.square(xtr[tr_ok]-cm).sum(), 1e-10)
                T = T - vm - (xtr-cm)[:, None] * slope
                V = V - vm - (xva-cm)[:, None] * slope
            T[~tr_ok] = 0
            V[~val_ok] = 0
        def kernel_mode(M, N, mode):
            if 'iqr' not in key:
                return b.kernel(M, N, mode)
            K = np.zeros((len(t), len(t)))
            Q = np.zeros((len(v), len(t)))
            if tr_ok.any() and M.shape[1]:
                smallK, smallQ = b.kernel(M[tr_ok], N[val_ok], mode)
                K[np.ix_(tr_ok, tr_ok)] = smallK
                Q[np.ix_(val_ok, tr_ok)] = smallQ
            return K, Q
        B[key+'L'] = kernel_mode(T, V, 'linear')
        B[key+'R'] = kernel_mode(T, V, 1)
        if T.shape[1]:
            r = y[t]-y[t].mean()
            nrm = .25 * np.square(T).sum()/len(t)+1e-6
            a = T.T @ np.linalg.solve(T@T.T + np.eye(len(T))*nrm, r)
            B[key+'axis'] = kernel_mode(T@a[:,None], V@a[:,None], 'linear')
        else:
            B[key+'axis'] = B[key+'L']
    return B


def design():
    D = {'anchor': ANCHOR, 'count_control': ANCHOR+[('acquisition_count_control', .2)]}
    for key in ('mean', 'median_shape', 'median_derivative', 'derivative_of_mean',
                'replicate_shape_iqr', 'replicate_derivative_iqr', 'replicate_window_iqr'):
        for suffix in ('L', 'R', 'axis'):
            for wt in (.12, .35):
                D[f'{key}{suffix}:{wt}'] = ANCHOR+[(key+suffix, wt)]
    return D


def family_masks(D):
    k = list(D)
    labels = ['mean', 'median_shape', 'median_derivative', 'derivative_of_mean',
              'replicate_shape_iqr', 'replicate_derivative_iqr', 'replicate_window_iqr']
    out = {x: np.array([v.startswith(x) for v in k]) for x in labels}
    return {'anchor': np.array([i=='anchor' for i in k]),
            'any_raw_feature': np.array([i not in ('anchor', 'count_control') for i in k]),
            'count_control': np.array([i=='count_control' for i in k]), **out}


def fit_fold(X, Y, g, t, v, w, names, raw, c, seed):
    D = design(); masks = family_masks(D)
    O = np.empty((len(D), len(b.ALPHA), len(t)))
    for tr, vl in b.split(g[t], 3, seed):
        O[:, :, vl] = fitpath(build(X, Y, t[tr], t[vl], w, names, raw, c), Y[t[tr]], D)
    loss = np.square(O-Y[t]).mean(2)
    P = fitpath(build(X, Y, t, v, w, names, raw, c), Y[t], D)
    pred, chosen = {}, {}
    for k, mask in masks.items():
        i,j = np.unravel_index(np.argmin(np.where(mask[:, None], loss, np.inf)), loss.shape)
        pred[k] = P[i,j]
        chosen[k] = [list(D)[i], float(b.ALPHA[j])]
    return pred, chosen


def compare(X, y, g, w, names, raw, counts):
    allpred, choices = {}, {}
    for seed in b.SEEDS:
        P, Q = {}, []
        for f, (t, v) in enumerate(b.split(g, 5, seed)):
            pred, rec = fit_fold(X,y,g,t,v,w,names,raw,counts,seed+1009*(f+1))
            for k, a in pred.items():
                P.setdefault(k, np.full(len(y), np.nan))[v] = a
            Q.append(rec)
        assert all(np.isfinite(p).all() for p in P.values())
        choices[seed] = Q
        allpred[seed] = P
    return {'scores': evaluate(allpred, y, g), 'selected': choices}


def family_test(X,y,g,w,names,raw,counts,families):
    out = {}
    for name, n in sorted(Counter(families).items()):
        if n < 5 or name == 'Other':
            continue
        te = np.flatnonzero(families == name)
        tr = np.flatnonzero(~np.isin(g, g[te]))
        assert set(g[te]).isdisjoint(g[tr])
        p, c = fit_fold(X,y,g,tr,te,w,names,raw,counts,807)
        base = np.mean(np.abs(p['anchor']-y[te]))
        out[name] = {'n_items': len(te), 'n_canonical_groups': len(set(g[te])),
                     'n_embargoed': len(y)-len(te)-len(tr),
                     'anchor_MAE_log10': base, 'selector_MAE_log10': np.mean(np.abs(p['any_raw_feature']-y[te])),
                     'selected': c['any_raw_feature']}
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path(__file__).with_name('raw_spectra_results.json'))
    a=p.parse_args()
    X,y,g,ids,w,names,audit=load(a.source)
    raw,c,f,meta=original(a.source,ids,w,X,y)
    with threadpool_limits(1):
        chem, _ = neighborhood(g)
        out={'exploratory_only': True, 'source_commit': audit['commit'], 'provenance': meta,
             'analysis_note': 'Compared with the full nonablated FTIR-weighted plus Chain35 anchor in identical nested folds. Feature forms, added weights and regularization selected only in grouped inner CV per family; paired 90% group bootstrap across fixed cross-fitted predictions averaged over same seeds. Post-screening on reused cohort, no multiplicity adjustment or independent confirmation. Group bootstrap conditional on trained predictions. For replicate-IQR, kernels center on eligible items; unavailable IQR contributes zero kernel rows. Count residualization is linear only.',
             'canonical': compare(X,y,g,w,names,raw,c),
             'morgan_0p70_blocks': compare(X,y,chem,w,names,raw,c),
             'named_family_holdout': family_test(X,y,g,w,names,raw,c,f)}
    a.out.write_text(json.dumps(b.plain(out), ensure_ascii=False, indent=1, allow_nan=False)+'\n', encoding='utf8')

if __name__=='__main__':
    main()
