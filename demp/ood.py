"""Out-of-distribution broadening of the DEmP2026 PDz (config block ood; on by default, skipped under holdout calibration).

kNN distance d of an object = median Euclidean distance to its ood.k nearest training objects (the lower median for even k: the
((k - 1) // 2 + 1)-th nearest), in the standardized network inputs (core.apply_prep) of the columns ood.columns (None: every input); exact
search with k-d trees (scipy cKDTree, float64, one tree per fold built once per model and kept in memory; on the CPU for every device, so
CPU and GPU runs give the same distances), cross-fitted like the networks: an object of fold k (training objects their own fold, other
targets the hash fold of their id) is measured against the training objects outside fold k.  r = d / the median out-of-fold (OOF) d
of the training objects.
Fit (after the final calibration, on the OOF PDz of all training objects, calibrated):
   step A  one PIT map (as the calibration maps) per distance bin; edges at the OOF r quantiles ood.quantiles (default 50, 80, 95, 99,
           99.9 %); bins with < calibration.min_cell objects take the map of the next lower bin
   step B  beyond the last edge r_e the step-A PDz is further stretched about its median by s(r) / s(r_e) and mixed with the training
           n(z) floor of the PDz (core.prior_floor) by m(r) - m(r_e), s(r) = max(1, (r / r0)^g), m(r) = min(0.5, b ln max(1, r / r0));
           r0 (an OOF r quantile of ood.r0_quantiles), g and b minimize the mean CRPS of the OOF objects (grid ood.g_grid x ood.b_grid),
           fitted on the calibrated OOF PDz without step A (the stretch law the training's own tail asks for, extrapolated beyond it)
Use: the broadened PDz gives the Q30 output, the 68 / 95 % intervals, STD / CONF / RISK and the MC draw; the location estimates (MEAN,
MODE, MEDIAN, BEST) are those of the calibrated PDz before broadening.  Catalog columns (ood.flag_distance effective, the default; the
effective distance of an object should not depend on how many of its bands are observed): PHOTOZ_KNN_DIST = the effective distance r_e,
PHOTOZ_OOD = 1 if r_e is above the OOF ood.flag_percentile percentile of the training objects' r_e (no observed column: r_e NaN,
flagged); it needs ood.columns (None: every input, too many missing patterns; the columns then come from r as with filled).  r_e of an
object with the observed columns O (its missing pattern) = d_O / the median OOF d_O of the training objects seen through O, d_O = the
same cross-fitted distance in the columns O only, against the training objects that have every column of O (a complete training object
can be seen through any O, as band hiding - randomly hiding bands during training, network.mask_bands - shows it to the networks); the
reference = ood.n_ref of those training objects, a subsample seeded by compute.seed and the pattern (any chunking or order gives the same
r_e).  The broadening above keeps r (missing inputs at the training median), so the PDz and the point estimates do not depend on
flag_distance.  ood.flag_distance filled: PHOTOZ_KNN_DIST = r, PHOTOZ_OOD = 1 if r is above the OOF ood.flag_percentile percentile."""
import hashlib
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.spatial import cKDTree

DEFAULTS = dict(enabled=True, k=10, columns=None, quantiles=[0.5, 0.8, 0.95, 0.99, 0.999], r0_quantiles=[0.8, 0.9, 0.95, 0.99],
                g_grid=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], b_grid=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8], flag_percentile=99.0,
                flag_distance='effective', n_ref=20000, tree_cache=64)
CHUNK = 20000
ROWS = 1000                                             # apply: objects per thread block
_TREES = [None, {}]                                     # (ref array the trees belong to, {fold: tree}); rebuilt when the model changes
_PTREES = [None, OrderedDict(), {}]                     # effective distance: (ref array, {pattern: (tree, rows, cols)} least recently
_PLOCK = threading.Lock()                               # used last, {pattern: reference median} of patterns not stored in the model)


def inputs(model, x):
    """the kNN coordinates (N, D) float64 from the standardized network inputs x"""
    c = model['ood']['columns'] if 'ood' in model else model['cfg']['ood'].get('columns')
    return np.asarray(x if c is None else x[:, list(c)], np.float64)


def _tree(o, f):
    """k-d tree of the training objects outside fold f (None: all), cached for the model's reference array"""
    if _TREES[0] is not o['ref']:
        _TREES[0], _TREES[1] = o['ref'], {}
    if f not in _TREES[1]:
        R = o['ref'].astype(np.float64)
        _TREES[1][f] = cKDTree(R if f is None else R[o['ref_fold'] != f], balanced_tree=False, compact_nodes=False)
    return _TREES[1][f]


def distances(model, S, fold):
    """cross-fitted kNN distance d (not divided by the OOF median) of the objects S (N, D) float64 with folds fold (None: against all
    training objects); threads = torch's (compute.threads)"""
    o = model['ood']; rank = (int(o['k']) - 1) // 2 + 1; w = torch.get_num_threads()
    if fold is None:
        return _tree(o, None).query(S, [rank], workers=w)[0][:, 0]
    d = np.empty(len(S))
    for f in np.unique(fold):
        m = fold == f
        d[m] = _tree(o, int(f)).query(S[m], [rank], workers=w)[0][:, 0]
    return d


def missing(model, R):
    """missing mask (N, D) of the kNN coordinates from the raw inputs R (core.raw_inputs, NaN = missing; indicator columns never missing)"""
    N = np.hstack([np.isnan(R), np.zeros((len(R), int(model['in_dim']) - R.shape[1]), bool)])
    c = model['ood']['columns'] if 'ood' in model else model['cfg']['ood'].get('columns')
    return N if c is None else N[:, list(c)]


def _kth(t, rf, Q, qf, rank, w):
    """distance to the rank-th nearest point of tree t (points of folds rf) outside the fold qf of each query Q (qf None: any point); the
    exact k-nearest distances of one tree over all folds, so equal to a search in the trees of the other folds"""
    d = np.full(len(Q), np.nan); todo = np.arange(len(Q)); K = rank if qf is None else 4 * rank
    while len(todo):
        K = min(K, t.n); dd, ii = t.query(Q[todo], list(range(1, K + 1)), workers=w)
        if qf is None:
            d[todo] = dd[:, rank - 1]; break
        c = np.cumsum(rf[ii] != qf[todo, None], 1); hit = c[:, -1] >= rank
        d[todo[hit]] = dd[hit, np.argmax(c[hit] >= rank, 1)]
        if K == t.n:
            break
        todo = todo[~hit]; K *= 4
    return d


def _ptree(o, p, size):
    """k-d tree of the training objects having every column observed in the pattern p (True = missing) in those columns, their rows
    and the columns; the size most recently used patterns are kept"""
    key = p.tobytes()
    with _PLOCK:
        if _PTREES[0] is not o['ref']:
            _PTREES[0], _PTREES[1], _PTREES[2] = o['ref'], OrderedDict(), {}
        if key in _PTREES[1]:
            _PTREES[1].move_to_end(key); return _PTREES[1][key]
    cols = np.where(~p)[0]; rows = np.where(~o['ref_miss'][:, cols].any(1))[0]
    v = (cKDTree(o['ref'][np.ix_(rows, cols)].astype(np.float64), balanced_tree=False, compact_nodes=False), rows, cols)
    with _PLOCK:
        _PTREES[1][key] = v
        while len(_PTREES[1]) > max(1, size):
            _PTREES[1].popitem(last=False)
    return v


def _pmed(o, p, tree, rank, w, store=False):
    """median OOF distance of the reference training objects seen through the observed columns of pattern p (stored in the model for
    the training patterns at the fit; otherwise computed once per process)"""
    key = p.tobytes(); e = o['eff']
    if key in e['dmed']:
        return e['dmed'][key]
    with _PLOCK:
        if _PTREES[0] is o['ref'] and key in _PTREES[2]:
            return _PTREES[2][key]
    t, rows, cols = tree; rf = o['ref_fold'][rows]
    h = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')
    sub = np.sort(np.random.default_rng([int(e['seed']), h]).choice(len(rows), min(int(e['n_ref']), len(rows)), replace=False))
    m = float(np.median(_kth(t, rf, o['ref'][np.ix_(rows[sub], cols)].astype(np.float64), rf[sub], rank, w)))
    if store:
        e['dmed'][key] = m
    else:
        with _PLOCK:
            _PTREES[2][key] = m
    return m


def effective(model, S, M, fold, store=False):
    """effective distance r_e (see the module text) of the objects S (N, D) float64 with the missing mask M (N, D) and folds fold (None:
    against all training objects); NaN without an observed column"""
    o = model['ood']; rank = (int(o['k']) - 1) // 2 + 1; w = torch.get_num_threads(); r = np.full(len(S), np.nan)
    pats, inv = np.unique(M, axis=0, return_inverse=True); inv = inv.ravel()
    for j, p in enumerate(pats):
        if p.all():
            continue
        q = np.where(inv == j)[0]; tree = _ptree(o, p, int(o['eff']['tree_cache'])); t, rows, cols = tree
        d = _kth(t, o['ref_fold'][rows], S[np.ix_(q, cols)], None if fold is None else np.asarray(fold)[q], rank, w)
        r[q] = d / _pmed(o, p, tree, rank, w, store)
    return r


def _crps(C, z, ze):
    return ((C - (ze[None, :] >= z[:, None])) ** 2)[:, :-1].sum(1) * (ze[1] - ze[0])


def _medians(C, ze):
    from demp.pointest import interp_rows
    return interp_rows(np.full((len(C), 1), 0.5), C, ze)[:, 0]


def stretch_mix(C, ze, s, m, floor, med=None):
    """CDFs C (N, n_edges) stretched about their medians by s (N,) (mass below the grid cut, renormalized) and mixed with the floor
    (the training n(z) floor of the PDz) by m (N,) -> PDzs (N, n_bins)"""
    med = _medians(C, ze) if med is None else med; dz = ze[1] - ze[0]
    t = np.clip((med[:, None] + (ze[None, :] - med[:, None]) / s[:, None] - ze[0]) / dz, 0, len(ze) - 1)
    j = np.minimum(np.floor(t).astype(int), len(ze) - 2); f = t - j; r = np.arange(len(C))[:, None]
    Cs = C[r, j] * (1 - f) + C[r, j + 1] * f
    Cs = (Cs - Cs[:, :1]) / np.maximum(Cs[:, -1:] - Cs[:, :1], 1e-300)
    p = np.clip(np.diff(Cs, axis=1), 0, None); p /= np.maximum(p.sum(1, keepdims=True), 1e-300)
    return (1 - m[:, None]) * p + m[:, None] * floor[None, :]


def _law(o, r):
    s = np.maximum(1.0, (r / o['r0']) ** o['g']); m = np.minimum(0.5, o['b'] * np.log(np.maximum(1.0, r / o['r0'])))
    return s, m


def fit(model, x, fold, p_oof, z, mag, log=print, R=None):
    """model['ood'] from the standardized inputs x (N, n_inputs), folds, raw OOF PDzs p_oof (N, n_bins), true z and i magnitudes of
    the training objects (after model['cal'] is final); R: their raw inputs (core.raw_inputs; needed for flag_distance effective)"""
    from demp import core
    cfg = model['cfg']; oc = dict(DEFAULTS, **(cfg.get('ood') or {})); pc = cfg['pdz']; ze = core.grid(pc)[1]
    floor = np.asarray(model['floor'], np.float64); mc = int(cfg['calibration']['min_cell'])
    o = dict(k=int(oc['k']), columns=oc['columns'], ref_fold=np.asarray(fold))
    model['ood'] = o
    o['ref'] = inputs(model, x).astype(np.float32)          # stored compactly; distances in float64 of these values
    S = o['ref'].astype(np.float64)
    d = distances(model, S, o['ref_fold']); o['dmed'] = float(np.median(d)); r = d / o['dmed']
    o['edges'] = np.quantile(r, oc['quantiles']); o['r_flag'] = float(np.percentile(r, oc['flag_percentile']))
    o['flag_percentile'] = float(oc['flag_percentile'])
    if oc['flag_distance'] == 'effective' and oc['columns'] is None:     # every input: too many missing patterns for one tree each
        log('[DEmP2026] ood: the effective distance needs ood.columns (a subset of the inputs); catalog columns from r (flag_distance filled)')
    elif oc['flag_distance'] == 'effective':
        fit_effective(model, missing(model, R), oc, log)
    else:
        assert oc['flag_distance'] == 'filled', f"ood.flag_distance {oc['flag_distance']}: effective or filled"
    P = np.vstack([core.calibrate(p_oof[s:s + CHUNK], model['cal'], pc, mag[s:s + CHUNK]) for s in range(0, len(z), CHUNK)])
    C = core._cdf(P); del P
    u = core._pit(C, z, ze); b = np.searchsorted(o['edges'], r)
    maps = [core._emap(u[b == j]) if (b == j).sum() >= mc else None for j in range(len(o['edges']) + 1)]
    for j in range(len(maps)):
        if maps[j] is None:
            maps[j] = maps[j - 1] if j > 0 and maps[j - 1] is not None else core._emap(u)
    o['maps'] = maps
    best = (0.0, None)
    for r0 in np.quantile(r, oc['r0_quantiles']):
        sel = np.where(r > r0)[0]; Cs, zs, rs = C[sel], z[sel], r[sel]; ms = _medians(Cs, ze); c0 = _crps(Cs, zs, ze).sum()
        for g in oc['g_grid']:
            for bb in oc['b_grid']:
                if g == 0 and bb == 0:
                    continue
                s = np.maximum(1.0, (rs / r0) ** g); m = np.minimum(0.5, bb * np.log(np.maximum(1.0, rs / r0)))
                c1 = sum(_crps(core._cdf(stretch_mix(Cs[i:i + CHUNK], ze, s[i:i + CHUNK], m[i:i + CHUNK], floor, ms[i:i + CHUNK])),
                               zs[i:i + CHUNK], ze).sum() for i in range(0, len(sel), CHUNK))
                if (c1 - c0) / len(z) < best[0]:
                    best = ((c1 - c0) / len(z), (float(r0), float(g), float(bb)))
    o['r0'], o['g'], o['b'] = best[1] if best[1] else (float(o['edges'][-1]), 0.0, 0.0)
    o['crps_gain'] = best[0]
    log(f"[DEmP2026] ood: kNN distance (k {o['k']}, {S.shape[1]} inputs) median OOF {o['dmed']:.4f}; r edges "
        f"{np.round(o['edges'], 3).tolist()}; flag r > {o['r_flag']:.3f} (OOF {o['flag_percentile']:g} %); beyond r_e: r0 {o['r0']:.3f} "
        f"g {o['g']} b {o['b']} (OOF CRPS {best[0]:+.5f})")


def fit_effective(model, M, oc=None, log=print):
    """the effective distance (catalog columns) of model['ood'] from the missing mask M (N, D) of its training objects"""
    o = model['ood']; oc = dict(DEFAULTS, **(model['cfg'].get('ood') or {})) if oc is None else oc
    o['ref_miss'] = np.asarray(M, bool)
    o['eff'] = dict(n_ref=int(oc['n_ref']), seed=int(model['cfg']['compute']['seed']), tree_cache=int(oc['tree_cache']), dmed={})
    re = effective(model, o['ref'].astype(np.float64), o['ref_miss'], o['ref_fold'], store=True)
    o['r_flag_eff'] = float(np.percentile(re[np.isfinite(re)], o['flag_percentile']))
    log(f"[DEmP2026] ood: effective distance for the catalog ({len(o['eff']['dmed'])} training missing patterns, reference "
        f"{o['eff']['n_ref']:,} per pattern); flag r_e > {o['r_flag_eff']:.3f}")


def flags(model, r):
    """catalog columns (distance, flag) from the kNN distances r: (N,) or (N, 2) (r, r_e)"""
    o = model['ood']
    if np.ndim(r) == 2:
        return r[:, 1], (~(r[:, 1] <= o['r_flag_eff'])).astype(np.int16)
    return r, (r > o['r_flag']).astype(np.int16)


def broaden(model, pcal, r):
    """broadened PDzs (N, n_bins) from the calibrated PDzs pcal and the distances r (in units of the OOF median)"""
    from demp import core
    o = model['ood']; ze = core.grid(model['cfg']['pdz'])[1]; C = core._cdf(pcal)
    b = np.searchsorted(o['edges'], r); out = np.empty_like(pcal, dtype=np.float64)
    for j in np.unique(b):
        m = b == j
        out[m] = core._apply_map(C[m], *o['maps'][j])
    re = float(o['edges'][-1]); x = np.where(r > re)[0]
    if len(x) and (o['g'] > 0 or o['b'] > 0):
        s, m = _law(o, r[x]); s0, m0 = _law(o, np.array([re]))
        out[x] = stretch_mix(core._cdf(out[x]), ze, s / s0, np.clip(m - m0, 0, 0.5), np.asarray(model['floor'], np.float64))
    return out


def apply(model, pcal, r, loc, threads=None):
    """broadened PDzs and their spread columns (pointest.spread_at at the locations loc of pcal) -> (PDzs, dict); in blocks of ROWS
    objects on threads threads (None: up to 16; every object is processed on its own, so the result is bit for bit the serial one for
    any blocking or thread count)"""
    from demp import core, pointest
    zc, ze = core.grid(model['cfg']['pdz']); zc, ze = zc.astype(float), ze.astype(float)

    def block(s):
        pb = broaden(model, pcal[s:s + ROWS], r[s:s + ROWS])
        return pb, pointest.spread_at(pb, ze, zc, {k: v[s:s + ROWS] for k, v in loc.items()})
    with ThreadPoolExecutor(threads or max(1, min(16, torch.get_num_threads()))) as ex:
        out = list(ex.map(block, range(0, len(pcal), ROWS)))
    return np.vstack([o[0] for o in out]), {k: np.concatenate([o[1][k] for o in out]) for k in out[0][1]}
