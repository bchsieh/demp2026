"""DEmP2026: an ensemble of engression networks (demp.stonet) -> PDz on the redshift grid -> PIT calibration -> Q30 + point estimates.
Q30: every PDz stored as its 30 quantiles at Gaussian levels, 16-bit codes, 60 bytes per object (demp.quantiles).

  model = train_model(cfg, X, E, z, devices)       X (N, n_mag) magnitudes (missing < -50), E (N, n_err) errors, z true redshifts
  out = estimate(model, X, E, start, device)      PDzs and point estimates of a block of objects at global rows start ...

Inputs: every magnitude column (missing -> the training median + one 0/1 indicator per column with missing values in the training set)
and log10 of the error columns of features.err_columns (invalid -> missing), standardized; response y = log(1 + z), standardized.
Defaults: calibration.mode crossfit, target_nets fold, network.n_networks 30 = 10 folds x nets_per_fold 3, ood.enabled (skipped with a
log line under holdout).
calibration.mode holdout: the training set is split (data.split_seed) into the network training part, a validation part
(network.val_frac: the epoch with the lowest validation energy loss is kept) and a calibration part (calibration.frac), which the networks
never see.  calibration.mode crossfit: the training set is split into n_networks
folds; network k is trained without fold k (validation: val_frac of the other folds); every training object gets an out-of-fold PDz from
the network that never saw it, the calibration maps are fitted on all of them, and a training object among the targets (matched by id)
gets its out-of-fold PDz; every other target the mean over all networks (calibration.target_nets all), or (target_nets fold) the
ensemble of one fold chosen from a hash of its id - then every target PDz is, like the calibration sample, the mean of the
network.nets_per_fold networks of one fold (n_networks = folds x nets_per_fold; network j belongs to fold j // nets_per_fold).

PDz: network.n_networks networks with seeds network.seed + 1000 k; each draws pdz.n_draws values of z per object; every draw adds a cubic
B-spline kernel (scale pdz.kernel_bins grid bins, variance kernel_bins^2 / 3 bins^2) to the grid z_min ... z_max (step dz); the PDz is the
mean over the networks, mixed with a floor of weight pdz.floor shaped as the training n(z) (histogram smoothed with a Gaussian of 5 bins,
+ 0.1 % uniform): the CDF is then strictly increasing, so that outliers get distinct PIT values instead of exactly 0 / 1, whose ties
would put steps into the calibration maps (and the calibration sets how much tail probability the outliers need).  The PDz is a
continuous function of the draws, so CPU and GPU give the same PDz up to float rounding.

Calibration (fitted on the calibration part, raw ensemble PDzs): step 1, per equal-count bin of log10 of the 68 % half-width
(calibration.width_bins), the empirical CDF F of the PIT values; calibrated CDF = F(CDF).  Step 2, per slice of the BEST estimate of the
raw PDz (calibration.zslice_edges) x width bin of the step-1 PDz, the same with the step-1 PIT values (cells with < min_cell objects: the
slice map; slices with < min_cell objects: no step 2).  Point estimates (demp.pointest) come from the calibrated PDz.
ood.enabled (crossfit only, default on): kNN-distance broadening of the PDz of objects far from the training set,
fitted on the out-of-fold PDz after the final calibration (demp.ood); the location estimates stay those of the calibrated PDz.  Catalog
columns KNN_DIST / OOD from the effective distance (ood.flag_distance effective; distance in the inputs each object has)."""
import hashlib
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from demp import ood, pointest, stonet, student
from demp import quantiles as dq

DEFAULTS = dict(
    features=dict(n_mag=77, use_columns=None, err_columns=list(range(11)), missing_below=-50.0, imag_column=12, aug_mode='LSST6_v1',
                  aug_columns=None, aug_groups=None, mask_groups=None, mask_errors='first', mask_source='donors', mask_donor_power=0.5),
    network=dict(n_networks=30, layers=8, hidden=1024, noise_dim=100, lr=3e-4, lr_schedule='cosine', epochs=300,
                 batch=4096, loss_draws=2, nets_per_fold=3, mask_bands=0.2, aug_errors=1.0, val_frac=0.05, seed=12345),
    calibration=dict(mode='crossfit', target_nets='fold', mag_bins=8, frac=0.10, width_bins=8, min_cell=200, zslice_edges=[0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.5, 3.0, 4.0, 8.0],
                     zslice_min=500, weights_file=None, save_inputs=False),
    pdz=dict(z_min=0.0, z_max=8.0, dz=0.01, n_draws=64, kernel_bins=1.80, floor=1e-3),
    data=dict(split_seed=20261101, group_column=None),
    compute=dict(threads=16, batch=512, gpu_batch=2048, seed=12345),
    student=dict(enabled=True, layers=8, hidden=1024, per_fold=3, epochs=120, lr=3e-4, batch=4096, weight_cap=10.0, seed=0),
    ood=dict(ood.DEFAULTS, columns=list(range(16))),                # LSST6_v1: the first 16 input columns
)
DATA_COLUMNS = dict(mag_prefix='mag', err_prefix='err', id_column='id', z_column='zspec')   # data.* column names of the FITS inputs


def settings(cfg):
    """config dict with every missing entry from DEFAULTS"""
    out = {k: dict(v) for k, v in DEFAULTS.items()}
    for k, v in (cfg or {}).items():
        out[k] = dict(out.get(k, {}), **v) if isinstance(v, dict) else v
    return out


# ---------------------------------------------------------------- inputs
def mag_cols(fcfg):
    """input columns given to the network: features.use_columns, default all n_mag"""
    u = fcfg.get('use_columns')
    return list(range(fcfg['n_mag'])) if u is None else [int(c) for c in u]


def raw_inputs(X, E, fcfg):
    """(N, n_used + n_err) float64 with NaN for missing values"""
    M = np.asarray(X, np.float64)[:, mag_cols(fcfg)].copy(); M[M < fcfg['missing_below']] = np.nan
    if fcfg['err_columns']:
        Er = np.asarray(E, np.float64)[:, fcfg['err_columns']]
        with np.errstate(all='ignore'):
            L = np.where((Er > 0) & (Er < 10), np.log10(np.clip(Er, 1e-6, None)), np.nan)
        M = np.hstack([M, L])
    return M


def prior_floor(z, pcfg):
    """the floor of the PDz on the grid: training n(z) smoothed with a Gaussian of 5 bins, + 0.1 % uniform, normalized"""
    zc, ze = grid(pcfg); h = np.histogram(np.clip(z, zc[0], zc[-1]), ze)[0].astype(np.float64)
    k = np.exp(-0.5 * (np.arange(-20, 21) / 5.0) ** 2); h = np.convolve(h, k / k.sum(), 'same'); h /= h.sum()
    return 0.999 * h + 0.001 / len(h)


def fit_prep(R):
    """median fill, missing indicators and standardization from the training inputs R (NaN = missing)"""
    med = np.nanmedian(R, 0); miss = np.isnan(R).any(0)
    F = _fill(R, med, miss)
    mu = F.mean(0); sd = F.std(0, ddof=1); sd[sd == 0] = 1.0
    return dict(med=med, miss=miss, mu=mu, sd=sd)


def _fill(R, med, miss):
    N = np.isnan(R)
    return np.hstack([np.where(N, med, R), N[:, miss].astype(np.float64)])


AUG_LSST6 = dict(bands=[0, 1, 2, 3, 4, 5], colors=[6, 7, 8, 9, 10], single=[12, 13])   # LSST6_v1 = the 77 columns of demp_lsst.features
                                                                                       # (bands, colors, cModel i, concentration)


def aug_sources(X, E, prep, fcfg, scale):
    """noise sources of the error augmentation (stonet.train aug); features.aug_mode independent: one source per column of aug_columns
    (default err_columns), its own error, loading 1 on that column only (inputs whose photometry columns each have their own error).
    aug_mode groups: features.aug_groups [[error column, [[column, loading], ...]], ...].
    aug_mode LSST6_v1 (default): one per band (its error; loads +1 on the magnitude, +1 / -1 on the colors
    m_b - m_b+1 / m_b-1 - m_b), one each for the cModel i magnitude and the concentration; scale x the measurement errors.  The other
    columns have no errors and are not perturbed; missing inputs are not perturbed."""
    n = len(X); D = len(prep['mu']); cols = mag_cols(fcfg); pos = {c: i for i, c in enumerate(cols)}
    Er = np.asarray(E, np.float64)
    if fcfg.get('aug_mode', 'LSST6_v1') == 'groups':           # features.aug_groups: [[error column, [[column, loading], ...]], ...]
        G = fcfg['aug_groups']
        S = np.stack([np.where((Er[:, g[0]] > 0) & (Er[:, g[0]] < 10), Er[:, g[0]], 0.0) for g in G], 1) * float(scale)
        M = np.zeros((len(G), D))
        for j, g in enumerate(G):
            for c, v in g[1]:
                if int(c) in pos:
                    M[j, pos[int(c)]] = float(v)
        M /= prep['sd'][None, :]
        K = np.ones((n, D), np.float32); K[:, :len(cols)] = ~np.isnan(raw_inputs(X, E, fcfg)[:, :len(cols)])
        return S.astype(np.float32), M.astype(np.float32), K
    if fcfg.get('aug_mode', 'LSST6_v1') == 'independent':       # every listed column by its own error, independently
        src = [int(c) for c in (fcfg.get('aug_columns') or fcfg['err_columns'])]
        S = np.stack([np.where((Er[:, c] > 0) & (Er[:, c] < 10), Er[:, c], 0.0) for c in src], 1) * float(scale)
        M = np.zeros((len(src), D))
        for j, c in enumerate(src):
            if c in pos:
                M[j, pos[c]] = 1.0
        M /= prep['sd'][None, :]
        K = np.ones((n, D), np.float32); K[:, :len(cols)] = ~np.isnan(raw_inputs(X, E, fcfg)[:, :len(cols)])
        return S.astype(np.float32), M.astype(np.float32), K
    a = AUG_LSST6; src = a['bands'] + a['single']
    S = np.stack([np.where((Er[:, c] > 0) & (Er[:, c] < 10), Er[:, c], 0.0) for c in src], 1) * float(scale)
    M = np.zeros((len(src), D))
    put = lambda j, c, v: M.__setitem__((j, pos[c]), v) if c in pos else None          # columns not used: no loading
    for j, b in enumerate(a['bands']):
        put(j, b, 1.0)
        if j < len(a['colors']):
            put(j, a['colors'][j], 1.0)
        if j > 0:
            put(j, a['colors'][j - 1], -1.0)
    for j, c in enumerate(a['single']):
        put(len(a['bands']) + j, c, 1.0)
    M /= prep['sd'][None, :]
    K = np.ones((n, D), np.float32); K[:, :len(cols)] = ~np.isnan(raw_inputs(X, E, fcfg)[:, :len(cols)])
    return S.astype(np.float32), M.astype(np.float32), K


def mask_spec(prep, fcfg):
    """band hiding (randomly hiding bands during training, network.mask_bands): per band, the standardized input positions and values
    of 'missing' (median fill, indicator 1) for its magnitude, its colors and its error input; features.mask_groups [[input columns of
    band 1], ...] (default LSST6_v1: GAaP 1.0 magnitude b,
    colors b-1 / b, error column b); features.mask_errors first (default): the error input of the group's first column only, all: of every
    column of the group (for groups whose error columns are all invalid whenever the group is missing)"""
    cols = mag_cols(fcfg); pos = {c: i for i, c in enumerate(cols)}; ec = list(fcfg['err_columns'] or [])
    nraw = len(cols) + len(ec); ind = {j: nraw + k for k, j in enumerate(np.where(prep['miss'])[0])}
    groups = fcfg.get('mask_groups')
    if groups is None:
        a = AUG_LSST6
        groups = [[b] + [a['colors'][j] for j in (k - 1, k) if 0 <= j < len(a['colors'])] for k, b in enumerate(a['bands'])]
    out = []
    for k, g in enumerate(groups):
        raw = [pos[c] for c in g if c in pos] + [len(cols) + ec.index(c) for c in (g if fcfg.get('mask_errors') == 'all' else g[:1]) if c in ec]
        P, V = [], []
        for j in raw:
            P.append(j); V.append((prep['med'][j] - prep['mu'][j]) / prep['sd'][j])
            if j in ind:
                P.append(ind[j]); V.append((1.0 - prep['mu'][ind[j]]) / prep['sd'][ind[j]])
        out.append((np.array(P), np.array(V, np.float32), raw))
    return out


def donor_spec(R, prep, power=1.0):
    """band hiding with real missing patterns (features.mask_source donors).  Every incomplete training object
    (any raw input missing: values and errors alike) is a donor; a hidden object gets the full raw missing pattern of a random donor (so the
    patterns are drawn as often as they occur), the hidden inputs set to their standardized median fill and their indicators to 1, as for
    a real gap.  features.mask_donor_power a - a pattern is drawn with weight count^a (1: as often as it occurs, 0.5: rare patterns more
    often).
    -> P (n_patterns, D) uint8 hidden positions per distinct pattern, V (D,) float32 hiding values, I (n_donors,) pattern of each donor,
    W (n_donors,) float64 cumulative draw probabilities (None: uniform over the donors)"""
    N = np.isnan(R); don = N.any(1)
    if not don.any():
        return np.zeros((0, len(prep['mu'])), np.uint8), np.zeros(len(prep['mu']), np.float32), np.zeros(0, np.int64), None
    U, I = np.unique(N[don], axis=0, return_inverse=True)
    nraw = R.shape[1]; D = len(prep['mu']); ind = {j: nraw + k for k, j in enumerate(np.where(prep['miss'])[0])}
    P = np.zeros((len(U), D), np.uint8); V = np.zeros(D, np.float32); P[:, :nraw] = U
    V[:nraw] = (prep['med'] - prep['mu'][:nraw]) / prep['sd'][:nraw]
    for j, k in ind.items():
        P[:, k] = U[:, j]; V[k] = (1.0 - prep['mu'][k]) / prep['sd'][k]
    I = I.reshape(-1).astype(np.int64); W = None
    if power != 1.0:
        w = np.bincount(I).astype(np.float64)[I] ** (power - 1.0)
        W = np.cumsum(w / w.sum()); W[-1] = 1.0
    return P, V, I, W


def apply_prep(R, p):
    return ((_fill(R, p['med'], p['miss']) - p['mu']) / p['sd']).astype(np.float32)


# ---------------------------------------------------------------- PDz grid
def grid(pcfg):
    return dq.grid(pcfg['z_min'], pcfg['z_max'], pcfg['dz'])


def _bspline3(u):
    a = u.abs()
    return torch.where(a < 1, 2 / 3 - a ** 2 + a ** 3 / 2, torch.where(a < 2, (2 - a) ** 3 / 6, torch.zeros_like(a)))


def pdz_from_draws(zd, pcfg):
    """(B, S) float64 tensor of z draws -> (B, n_bins) float64 tensor, the mean of the B-spline kernels of the draws (in probability per
    bin; draws are clipped to z_min ... z_max, kernel mass outside the grid is dropped, rows renormalized)"""
    n = int(round((pcfg['z_max'] - pcfg['z_min']) / pcfg['dz'])) + 1; h = float(pcfg['kernel_bins'])
    t = (zd.clamp(pcfg['z_min'], pcfg['z_max']) - pcfg['z_min']) / pcfg['dz']; f = torch.floor(t)
    out = torch.zeros((len(zd), n), dtype=torch.float64, device=zd.device); r = int(math.ceil(2 * h)) + 1
    for m in range(-r, r + 1):
        c = f + m; w = _bspline3((c - t) / h) / h * ((c >= 0) & (c < n))
        out.scatter_add_(1, c.clamp(0, n - 1).long(), w)
    return out / out.sum(1, keepdim=True).clamp_min(1e-300)


# ---------------------------------------------------------------- calibration
def _cdf(p):
    C = np.zeros((len(p), p.shape[1] + 1)); np.cumsum(p, 1, out=C[:, 1:]); return C / np.maximum(C[:, -1:], 1e-300)


def _pit(C, z, ze):
    return pointest.interp_rows(np.asarray(z, np.float64).reshape(-1, 1), ze, C)[:, 0]     # = np.interp per object, bit for bit


def _logw(C, ze):
    """log10 of the 68 % half-width, (q84 - q16) / 2, with the quantiles interpolated linearly inside the bins: a continuous value, so that
    no object sits exactly on an equal-count bin edge (a width read off the grid takes discrete values that coincide with the edges, and
    rounding differences between machines then move objects across them)"""
    r = np.arange(len(C)); q = []
    for lv in (0.16, 0.84):
        j = np.clip((C < lv).sum(1), 1, C.shape[1] - 1); c0, c1 = C[r, j - 1], C[r, j]
        q.append(ze[j - 1] + np.clip((lv - c0) / np.maximum(c1 - c0, 1e-300), 0, 1) * (ze[j] - ze[j - 1]))
    return np.log10(0.5 * (q[1] - q[0]))


MAP_GRID = 4000                                                  # PIT grid of the calibration maps
FINISH_ROWS, FINISH_THREADS = 1000, 32                           # estimate_finish on the CPU: objects per block, threads


def _emap(v, w=None):
    """calibration map of a cell: the empirical CDF of its PIT values v, smoothed with a Gaussian of width max(0.002, 0.5 / sqrt(N))
    reflected at 0 and 1, on a grid of MAP_GRID bins -> (x, y) for np.interp.  The smoothing bounds the slope of the map: a raw empirical
    CDF has near-vertical steps where PIT values (nearly) coincide - e.g. galaxies far outside their PDz, whose PIT comes from the shared
    floor - and a CDF value that differs by float rounding (CPU / GPU) could land on either side of such a step."""
    v = np.clip(np.asarray(v, np.float64), 0.0, 1.0); n = MAP_GRID
    h = np.histogram(v, n, (0.0, 1.0), weights=w)[0].astype(np.float64)
    ne = len(v) if w is None else w.sum() ** 2 / max(np.sum(w * w), 1e-300)    # effective number of objects with weights
    sig = max(0.002, 0.5 / np.sqrt(max(ne, 1))) * n; r = int(np.ceil(4 * sig))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2); k /= k.sum()
    pad = min(r, n - 1)
    hp = np.concatenate([h[pad - 1::-1] if pad else h[:0], h, h[:n - pad - 1:-1] if pad else h[:0]])   # reflect at 0 and 1
    d = np.convolve(hp, k, mode='same')[pad:pad + n]
    y = np.concatenate([[0.0], np.cumsum(d)]); y /= y[-1]
    return np.linspace(0.0, 1.0, n + 1), y


def _apply_map(C, x, y):
    P = np.clip(np.diff(np.interp(C, x, y), axis=1), 0, None); return P / np.maximum(P.sum(1, keepdims=True), 1e-300)


def imag(X, cfg):
    """i magnitudes (input column features.imag_column) for the magnitude bins of the calibration"""
    return np.asarray(X, np.float64)[:, int(cfg['features'].get('imag_column', 12))]


def cal_weights(cfg, mag, z, log=print, wfile=None):
    """weights of the final calibration from calibration.weights_file (npz: iedges (ni + 1), zedges (nz + 1), w (ni, nz)) at the
    objects' (i magnitude, true z); objects outside the table or without i get 1; None when no file is set"""
    wf = wfile or cfg['calibration'].get('weights_file')
    if not wf:
        return None
    t = np.load(wf); ie, ze_, W = t['iedges'], t['zedges'], t['w']
    mag, z = np.asarray(mag, np.float64), np.asarray(z, np.float64)
    ii = np.searchsorted(ie, mag, side='right') - 1; jj = np.searchsorted(ze_, z, side='right') - 1
    ok = np.isfinite(mag) & (mag > -50) & (ii >= 0) & (ii < W.shape[0]) & (jj >= 0) & (jj < W.shape[1])
    w = np.ones(len(z)); w[ok] = W[ii[ok], jj[ok]]
    log(f'[DEmP2026] calibration weights from {wf}: {ok.mean():.3f} of the objects in the table, weights 5-50-95 % '
        + ' '.join(f'{x:.2f}' for x in np.percentile(w, [5, 50, 95])))
    return w


def save_cal_inputs(cfg, work_dir, p, z, mag, log=print):
    """calibration.save_inputs: the out-of-fold raw PDz, z and i of the final calibration -> work_dir/cal_inputs.npz (refit_calibration)"""
    if cfg['calibration'].get('save_inputs'):
        f = os.path.join(work_dir, 'cal_inputs.npz'); np.savez(f, p=np.asarray(p, np.float32), z=np.asarray(z, np.float64), mag=np.asarray(mag, np.float64))
        log(f'[DEmP2026] calibration inputs saved: {f}')


def refit_calibration(model, inputs, weights_file=None, log=print):
    """the final calibration of a trained model fitted again from its saved inputs (save_cal_inputs), with or without weights"""
    cfg = model['cfg']; t = np.load(inputs); p = t['p'].astype(np.float64)
    ccfg = dict(cfg['calibration'], zslice_min=10 ** 12) if cfg['student'].get('enabled') else cfg['calibration']
    wts = cal_weights(cfg, t['mag'], t['z'], log, weights_file) if weights_file else None     # None: unweighted, whatever the config says
    model['cal'] = fit_calibration(p, t['z'], ccfg, cfg['pdz'], t['mag'], wts)
    model['cfg'] = dict(cfg, calibration=dict(cfg['calibration'], weights_file=weights_file))
    return model


def _risk_kernel(zc):
    """risk kernel of BEST, width pointest.RISK_WIDTH (1 + z)"""
    return 1.0 - 1.0 / (1.0 + ((zc[:, None] - zc[None, :]) / ((1.0 + zc[:, None]) * pointest.RISK_WIDTH)) ** 2)


def _mag_cell(cal, mag):
    """equal-count magnitude bin of every object (missing magnitude -> the calibration sample's median)"""
    m = np.where(np.isfinite(mag) & (mag > -50), mag, cal['mag_fill'])
    return np.searchsorted(cal['medges'], m)


def _step1(C, b, cal, mag):
    """step-1 calibrated PDzs: map of the (width bin, magnitude bin) cell when calibration.mag_bins > 0 and the cell had enough objects,
    else of the width bin"""
    p1 = np.empty((len(C), C.shape[1] - 1))
    if cal.get('medges') is None or mag is None:
        for k in np.unique(b):
            p1[b == k] = _apply_map(C[b == k], *cal['m1'][k])
        return p1
    cell = b * (len(cal['medges']) + 1) + _mag_cell(cal, mag)
    for k in np.unique(cell):
        mp = cal['m1c'][k] or cal['m1'][k // (len(cal['medges']) + 1)]
        p1[cell == k] = _apply_map(C[cell == k], *mp)
    return p1


def fit_calibration(p, z, ccfg, pcfg, mag=None, wts=None):
    """calibration maps from raw PDzs p (N, n_bins) of the calibration part and their true z; calibration.mag_bins > 0 (with mag, the
    i magnitudes): step 1 per width bin x equal-count magnitude bin (cells with < min_cell objects: the width-bin map).  wts
    (calibration.weights_file): per-object weights of the maps (cell edges stay unweighted); None = unweighted"""
    W_ = (lambda m: None) if wts is None else (lambda m: np.asarray(wts, np.float64)[m])
    allm = np.ones(len(z), bool)
    zc, ze = grid(pcfg); nb, mc = int(ccfg['width_bins']), int(ccfg['min_cell'])
    C = _cdf(p); w = _logw(C, ze); u = _pit(C, z, ze)
    wed = np.quantile(w, np.arange(1, nb) / nb); b = np.searchsorted(wed, w)
    m1 = [_emap(u[b == k], W_(b == k)) if (b == k).sum() >= mc else _emap(u, W_(allm)) for k in range(nb)]
    cal = dict(wed=wed, m1=m1, medges=None)
    nm = int(ccfg.get('mag_bins', 0))
    if nm > 0 and mag is not None:
        ok = np.isfinite(mag) & (mag > -50); cal['mag_fill'] = float(np.median(mag[ok]))
        cal['medges'] = np.quantile(mag[ok], np.arange(1, nm) / nm)
        cell = b * nm + _mag_cell(cal, mag)
        cal['m1c'] = [_emap(u[cell == k], W_(cell == k)) if (cell == k).sum() >= mc else None for k in range(nb * nm)]
    p1 = _step1(C, b, cal, mag)
    best = zc[np.argmin(p @ _risk_kernel(zc), 1)]
    C1 = _cdf(p1); w1 = _logw(C1, ze); u1 = _pit(C1, z, ze)
    wed1 = np.quantile(w1, np.arange(1, nb) / nb); wb = np.searchsorted(wed1, w1)
    zs = np.asarray(ccfg['zslice_edges'], np.float64); sl = np.searchsorted(zs, best, side='right') - 1; sl[best >= zs[-1]] = -1
    m2 = {}
    for s in range(len(zs) - 1):
        ms = sl == s
        if ms.sum() < int(ccfg['zslice_min']):
            continue
        xs = _emap(u1[ms], W_(ms))
        m2[s] = [_emap(u1[ms & (wb == j)], W_(ms & (wb == j))) if (ms & (wb == j)).sum() >= int(ccfg['zslice_min']) else xs for j in range(nb)]
    return dict(cal, wed1=wed1, zs=zs, m2=m2)


def calibrate(p, cal, pcfg, mag=None, matmul=np.matmul):
    """calibrated PDzs (N, n_bins) float64 from raw PDzs p (matmul: the product of the risk; on GPUs on the GPU)"""
    zc, ze = grid(pcfg)
    C = _cdf(p); b = np.searchsorted(cal['wed'], _logw(C, ze))
    p1 = _step1(C, b, cal, mag)
    best = zc[np.argmin(matmul(p, _risk_kernel(zc)), 1)]
    C1 = _cdf(p1); wb = np.searchsorted(cal['wed1'], _logw(C1, ze))
    zs = cal['zs']; sl = np.searchsorted(zs, best, side='right') - 1; sl[best >= zs[-1]] = -1
    p2 = p1.copy()
    for s, maps in cal['m2'].items():
        for j in range(len(maps)):
            m = (sl == s) & (wb == j)
            if m.any():
                p2[m] = _apply_map(C1[m], *maps[j])
    return p2


# ---------------------------------------------------------------- training
def split(n, cfg):
    """'train' / 'val' / 'cal' row masks of the training set"""
    r = np.random.default_rng(int(cfg['data']['split_seed'])).random(n)
    fc, fv = float(cfg['calibration']['frac']), float(cfg['network']['val_frac'])
    return dict(cal=r < fc, val=(r >= fc) & (r < fc + fv), train=r >= fc + fv)


def folds(n, cfg, groups=None):
    """crossfit: (fold of every training row, validation mask); groups (data.group_column): rows of one group (e.g. several
    entries of the same object) share their fold and validation flag (hash of the group id; default None = random per row)"""
    if groups is not None:
        k = n_folds(cfg); g = np.asarray(groups, np.int64) ^ np.int64(int(cfg['data']['split_seed']))
        h = (g.view(np.uint64) * np.uint64(0xD6E8FEB86659FD93)) >> np.uint64(11)
        return fold_of_id(g, k), (h % np.uint64(1000000)).astype(np.float64) / 1e6 < float(cfg['network']['val_frac'])
    g = np.random.default_rng(int(cfg['data']['split_seed']))
    return g.integers(0, n_folds(cfg), n), g.random(n) < float(cfg['network']['val_frac'])


def n_folds(cfg):
    m = int(cfg['network'].get('nets_per_fold', 1)); k = int(cfg['network']['n_networks'])
    assert k % m == 0, 'n_networks must be a multiple of nets_per_fold'
    return k // m


def fold_of_id(ids, k):
    """fixed pseudo-random fold of a target id (64-bit multiplicative hash)"""
    h = (np.asarray(ids).astype(np.int64).view(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(33)
    return (h % np.uint64(k)).astype(np.int64)


def fold_use(fold, cfg):
    """(N, n_networks) bool: the networks of each object's fold"""
    m = int(cfg['network'].get('nets_per_fold', 1))
    return (np.arange(int(cfg['network']['n_networks']))[None, :] // m) == np.asarray(fold)[:, None]


def net_seeds(cfg):
    return [int(cfg['network']['seed']) + 1000 * k for k in range(int(cfg['network']['n_networks']))]


def _run_key(*parts):
    """sha1 of the inputs that determine a trained network (an existing file is reused only when its key matches)"""
    h = hashlib.sha1()
    for p in parts:
        h.update(p.tobytes() if isinstance(p, np.ndarray) else repr(p).encode()); h.update(b'|')
    return h.hexdigest()


def _train_worker(args):
    """one network (prep_file: npz with x, y of the whole training set; tr / va: its training / validation rows) -> its file
    v3_net<k>.pt (state, best epoch, validation history).  An existing file with the same key (seed, training and validation rows,
    responses, network settings, size of prep_file) is kept, so that a restarted run resumes; the state is passed through a file rather
    than the process pipe, which avoids running out of file descriptors with many networks."""
    prep_file, tr, va, net_cfg, seed, device, threads, log_file = args
    d = np.load(prep_file)
    nf = log_file[:-4] + '.pt'; key = _run_key(int(seed), np.asarray(tr, np.int64), np.asarray(va, np.int64), d['y'],
                                               sorted(net_cfg.items()), os.path.getsize(prep_file))
    if os.path.exists(nf):
        r = torch.load(nf, map_location='cpu', weights_only=False)
        if r.get('key') == key:
            return nf
    x, y = d['x'], d['y']
    aug = (d['aS'][tr], d['aM'], d['aK'][tr]) if 'aS' in d.files else None
    mask = None
    if 'mDP' in d.files:                                           # donor patterns
        mask = (float(d['mp']), dict(P=d['mDP'], V=d['mDV'], I=d['mDI'], **({'W': d['mDW']} if 'mDW' in d.files else {})))
    elif 'mP' in d.files:
        cut = np.cumsum(d['mN'])[:-1]
        mask = (float(d['mp']), list(zip(np.split(d['mP'], cut), np.split(d['mV'], cut))))
    with open(log_file, 'a') as f:
        log = lambda s: (f.write(s + '\n'), f.flush())
        st, ep, hist = stonet.train(x[tr], y[tr], x[va], y[va], net_cfg, seed, device, threads, log, aug, mask)
        log(f'[DEmP2026] seed {seed}: best epoch {ep}')
    torch.save(dict(key=key, state=st, best_epoch=ep, hist=hist), nf + '.tmp'); os.replace(nf + '.tmp', nf)
    return nf


_WORKER_LIMITS = []                                                  # threadpoolctl limits of a spawned worker (kept alive)


def _cpulist(txt):
    """'0-7,16-23' -> [0, ..., 7, 16, ..., 23]"""
    out = []
    for part in txt.strip().split(','):
        a, _, b = part.partition('-'); out += list(range(int(a), int(b or a) + 1))
    return out


def _gpu_node(device):
    """NUMA node of a CUDA / ROCm device (from its PCI address in sysfs; the torch device order is not the rocm-smi order); None if unknown"""
    pr = torch.cuda.get_device_properties(torch.device(device))
    a = f'{pr.pci_domain_id:04x}:{pr.pci_bus_id:02x}:{pr.pci_device_id:02x}.0'
    n = int(open(f'/sys/bus/pci/devices/{a}/numa_node').read())
    return n if n >= 0 else None


def _worker_setup(devices, g, threads):
    """spawned worker g of the devices: numpy's BLAS / OpenMP pools
    limited to threads (PyTorch: torch.set_num_threads in the workers) and the process pinned to its block of the cores of its GPU's NUMA
    node (the node's cores split into contiguous blocks over the used GPUs on that node).  Without it the CPU parts of the workers
    (calibration, quantiles) oversubscribe the cores at random and the slowest worker sets the step time.  Skipped silently where the
    information is missing (no threadpoolctl, no CUDA device, no sysfs NUMA entry); computations are unchanged apart from BLAS rounding."""
    try:
        from threadpoolctl import threadpool_limits
        _WORKER_LIMITS.append(threadpool_limits(limits=max(1, int(threads))))
    except Exception:
        pass
    try:
        if not all(str(d).startswith('cuda') for d in devices):
            return
        nodes = [_gpu_node(d) for d in devices]
        if nodes[g] is None:
            return
        cores = [c for c in _cpulist(open(f'/sys/devices/system/node/node{nodes[g]}/cpulist').read()) if c in os.sched_getaffinity(0)]
        mine = [i for i, n in enumerate(nodes) if n == nodes[g]]
        block = np.array_split(np.array(cores), len(mine))[mine.index(g)]
        if len(block):
            os.sched_setaffinity(0, set(int(c) for c in block))
    except Exception:
        pass


def _train_group(a):
    """the networks of one device, one after the other (each device runs one network at a time); a = (jobs, devices, g, threads)"""
    jobs, devices, g, threads = a; _worker_setup(devices, g, threads)
    return [_train_worker(j) for j in jobs]


def train_model(cfg, X, E, z, devices=('cpu',), work_dir='.', log=print, Xu=None, Eu=None, groups=None):
    """the DEmP2026 model: preprocessing, n_networks networks (in parallel processes, one per device, when several devices are given) and
    the calibration maps; with student.enabled also the students (see _train_students; Xu, Eu: unlabeled objects of the same fields).
    work_dir holds the intermediate files (a fresh directory per model is best; existing network files are reused only when their key
    matches); groups (data.group_column): group id of every row, rows of one group share their fold"""
    cfg = settings(cfg); n = len(z); seeds = net_seeds(cfg); cross = cfg['calibration']['mode'] == 'crossfit'
    if cross:
        fold, val = folds(n, cfg, groups); fit = np.ones(n, bool)
        if groups is not None:
            log(f"[DEmP2026] folds by group: {len(np.unique(groups)):,} groups for {n:,} rows")
        m = int(cfg['network'].get('nets_per_fold', 1))
        sets = [(np.where((fold != j // m) & ~val)[0], np.where((fold != j // m) & val)[0]) for j in range(len(seeds))]
        log(f"[DEmP2026] training set {n:,}: {n_folds(cfg)} folds x {m} networks (cross-fitting), per network {len(sets[0][0]):,} training / "
            f"{len(sets[0][1]):,} validation objects")
    else:
        rows = split(n, cfg); fit = rows['train'] | rows['val']
        sets = [(np.where(rows['train'])[0], np.where(rows['val'])[0])] * len(seeds)
        log(f"[DEmP2026] training set {n:,}: network {int(rows['train'].sum()):,} / validation {int(rows['val'].sum()):,} / "
            f"calibration {int(rows['cal'].sum()):,}")
    R = raw_inputs(X, E, cfg['features'])
    prep = fit_prep(R[fit]); ly = np.log1p(np.asarray(z, np.float64)); ym, ys = ly[fit].mean(), ly[fit].std(ddof=1)
    x = apply_prep(R, prep); y = ((ly - ym) / ys).astype(np.float32)
    log(f"[DEmP2026] {x.shape[1]} network inputs")
    os.makedirs(work_dir, exist_ok=True)
    pf = os.path.join(work_dir, 'v3_train_prep.npz'); ae = float(cfg['network'].get('aug_errors', 0.0))
    extra = {}
    if ae > 0:
        aS, aM, aK = aug_sources(X, E, prep, cfg['features'], ae); extra.update(aS=aS, aM=aM, aK=aK)
        log(f"[DEmP2026] noise augmentation: {aS.shape[1]} sources x {ae} x the measurement errors")
    mb = float(cfg['network'].get('mask_bands', 0.0))
    if mb > 0 and cfg['features'].get('mask_source', 'groups') == 'donors':
        fc_ = cfg['features']; P, V, I, W = donor_spec(R, prep, float(fc_.get('mask_donor_power', 1.0)))
        if not len(I):                                             # no incomplete training object: nothing to copy
            log('[DEmP2026] donor hiding: no incomplete training object - hiding off'); P = None
        else:
            extra.update(mp=mb, mDP=P, mDV=V, mDI=I)
        if P is not None and W is not None:                        # weighted donor draws (cumulative probabilities)
            extra.update(mDW=W); log(f"[DEmP2026] donor weights: pattern weight = count^{fc_.get('mask_donor_power', 1.0)}")
        if P is not None:
            log(f"[DEmP2026] band hiding (donors): {100 * mb:.0f} % of the objects per batch get the missing pattern of one of {len(I):,} "
                f"incomplete training objects ({len(P):,} distinct patterns)")
    elif mb > 0:
        ms = mask_spec(prep, cfg['features'])
        extra.update(mp=mb, mP=np.concatenate([m[0] for m in ms]), mV=np.concatenate([m[1] for m in ms]), mN=np.array([len(m[0]) for m in ms]))
        log(f"[DEmP2026] band hiding: {100 * mb:.0f} % of the objects per batch lose one of {len(ms)} bands")
    np.savez(pf, x=x, y=y, **extra)
    thr = int(cfg['compute']['threads'])
    jobs = [(pf, tr, va, cfg['network'], s, devices[k % len(devices)], max(1, thr // min(len(devices), len(seeds))),
             os.path.join(work_dir, f'v3_net{k}.log')) for k, (s, (tr, va)) in enumerate(zip(seeds, sets))]
    if len(devices) > 1 and len(seeds) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        nd = min(len(devices), len(seeds)); groups = [jobs[g::nd] for g in range(nd)]          # job k on device k % nd
        with ProcessPoolExecutor(nd, mp_context=mp.get_context('spawn')) as ex:
            out = list(ex.map(_train_group, [(groups[g], devices[:nd], g, jobs[0][6]) for g in range(nd)]))
        files = [None] * len(jobs)
        for g in range(nd):
            files[g::nd] = out[g]
    else:
        files = [_train_worker(j) for j in jobs]
    os.remove(pf)
    res = [torch.load(nf, map_location='cpu', weights_only=False) for nf in files]
    model = dict(version=_version(), cfg=cfg, prep=prep, y_mean=ym, y_std=ys, in_dim=x.shape[1], seeds=seeds,
                 floor=prior_floor(np.asarray(z, np.float64)[fit], cfg['pdz']),
                 states=[r['state'] for r in res], best_epochs=[r['best_epoch'] for r in res], val_hist=[r['hist'] for r in res])
    log(f"[DEmP2026] networks trained; best epochs {model['best_epochs']}")
    if cross:
        model['oof'] = dict(ids=None, fold=fold)
        ic = np.arange(n); use = fold_use(fold, cfg)
    else:
        ic = np.where(rows['cal'])[0]; use = None
    praw = raw_pdz(model, X[ic], E[ic], ic, devices[0], use=use)
    fin = not cfg['student'].get('enabled')                         # the teacher calibration is the final one
    zc_ = np.asarray(z, np.float64)[ic]; mc_ = imag(X[ic], cfg)
    model['cal'] = fit_calibration(praw, zc_, cfg['calibration'], cfg['pdz'], mc_, cal_weights(cfg, mc_, zc_, log) if fin else None)
    if fin:
        save_cal_inputs(cfg, work_dir, praw, zc_, mc_, log)
    log(f"[DEmP2026] calibration maps from {len(ic):,} {'out-of-fold' if cross else 'held-out'} objects")
    if cfg['student'].get('enabled'):
        assert cross, 'student.enabled needs calibration.mode crossfit'
        praw = _train_students(model, X, E, np.asarray(z, np.float64), fold, val, praw, Xu, Eu, devices, work_dir, log)
    if cfg['ood'].get('enabled') and not cross:
        log('[DEmP2026] ood skipped: it needs calibration.mode crossfit (no PHOTOZ_KNN_DIST / PHOTOZ_OOD)')
    elif cfg['ood'].get('enabled'):
        ood.fit(model, x, fold, praw, np.asarray(z, np.float64), imag(X, cfg), log, R)
    return model


# ---------------------------------------------------------------- students
def _std(model, q):
    """redshift quantiles -> the teacher's standardized response scale log(1 + z) (float32)"""
    return ((np.log1p(np.clip(q, 0.0, None)) - model['y_mean']) / model['y_std']).astype(np.float32)


def _unlab_worker(args):
    """teacher draws of the unlabeled objects of ufile (X, E) for fold k: the teacher networks of fold k only (they never saw fold k's
    labels) and the teacher calibration -> file"""
    model_file, ufile, k, device, threads, out = args
    if os.path.exists(out):
        return out
    if threads:
        torch.set_num_threads(int(threads))
    m = torch.load(model_file, map_location='cpu', weights_only=False); cfg = m['cfg']; pc = cfg['pdz']; ze = grid(pc)[1]
    u = np.load(ufile); X, E = u['X'], u['E']; mag = imag(X, cfg)
    nets = [stonet.build(m['in_dim'], cfg['network'], st, device) for st in m['states']]
    use = fold_use(np.full(len(X), k), cfg); D = np.empty((len(X), student.N_DRAWS), np.float32)
    mm = _gpu_matmul(device) if str(device).startswith('cuda') else np.matmul
    for s in range(0, len(X), 20000):
        r = np.arange(s, min(s + 20000, len(X)))
        p = calibrate(raw_pdz(m, X[r], E[r], r, device, nets, use[r]), m['cal'], pc, mag[r], mm)
        D[r] = _std(m, dq.quantiles(p, levels=student.DRAW_LEVELS, edges=ze))
    np.save(out + '.tmp.npy', D); os.replace(out + '.tmp.npy', out)
    return out


def _student_worker(args):
    """one student of fold k -> its file (state, best epoch, history); an existing file with the same key (seed, training and validation
    rows, student settings, sizes of the input files) is kept (resume)"""
    lab_file, ufile, dfile, tr, va, scfg, seed, ym, ys, device, threads, log_file = args
    nf = log_file[:-4] + '.pt'
    key = _run_key(int(seed), np.asarray(tr, np.int64), np.asarray(va, np.int64), sorted(scfg.items()), float(ym), float(ys),
                   [os.path.getsize(f) if f else None for f in (lab_file, ufile, dfile)])
    if os.path.exists(nf):
        r = torch.load(nf, map_location='cpu', weights_only=False)
        if r.get('key') == key:
            return nf
    L = np.load(lab_file); x = L['x'][tr]
    d, q = L['d'], L['q']
    d = np.asarray(d[tr]); qv = np.asarray(q[va]); lz = (0.5 * (q[tr, 14] + q[tr, 15])) * ys + ym
    if dfile is not None:
        du = np.load(dfile); x = np.vstack([x, np.load(ufile)['x']]); d = np.vstack([d, du])
        lz = np.concatenate([lz, (0.5 * (du[:, 31] + du[:, 32])) * ys + ym])
    w = student.nz_weights(lz, scfg['weight_cap'])
    with open(log_file, 'a') as f:
        log = lambda s_: (f.write(s_ + '\n'), f.flush())
        log(f'[DEmP2026] student seed {seed}: {len(tr):,} labeled + {len(x) - len(tr):,} unlabeled training objects, {len(va):,} validation')
        st, ep, hist = student.train(x, d, w, L['x'][va], qv, scfg, seed, device, threads, log)
        log(f'[DEmP2026] student seed {seed}: best epoch {ep}')
    torch.save(dict(key=key, state=st, best_epoch=ep, hist=hist), nf + '.tmp'); os.replace(nf + '.tmp', nf)
    return nf


def _run_jobs(fn, jobs, devices, threads=1):
    """jobs (each with its device) in one process per device, one after the other on each device (spawned processes; threads per process:
    _worker_setup)"""
    nd = min(len(devices), len(jobs))
    if nd <= 1:
        return [fn(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    groups = [jobs[g::nd] for g in range(nd)]
    with ProcessPoolExecutor(nd, mp_context=mp.get_context('spawn')) as ex:
        out = list(ex.map(_job_group, [(fn, groups[g], devices[:nd], g, threads) for g in range(nd)]))
    files = [None] * len(jobs)
    for g in range(nd):
        files[g::nd] = out[g]
    return files


def _job_group(a):
    fn, jobs, devices, g, threads = a; _worker_setup(devices, g, threads)
    return [fn(j) for j in jobs]


def _train_students(model, X, E, z, fold, val, praw, Xu, Eu, devices, work_dir, log):
    """per fold k, student.per_fold students trained on the labeled objects outside fold k (teacher draws = their
    calibrated out-of-fold teacher PDz) + the unlabeled objects (teacher draws from the networks of fold k); then the calibration of the
    students' out-of-fold PDz (all training objects), without the z-slice step -> model students, student_cal ... (model['cal'] becomes
    the students' calibration, the teacher's is kept as teacher_cal).  The out-of-fold teacher PDz of a labeled object comes from the
    other folds' teacher networks, which trained on fold k's labels, so the students' out-of-fold PDz of the training objects is
    somewhat better than that of objects outside the training set."""
    cfg = model['cfg']; sc = cfg['student']; pc = cfg['pdz']; ze = grid(pc)[1]; K = n_folds(cfg); m = int(sc['per_fold'])
    thr = int(cfg['compute']['threads']); tpd = max(1, thr // min(len(devices), K * m)); mag = imag(X, cfg)
    D = np.empty((len(z), student.N_DRAWS), np.float32); Q = np.empty((len(z), dq.NQ), np.float32)
    for s in range(0, len(z), 20000):
        pcal = calibrate(praw[s:s + 20000], model['cal'], pc, mag[s:s + 20000])
        D[s:s + 20000] = _std(model, dq.quantiles(pcal, levels=student.DRAW_LEVELS, edges=ze)); Q[s:s + 20000] = _std(model, dq.quantiles(pcal, edges=ze))
    lab_file = os.path.join(work_dir, 'v3_student_lab.npz')
    np.savez(lab_file, x=apply_prep(raw_inputs(X, E, cfg['features']), model['prep']).astype(np.float32), d=D, q=Q); del D, Q
    ufile, dfiles = None, [None] * K
    if Xu is not None and len(Xu):
        ufile = os.path.join(work_dir, 'v3_student_unlab.npz'); mf = os.path.join(work_dir, 'v3_teacher_tmp.pt')
        np.savez(ufile, X=np.asarray(Xu, np.float64), E=np.asarray(Eu, np.float64),
                 x=apply_prep(raw_inputs(Xu, Eu, cfg['features']), model['prep']).astype(np.float32))
        torch.save(model, mf); t0 = time.time()
        dfiles = _run_jobs(_unlab_worker, [(mf, ufile, k, devices[k % len(devices)], tpd, os.path.join(work_dir, f'v3_unlab_f{k}.npy'))
                                           for k in range(K)], devices, tpd)
        os.remove(mf); log(f'[DEmP2026] teacher PDz of {len(Xu):,} unlabeled objects for {K} folds ({time.time() - t0:.0f} s)')
    jobs = []
    for k in range(K):
        tr, va = np.where((fold != k) & ~val)[0], np.where((fold != k) & val)[0]
        for j in range(m):
            jobs.append((lab_file, ufile, dfiles[k], tr, va, sc, int(sc['seed']) + 100 * k + j, model['y_mean'], model['y_std'],
                         devices[len(jobs) % len(devices)], tpd, os.path.join(work_dir, f'v3_student_f{k}_s{j}.log')))
    t0 = time.time(); res = [torch.load(f, map_location='cpu', weights_only=False) for f in _run_jobs(_student_worker, jobs, devices, tpd)]
    model['students'] = [r['state'] for r in res]; model['student_best_epochs'] = [r['best_epoch'] for r in res]
    log(f"[DEmP2026] {len(res)} students trained ({time.time() - t0:.0f} s); best epochs {model['student_best_epochs']}")
    model['teacher_cal'] = model['cal']
    nets = build_nets(model, devices[0]); p = np.empty((len(z), grid(pc)[0].size))
    for s in range(0, len(z), 20000):
        p[s:s + 20000] = student_pdz(model, X[s:s + 20000], E[s:s + 20000], fold[s:s + 20000], nets, devices[0])
    ccfg = dict(cfg['calibration'], zslice_min=10 ** 12)              # no z-slice step for the students
    model['cal'] = fit_calibration(p, z, ccfg, pc, mag, cal_weights(cfg, mag, z, log))
    save_cal_inputs(cfg, work_dir, p, z, mag, log)
    log(f'[DEmP2026] student calibration from {len(z):,} out-of-fold objects (no z-slice step)')
    for f_ in [lab_file, ufile] + [d_ for d_ in dfiles if d_]:
        if f_ and os.path.exists(f_):
            os.remove(f_)
    return p


def build_nets(model, device='cpu'):
    """the networks estimation runs: the students or the teacher's engression networks"""
    if 'students' in model:
        return [student.build(model['in_dim'], model['cfg']['student'], st, device) for st in model['students']]
    return [stonet.build(model['in_dim'], model['cfg']['network'], st, device) for st in model['states']]


def object_folds(model, ids):
    """cross-fitting fold of every target: training objects their own fold, others the hash fold of their id (None: no folds)"""
    o = model.get('oof')
    if o is None or ids is None:
        return None, 0
    ids = np.asarray(ids, np.int64); f = fold_of_id(ids, n_folds(model['cfg']))
    if o['ids'] is None:
        return f, 0
    srt = np.argsort(o['ids']); pos = np.searchsorted(o['ids'], ids, sorter=srt)
    pos = srt[np.clip(pos, 0, len(srt) - 1)]; hit = o['ids'][pos] == ids
    f[hit] = o['fold'][pos[hit]]
    return f, int(hit.sum())


def student_pdz(model, X, E, f, nets, device='cpu'):
    """(N, n_bins) float64 student PDzs: the quantiles averaged over the students of each object's fold f (None: all students), as a PDz
    on the grid (monotone PCHIP CDF through the 30 quantiles and the two end knots, demp.quantiles) + the floor"""
    cfg = model['cfg']; pc = cfg['pdz']; ze = grid(pc)[1]; m = int(cfg['student']['per_fold']); e = float(pc['floor'])
    x = apply_prep(raw_inputs(X, E, cfg['features']), model['prep']).astype(np.float32); q = np.empty((len(x), dq.NQ))
    groups = [(None, np.arange(len(x)))] if f is None else [(k, np.where(f == k)[0]) for k in np.unique(f)]
    for k, r in groups:
        q[r] = student.quantiles(nets if k is None else nets[int(k) * m:(int(k) + 1) * m], x[r], device)
    q = q * model['y_std'] + model['y_mean']
    kx, ky = dq.knots_q(np.expm1(q), float(ze[0]), float(ze[-1]))
    return (1.0 - e) * dq.decode_knots(kx, ky, ze)[0] + e * model['floor'][None, :]


def set_train_ids(model, ids):
    """crossfit: the ids of the training rows (targets with these ids get their out-of-fold PDz)"""
    if 'oof' in model:
        model['oof']['ids'] = np.asarray(ids, np.int64)


def oof_use(model, ids):
    """((N, n_networks) bool: the networks used for each target (None = all for all), number of training objects among the targets)"""
    o = model.get('oof')
    if o is None or o['ids'] is None or ids is None:
        return None, 0
    ids = np.asarray(ids, np.int64); srt = np.argsort(o['ids']); pos = np.searchsorted(o['ids'], ids, sorter=srt)
    pos = srt[np.clip(pos, 0, len(srt) - 1)]; hit = o['ids'][pos] == ids
    cfg = model['cfg']
    if cfg['calibration'].get('target_nets', 'all') == 'fold':
        f = fold_of_id(ids, n_folds(cfg)); f[hit] = o['fold'][pos[hit]]
        return fold_use(f, cfg), int(hit.sum())
    use = np.ones((len(ids), len(model['seeds'])), bool)
    use[hit] = fold_use(o['fold'][pos[hit]], cfg)
    return use, int(hit.sum())


def _version():
    import demp
    return dict(version=demp.__version__, commit=demp.git_commit())


# ---------------------------------------------------------------- estimation
def raw_pdz(model, X, E, obj, device='cpu', nets=None, use=None):
    """(N, n_bins) float64 raw ensemble PDzs of the objects with global indices obj (the keys of their draws); use (N, n_networks) bool:
    the networks averaged for each object (None: all)"""
    cfg = model['cfg']; pc = cfg['pdz']
    bs = int(cfg['compute'].get('gpu_batch', DEFAULTS['compute']['gpu_batch']) if str(device).startswith('cuda') else cfg['compute']['batch'])
    x = apply_prep(raw_inputs(X, E, cfg['features']), model['prep']); obj = np.asarray(obj, np.int64)
    nets = nets or [stonet.build(model['in_dim'], cfg['network'], st, device) for st in model['states']]
    out = np.zeros((len(x), grid(pc)[0].size))
    use = np.ones((len(x), len(nets)), bool) if use is None else use
    for k, (net, seed) in enumerate(zip(nets, model['seeds'])):
        rk = np.where(use[:, k])[0]
        for s in range(0, len(rk), bs):
            r = rk[s:s + bs]
            d = stonet.sample(net, x[r], obj[r], int(pc['n_draws']), seed, device)
            zd = torch.expm1(d * model['y_std'] + model['y_mean'])
            out[r] += pdz_from_draws(zd, pc).cpu().numpy()
    e = float(pc['floor'])
    return (1.0 - e) * out / use.sum(1, keepdims=True) + e * model['floor'][None, :]


def estimate(model, X, E, start, device='cpu', nets=None, ids=None):
    """block of objects at global rows start ... (ids: crossfit out-of-fold PDzs for training objects) -> dict(raw, cal: PDzs float32;
    q30: uint16 codes; point: catalog arrays; n_oof: number of out-of-fold objects)"""
    return estimate_finish(model, X, start, *estimate_raw(model, X, E, start, device, nets, ids), device=device)


def estimate_raw(model, X, E, start, device='cpu', nets=None, ids=None):
    """network part of estimate (on the device) -> (raw PDzs, n_oof, kNN distance r / None (ood))"""
    if 'students' in model:                                          # the students of each object's fold
        f, nhit = object_folds(model, ids)
        return student_pdz(model, X, E, f, nets or build_nets(model, device), device), nhit, _ood_r(model, X, E, ids)
    use, nhit = oof_use(model, ids); obj = np.arange(start, start + len(X))
    return raw_pdz(model, X, E, obj, device, nets, use), nhit, _ood_r(model, X, E, ids)


def _ood_r(model, X, E, ids):
    """ood: kNN distance of the objects in units of the training OOF median, against the training objects outside their fold; with the
    effective distance (N, 2): r (broadening), r_e (catalog)"""
    if 'ood' not in model:
        return None
    R = raw_inputs(X, E, model['cfg']['features']); S = ood.inputs(model, apply_prep(R, model['prep']).astype(np.float64))
    f = object_folds(model, ids)[0] if ids is not None else None
    r = ood.distances(model, S, f) / model['ood']['dmed']
    if 'eff' not in model['ood']:
        return r
    return np.column_stack([r, ood.effective(model, S, ood.missing(model, R), f)])


def estimate_finish(model, X, start, p, nhit, r=None, device='cpu'):
    """CPU part of estimate (calibration, Q30, point estimates) from the raw PDzs p; the runner overlaps it with the networks of the next
    block on GPUs.  On GPUs the two risk products of BEST (N x n_bins x n_bins, float64) run on the GPU (the largest CPU cost when few
    CPU cores serve several GPUs; float64 either way).  On the CPU in blocks of FINISH_ROWS objects on up to
    FINISH_THREADS threads: every object on its own except the BLAS products (zmean, the risk of
    BEST), whose float64 rounding depends on the number of rows (~1e-15, as for any chunk size; invisible in the float32 / Q30
    outputs)."""
    if str(device).startswith('cuda') or len(X) <= FINISH_ROWS:
        out = _finish_block(model, X, start, p, r, device)
    else:
        def block(s):
            return _finish_block(model, X[s:s + FINISH_ROWS], start + s, p[s:s + FINISH_ROWS],
                                 None if r is None else r[s:s + FINISH_ROWS], device, 1)
        with ThreadPoolExecutor(max(1, min(FINISH_THREADS, torch.get_num_threads()))) as ex:
            outs = list(ex.map(block, range(0, len(X), FINISH_ROWS)))
        out = {k: np.concatenate([o[k] for o in outs]) for k in ('raw', 'cal', 'q30')}
        out['point'] = {k: np.concatenate([o['point'][k] for o in outs]) for k in outs[0]['point']}
    out['n_oof'] = nhit
    return out


def _finish_block(model, X, start, p, r, device, ood_threads=None):
    cfg = model['cfg']; pc = cfg['pdz']; zc, ze = grid(pc)
    mm = _gpu_matmul(device) if str(device).startswith('cuda') else np.matmul
    pcal = calibrate(p, model['cal'], pc, imag(X, cfg), mm)
    pt = pointest.reduce_chunk(pcal, ze.astype(float), zc.astype(float), mm)
    if r is not None:                                                # ood: broadened PDz; the location estimates stay those of pcal
        pcal, sp = ood.apply(model, pcal, r[:, 0] if r.ndim == 2 else r, pt, ood_threads); pt.update(sp)
        pt['knn_r'], pt['ood'] = ood.flags(model, r)
    u = _hash_uniform(int(cfg['compute']['seed']), np.arange(start, start + len(X)))    # MC draw keyed by the global row (any chunking)
    pt['zmc'] = pointest.interp_rows(u.reshape(-1, 1), _cdf(pcal), ze)[:, 0]
    return dict(raw=p.astype(np.float32), cal=pcal.astype(np.float32), q30=dq.encode(pcal, edges=ze), point=pt)


def _gpu_matmul(device):
    def mm(a, b):
        return (torch.as_tensor(np.ascontiguousarray(a), device=device) @ torch.as_tensor(np.ascontiguousarray(b), device=device)).cpu().numpy()
    return mm


def _hash_uniform(seed, rows):
    """uniforms in (0, 1) from (seed, global row): the same on any machine and for any chunking"""
    with np.errstate(over='ignore'):                                 # 64-bit wraparound is intended
        h = (np.asarray(rows, np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)) * np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(31); h *= np.uint64(0x94D049BB133111EB); h ^= h >> np.uint64(29)
    return ((h >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0 ** 53


class ClassifierSettings:
    """the settings demp.classifiers.TypeClassifier reads, from a DEmP2026 config (file entries resolved with pth against the config
    directory; models_file default <kind>_classifier.joblib there)"""

    def __init__(self, cfg, pth, train_files):
        d = cfg.get('data') or {}
        self.cfg = {'data': dict({k: d.get(k, v) for k, v in DATA_COLUMNS.items()}, train_files=train_files, group_column=d.get('group_column'))}
        for kind in ('star', 'qso'):
            c = dict(cfg.get(f'{kind}_classifier') or {})
            c['models_file'] = pth(c.get('models_file') or f'{kind}_classifier.joblib')
            for k in ('star_files', 'catalog_files'):
                if c.get(k):
                    c[k] = [pth(x) for x in c[k]]
            if c.get('mag_prior'):
                c['mag_prior'] = dict(c['mag_prior'], file=pth(c['mag_prior']['file']))
            self.cfg[f'{kind}_classifier'] = c
        self.NT = int(cfg['features']['n_mag']); self.imag_col = int(cfg['features'].get('imag_column', 12))


# header keywords of every DEmP2026 catalog: all point estimates, intervals (ERR68 / ERR95) and the MC draw come from the calibrated PDz
CAT_HEADER = {'PDZSRC': ('CALIBRATED', 'PDz the point estimates derive from'),
              'ERRSRC': ('CALIBRATED', 'ERR68 / ERR95 from the PIT-calibrated PDzs'),
              'MCSRC': ('CALIBRATED', 'PDz of the MC draw')}


def save(model, path):
    torch.save(model, path)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)
