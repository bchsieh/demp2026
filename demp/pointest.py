"""Point estimates of PDzs: MEAN, MODE, MEDIAN, BEST (Mineo risk estimator, RISK_WIDTH (1 + z)), CONF (+- CONF_HALFWIDTH (1 + z)),
RISK and STD of each of these four, and the 68 / 95 % interval bounds; the catalog table (catalog_hdu)."""
import numpy as np
from astropy.io import fits

RISK_WIDTH = 0.15                                        # BEST risk kernel width, times (1 + z)
CONF_HALFWIDTH = 0.03                                    # CONF half-width, times (1 + z)

RED_KEYS = ['zmean', 'zmode', 'zmed', 'zbest', 'zmc',
            'zconf_mean', 'zconf_mode', 'zconf_med', 'zconf_best',
            'zrisk_mean', 'zrisk_mode', 'zrisk_med', 'zrisk_best',
            'sig_zmean', 'sig_zmode', 'sig_zmed', 'sig_zbest',
            'sig68_lo', 'sig68_hi', 'sig95_lo', 'sig95_hi']

COLUMNS = [('PHOTOZ_MEAN', 'zmean'), ('PHOTOZ_MODE', 'zmode'), ('PHOTOZ_MEDIAN', 'zmed'), ('PHOTOZ_BEST', 'zbest'), ('PHOTOZ_MC', 'zmc'),
           ('PHOTOZ_CONF_MEAN', 'zconf_mean'), ('PHOTOZ_CONF_MODE', 'zconf_mode'), ('PHOTOZ_CONF_MEDIAN', 'zconf_med'),
           ('PHOTOZ_CONF_BEST', 'zconf_best'), ('PHOTOZ_RISK_MEAN', 'zrisk_mean'), ('PHOTOZ_RISK_MODE', 'zrisk_mode'),
           ('PHOTOZ_RISK_MEDIAN', 'zrisk_med'), ('PHOTOZ_RISK_BEST', 'zrisk_best'), ('PHOTOZ_STD_MEAN', 'sig_zmean'),
           ('PHOTOZ_STD_MODE', 'sig_zmode'), ('PHOTOZ_STD_MEDIAN', 'sig_zmed'), ('PHOTOZ_STD_BEST', 'sig_zbest'),
           ('PHOTOZ_ERR68_MIN', 'sig68_lo'), ('PHOTOZ_ERR68_MAX', 'sig68_hi'), ('PHOTOZ_ERR95_MIN', 'sig95_lo'), ('PHOTOZ_ERR95_MAX', 'sig95_hi')]


def reduce_chunk(pdf, cdf_z, bin, matmul=np.dot):
    """All point estimates of a chunk of normalized PDzs (nobj, nbin); cdf_z = bin edges, bin = centers.  The zmc entry here is a draw
    with numpy's global random generator (not seeded); demp.core replaces it by the MC draw keyed by the object's global row
    (core._hash_uniform), so it never reaches an output.  matmul: the matrix product of the risk (on GPUs: on the GPU).
    Interpolation vectorized over the objects (interp_rows, bit for bit the per-object np.interp).  BEST and MODE are
    refined off their grids: the vertex of the parabola through the grid extremum
    and its two neighbors (refine); RISK / CONF / STD of BEST and MODE are taken at the refined values."""
    nobj, nbin = pdf.shape
    cdf = np.empty((nobj, nbin + 1), dtype=float)
    cdf[:, 0] = 0.0
    np.cumsum(pdf, axis=1, out=cdf[:, 1:])
    cdf /= cdf[:, -1].reshape(nobj, 1)

    p_sig = RISK_WIDTH
    ztrue = bin.reshape(nbin, 1)
    nzguess = 1 + int(np.ceil((bin[-1] - bin[0]) / 0.01 - 1e-2))
    zguess = (np.arange(nzguess, dtype=float) / (nzguess - 1) * (bin[-1] - bin[0]) + bin[0])
    x = np.square((ztrue - zguess.reshape(1, nzguess)) / ((1.0 + ztrue) * p_sig))
    Kernel = 1.0 / (1.0 + x)
    risk = matmul(pdf, 1.0 - Kernel)
    zbest = refine(risk, np.argmin(risk, axis=1), zguess)
    zmean = np.dot(pdf, bin)
    zmode = refine(pdf, np.argmax(pdf, axis=1), bin)

    cdf_at_sigmas = np.array([0.025, 0.16, 0.5, 0.84, 0.975], dtype=float)
    errbounds = interp_rows(np.broadcast_to(cdf_at_sigmas, (nobj, len(cdf_at_sigmas))), cdf, cdf_z)
    zmed = errbounds[:, 2]
    sig68_lo, sig68_hi, sig95_lo, sig95_hi = errbounds[:, 1], errbounds[:, 3], errbounds[:, 0], errbounds[:, 4]

    r = np.random.random(size=nobj)
    zmc = interp_rows(r.reshape(nobj, 1), cdf, cdf_z)[:, 0]

    w = CONF_HALFWIDTH
    means = [zmean, zmed, zmode, zbest]
    lu = np.empty((nobj, 2 * len(means)), dtype=float)
    for j, the_mean in enumerate(means):
        width = w * (1.0 + the_mean)
        lu[:, 2 * j + 0] = the_mean - width
        lu[:, 2 * j + 1] = the_mean + width
    lu = interp_rows(lu, cdf_z, cdf)
    zconf_mean, zconf_med, zconf_mode, zconf_best = lu[:, 1] - lu[:, 0], lu[:, 3] - lu[:, 2], lu[:, 5] - lu[:, 4], lu[:, 7] - lu[:, 6]

    def _interp_row(vals, zg, rk):
        return interp_rows(vals.reshape(nobj, 1), zg, rk)[:, 0]
    zrisk_mean = _interp_row(zmean, zguess, risk)
    zrisk_med = _interp_row(zmed, zguess, risk)
    zrisk_mode = _interp_row(zmode, zguess, risk)
    zrisk_best = _interp_row(zbest, zguess, risk)

    z = bin.reshape(1, nbin)
    sig_zmean = np.sqrt(np.sum(np.square(z - zmean.reshape(nobj, 1)) * pdf, axis=1))
    sig_zmed = np.sqrt(np.sum(np.square(z - zmed.reshape(nobj, 1)) * pdf, axis=1))
    sig_zmode = np.sqrt(np.sum(np.square(z - zmode.reshape(nobj, 1)) * pdf, axis=1))
    sig_zbest = np.sqrt(np.sum(np.square(z - zbest.reshape(nobj, 1)) * pdf, axis=1))

    return dict(zmean=zmean, zmode=zmode, zmed=zmed, zbest=zbest, zmc=zmc,
                zconf_mean=zconf_mean, zconf_mode=zconf_mode, zconf_med=zconf_med, zconf_best=zconf_best,
                zrisk_mean=zrisk_mean, zrisk_mode=zrisk_mode, zrisk_med=zrisk_med, zrisk_best=zrisk_best,
                sig_zmean=sig_zmean, sig_zmode=sig_zmode, sig_zmed=sig_zmed, sig_zbest=sig_zbest,
                sig68_lo=sig68_lo, sig68_hi=sig68_hi, sig95_lo=sig95_lo, sig95_hi=sig95_hi)


def refine(v, i, x):
    """the extremum at index i of each row of v (nobj, n), sampled on the equally spaced grid x, refined to the vertex of the parabola
    through i - 1, i, i + 1 (within half a step of x[i]); an extremum at a grid end keeps the grid value"""
    n = v.shape[1]; r = np.arange(len(v)); ic = np.clip(i, 1, n - 2)
    y0, y1, y2 = v[r, ic - 1], v[r, ic], v[r, ic + 1]; d = y0 - 2.0 * y1 + y2
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.clip(np.nan_to_num(np.where(d != 0, 0.5 * (y0 - y2) / d, 0.0)), -0.5, 0.5)
    return np.where((i > 0) & (i < n - 1), x[ic] + t * 0.5 * (x[ic + 1] - x[ic - 1]), x[i])


def catalog_hdu(out, ids):
    """FITS table (ID + the PHOTOZ_* columns, float32) from the arrays of RED_KEYS (+ OOD_COLUMNS when present)."""
    try:
        id_array = ids.astype(np.int64); id_fmt = 'K'
    except (ValueError, TypeError):
        id_array = np.array([str(v) for v in ids]); id_fmt = f'{max(len(s) for s in id_array)}A'
    cols = [fits.Column(name="ID", format=id_fmt, array=id_array)]
    cols += [fits.Column(name=n, format="E", array=out[k]) for n, k in COLUMNS]
    cols += [fits.Column(name=n, format=f, array=np.asarray(out[k]).astype(np.float32 if f == 'E' else np.int16)) for n, k, f in OOD_COLUMNS if k in out]
    return fits.BinTableHDU.from_columns(fits.ColDefs(cols))


OOD_COLUMNS = [('PHOTOZ_KNN_DIST', 'knn_r', 'E'), ('PHOTOZ_OOD', 'ood', 'I')]     # demp.ood, only when the model has the ood block


def interp_rows(x, xp, fp):
    """np.interp(x[i], xp[i], fp[i]) for every row i at once, bit for bit (the same bin search and arithmetic as numpy's C code): x (N,
    m); xp, fp (N, n) or one row (n,) shared by all objects; xp non-decreasing; left / right = fp at the ends"""
    x = np.asarray(x, np.float64); xp = np.asarray(xp, np.float64); fp = np.asarray(fp, np.float64)
    N = len(x); n = xp.shape[-1]; r = np.arange(N)[:, None]
    if xp.ndim == 1:
        j = np.searchsorted(xp, x, side='right') - 1
    else:
        j = np.stack([(xp <= x[:, [c]]).sum(1) for c in range(x.shape[1])], 1) - 1
    jc = np.clip(j, 0, n - 2)
    x0, x1 = (xp[jc], xp[jc + 1]) if xp.ndim == 1 else (xp[r, jc], xp[r, jc + 1])
    y0, y1 = (fp[jc], fp[jc + 1]) if fp.ndim == 1 else (fp[r, jc], fp[r, jc + 1])
    with np.errstate(divide='ignore', invalid='ignore'):
        slope = (y1 - y0) / (x1 - x0); out = slope * (x - x0) + y0
        bad = np.isnan(out)
        if bad.any():                                                # numpy: retry from the right end, then the flat value
            out[bad] = (slope * (x - x1) + y1)[bad]; flat = bad & np.isnan(out) & (y0 == y1); out[flat] = y0[flat]
    out = np.where(x0 == x, y0, out)
    lo, hi = (xp[0], xp[-1]) if xp.ndim == 1 else (xp[:, :1], xp[:, -1:])
    flo, fhi = (fp[0], fp[-1]) if fp.ndim == 1 else (fp[:, :1], fp[:, -1:])
    out = np.where(j >= n - 1, fhi, out)
    return np.where(x > hi, fhi, np.where(x < lo, flo, out))


def spread_at(pdf, cdf_z, bin, loc):
    """CONF / RISK / STD of the PDzs pdf (nobj, nbin) around given location estimates loc (dict with zmean, zmode, zmed, zbest), and the
    68 / 95 % interval bounds of pdf, as reduce_chunk (demp.ood: broadened PDz, locations of the calibrated PDz); RISK is evaluated at the
    locations directly (reduce_chunk interpolates it on the 0.01 guess grid of BEST).  Interpolation
    vectorized over the objects (interp_rows), bit for bit the per-object np.interp"""
    nobj, nbin = pdf.shape
    cdf = np.empty((nobj, nbin + 1)); cdf[:, 0] = 0.0; np.cumsum(pdf, axis=1, out=cdf[:, 1:]); cdf /= cdf[:, -1].reshape(nobj, 1)
    lv = np.array([0.025, 0.16, 0.84, 0.975])
    eb = interp_rows(np.broadcast_to(lv, (nobj, 4)), cdf, cdf_z)
    out = dict(sig95_lo=eb[:, 0], sig68_lo=eb[:, 1], sig68_hi=eb[:, 2], sig95_hi=eb[:, 3])
    z = bin.reshape(1, nbin)
    for k, n in (('zmean', 'mean'), ('zmode', 'mode'), ('zmed', 'med'), ('zbest', 'best')):
        m = np.asarray(loc[k], float).reshape(nobj, 1); width = CONF_HALFWIDTH * (1.0 + m)
        lh = interp_rows(np.hstack([m - width, m + width]), cdf_z, cdf)
        out[f'zconf_{n}'] = lh[:, 1] - lh[:, 0]
        out[f'zrisk_{n}'] = np.sum(pdf * (1.0 - 1.0 / (1.0 + np.square((z - m) / ((1.0 + z) * RISK_WIDTH)))), axis=1)
        out[f'sig_z{n}'] = np.sqrt(np.sum(np.square(z - m) * pdf, axis=1))
    return out
