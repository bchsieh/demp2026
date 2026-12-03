"""DEmP2026 input columns from the Rubin Object table (LSST6_v1, the 77-column layout below; the default of demp.core.DEFAULTS).

Fluxes are nJy (AB zero point 31.4); magnitudes are corrected for Milky Way extinction A_b = R_b * ebv (Object.ebv, SFD98).
Missing values = -99; magnitudes outside 5-40 and differences between flux types beyond 10 mag -> -99 (failed fits).
Non-detections (flux <= 0 with a valid error): the magnitude is the 1-sigma limit, 31.4 - 2.5 log10(flux error in nJy) - A_b, and the
error column holds 2.5 log10(flux error in nJy) instead of a magnitude error - a large value that marks the limit (the networks get
log10 of it, as for every error column of features.err_columns, when it lies between 0 and 10).

Columns:
   0-5   GAaP 1.0" magnitudes u g r i z y
   6-10  GAaP 1.0" colors u-g g-r r-i i-z z-y
   11    log10 sqrt(R2) PSF-corrected adaptive-moment size, i band (pixel); R2 = ((Ixx-Pxx) + (Iyy-Pyy)) / 2, floored at 1e-2
   12    total i magnitude (cModel)                                   -> features.imag_column 12
   13    psf - cModel concentration, i band
   14    fracDev, i band (i_cModel_fracDev)
   15    PSF-corrected ellipticity |e|, i band
  16-20  GAaP PSF-aperture colors         21-25 GAaP 0.7" colors       26-30 cModel colors         31-35 PSF-flux colors
  36-40  Sersic (multiband fit) colors    41-45 PSF-corrected sizes u g r z y
  46-51  cModel - GAaP 1.0" magnitude per band                         52-57 Kron - GAaP 1.0" magnitude per band
  58-63  log10 PSF size per band (seeing, pixel)                       64-68 cModel exp colors     69-73 cModel dev colors
  74     Sersic index   75 log10 Sersic r_eff major (arcsec)   76 Sersic axis ratio minor / major
Error columns: magnitudes and colors (0-10) and the cModel i magnitude / concentration (12, 13); -99 elsewhere.

Usage: read the Object-table columns columns() of a tract (e.g. a parquet file), then mag, err = build(table)."""
import numpy as np

LAYOUT = 'LSST6_v1'
BANDS = 'ugrizy'
ZERO_POINT = 31.4
MISSING = -99.0
R2_FLOOR = 1e-2
LN10 = np.log(10.0)
MAG_RANGE = (5.0, 40.0)    # magnitudes outside -> missing
DIFF_MAX = 10.0           # |mag(f1) - mag(f2)| above -> missing
# A_b / E(B-V) for the LSST filters (rubin_sim.phot_utils.DustValues, R_V 3.1): CCM89, flat f_nu, lsst/throughputs baseline
# total_*.dat (v1.9).  For the SFD98 ebv of the Object table; overridable by build(r_ext=...).
R_EXT = dict(u=4.757, g=3.661, r=2.701, i=2.054, z=1.590, y=1.308)
N_FEATURES, N_EXTRA = 16, 61
BAND_COLUMNS, IMAG_COLUMN = 11, 12
I = BANDS.index('i')


def columns():
    """Object-table columns read by build()."""
    c = ['objectId', 'coord_ra', 'coord_dec', 'ebv', 'sersic_index', 'sersic_reff_major', 'sersic_reff_minor']
    for b in BANDS:
        for f in ('gaap1p0Flux', 'gaapPsfFlux', 'gaap0p7Flux', 'cModelFlux', 'psfFlux', 'kronFlux', 'sersicFlux',
                  'cModel_expFlux', 'cModel_devFlux'):
            c += [f'{b}_{f}', f'{b}_{f}Err']
        c += [f'{b}_ixx', f'{b}_iyy', f'{b}_ixy', f'{b}_ixxPSF', f'{b}_iyyPSF', f'{b}_ixyPSF']
    return c + ['i_cModel_fracDev']


def _f(d, name):
    return np.asarray(d[name], dtype=np.float64)


def flux_to_mag(flux, err, ext):
    """(mag, mag_err): detection -> 31.4 - 2.5 log10(flux) - ext; flux <= 0 with a valid error -> 1-sigma limit, mag_err = 2.5 log10(err)
    (marks the limit, see the module text); else -99."""
    mag = np.full(flux.shape, MISSING); me = np.full(flux.shape, MISSING)
    good = (flux > 0) & (err > 0) & np.isfinite(flux) & np.isfinite(err)
    mag[good] = ZERO_POINT - 2.5 * np.log10(flux[good]) - ext[good]
    me[good] = 2.5 * np.log10((flux[good] + err[good]) / flux[good])
    lim = ~good & (flux <= 0) & (err > 0) & np.isfinite(err)
    mag[lim] = ZERO_POINT - 2.5 * np.log10(err[lim]) - ext[lim]
    me[lim] = 2.5 * np.log10(err[lim])
    bad = (mag != MISSING) & ((mag < MAG_RANGE[0]) | (mag > MAG_RANGE[1]))    # failed fits with ~0 flux or error
    mag[bad] = MISSING; me[bad] = MISSING
    return mag, me


def colors(M, E):
    n = M.shape[1] - 1
    C = np.full((len(M), n), MISSING); CE = np.full((len(M), n), MISSING)
    for k in range(n):
        ok = (M[:, k] != MISSING) & (M[:, k + 1] != MISSING)
        C[ok, k] = M[ok, k] - M[ok, k + 1]; CE[ok, k] = np.hypot(E[ok, k], E[ok, k + 1])
    return C, CE


def band_mags(d, flux, ext):
    M = np.full((len(ext), 6), MISSING); E = M.copy()
    for j, b in enumerate(BANDS):
        M[:, j], E[:, j] = flux_to_mag(_f(d, f'{b}_{flux}'), _f(d, f'{b}_{flux}Err'), ext[:, j])
    return M, E


def det_diff(d, f1, f2):
    """mag(f1) - mag(f2) per band, detections in both only (extinction cancels)."""
    out = np.full((len(d['objectId']), 6), MISSING)
    for j, b in enumerate(BANDS):
        a1, a2, e1, e2 = _f(d, f'{b}_{f1}'), _f(d, f'{b}_{f2}'), _f(d, f'{b}_{f1}Err'), _f(d, f'{b}_{f2}Err')
        ok = (a1 > 0) & (a2 > 0) & (e1 > 0) & (e2 > 0) & np.isfinite(a1) & np.isfinite(a2)
        out[ok, j] = -2.5 * np.log10(a1[ok] / a2[ok])
    out[np.abs(out) > DIFF_MAX] = MISSING
    return out


def size_shape(d, b):
    """(log10 sqrt(R2) PSF-corrected size, |e|) from the adaptive moments of band b; -99 where not measured."""
    m11, m22, m12 = _f(d, f'{b}_ixx'), _f(d, f'{b}_iyy'), _f(d, f'{b}_ixy')
    p11, p22, p12 = _f(d, f'{b}_ixxPSF'), _f(d, f'{b}_iyyPSF'), _f(d, f'{b}_ixyPSF')
    ok = (np.isfinite(m11) & np.isfinite(m22) & np.isfinite(m12) & np.isfinite(p11) & np.isfinite(p22) & np.isfinite(p12)
          & (m11 > 0) & (m22 > 0) & (p11 > 0) & (p22 > 0))
    size = np.full(len(m11), MISSING); ell = np.full(len(m11), MISSING)
    a, c, x = m11 - p11, m22 - p22, m12 - p12
    size[ok] = 0.5 * np.log10(np.maximum(0.5 * (a[ok] + c[ok]), R2_FLOOR))
    T = a + c; e = np.zeros(len(m11)); res = ok & (T > 2.0 * R2_FLOOR)
    e[res] = np.minimum(np.sqrt((a[res] - c[res]) ** 2 + 4.0 * x[res] ** 2) / T[res], 1.0)
    ell[ok] = e[ok]
    return size, ell


def psf_size(d, b):
    p11, p22 = _f(d, f'{b}_ixxPSF'), _f(d, f'{b}_iyyPSF')
    out = np.full(len(p11), MISSING); ok = np.isfinite(p11) & np.isfinite(p22) & (p11 > 0) & (p22 > 0)
    out[ok] = 0.5 * np.log10(0.5 * (p11[ok] + p22[ok]))
    return out


def build(d, r_ext=None):
    """(mag, err) float64 arrays (N, N_FEATURES + N_EXTRA) from a column mapping d (pandas DataFrame, dict of arrays, ...)."""
    R = dict(R_EXT, **(r_ext or {}))
    n = len(d['objectId'])
    ebv = _f(d, 'ebv'); ebv = np.where(np.isfinite(ebv), ebv, 0.0)
    ext = np.column_stack([R[b] * ebv for b in BANDS])
    gM, gE = band_mags(d, 'gaap1p0Flux', ext); gC, gCE = colors(gM, gE)
    size_i, ell_i = size_shape(d, 'i')
    cmi, cmie = flux_to_mag(_f(d, 'i_cModelFlux'), _f(d, 'i_cModelFluxErr'), ext[:, I])
    fp, fpe, fc, fce = _f(d, 'i_psfFlux'), _f(d, 'i_psfFluxErr'), _f(d, 'i_cModelFlux'), _f(d, 'i_cModelFluxErr')
    conc = np.full(n, MISSING); conce = np.full(n, MISSING)
    ok = (fp > 0) & (fc > 0) & (fpe > 0) & (fce > 0) & np.isfinite(fp) & np.isfinite(fc)
    conc[ok] = -2.5 * np.log10(fp[ok] / fc[ok]); conce[ok] = (2.5 / LN10) * np.hypot(fpe[ok] / fp[ok], fce[ok] / fc[ok])
    fdev = _f(d, 'i_cModel_fracDev'); fdev = np.where(np.isfinite(fdev), np.clip(fdev, 0.0, 1.0), MISSING)
    core = np.column_stack([gM, gC, size_i, cmi, conc, fdev, ell_i])
    core_e = np.column_stack([gE, gCE, np.full(n, MISSING), cmie, conce, np.full(n, MISSING), np.full(n, MISSING)])

    def cols_of(flux):
        return colors(*band_mags(d, flux, ext))[0]
    sizes = np.column_stack([size_shape(d, b)[0] for b in BANDS if b != 'i'])
    psfs = np.column_stack([psf_size(d, b) for b in BANDS])
    sn, ra, rb = _f(d, 'sersic_index'), _f(d, 'sersic_reff_major'), _f(d, 'sersic_reff_minor')
    lre = np.where(ra > 0, np.log10(np.where(ra > 0, ra, 1.0)), MISSING)
    q = np.where((ra > 0) & np.isfinite(rb), np.clip(rb / np.where(ra > 0, ra, 1.0), 0.0, 1.0), MISSING)
    extra = np.column_stack([cols_of('gaapPsfFlux'), cols_of('gaap0p7Flux'), cols_of('cModelFlux'), cols_of('psfFlux'),
                             cols_of('sersicFlux'), sizes, det_diff(d, 'cModelFlux', 'gaap1p0Flux'),
                             det_diff(d, 'kronFlux', 'gaap1p0Flux'), psfs, cols_of('cModel_expFlux'), cols_of('cModel_devFlux'),
                             np.where(np.isfinite(sn), sn, MISSING), lre, q])
    mag = np.column_stack([core, extra]); err = np.column_stack([core_e, np.full(extra.shape, MISSING)])
    assert mag.shape[1] == N_FEATURES + N_EXTRA, mag.shape
    mag = np.where(np.isfinite(mag), mag, MISSING); err = np.where(np.isfinite(err), err, MISSING)
    return mag, err
