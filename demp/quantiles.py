"""demp.quantiles - DEmP photo-z PDzs stored as 30 quantiles at Gaussian levels, 16 bit.
Reads both formats:
  QUANT30G16    fixed range -0.005 ... 6.005 (601 bins, 0 ... 6)
  QUANT30G16R   redshift range in the header (QZLO, QZHI; e.g. -0.005 ... 8.005, i.e. 0 ... 8)

Format
  levels   L_k = Phi(s_k), s_k = linspace(-3, 3, 30)  (Phi = standard normal CDF; 0.00135 ... 0.99865)
  values   q_k = the redshift where the CDF of the binned PDz (bins of 0.01; CDF linear inside a bin) reaches L_k
  storage  uint16 u_k = round((q_k - QZLO) / (QZHI - QZLO) * 65535); 60 bytes per object
Reconstruction (decode): a monotone cubic (PCHIP, Fritsch-Carlson as scipy.interpolate.PchipInterpolator) CDF through
  (a, 0), (q_1, L_1), ..., (q_30, L_30), (b, 1); the end knots a, b extend the outermost quantile segments with their own slope
  (clipped to [QZLO, QZHI]); equal quantiles (very narrow PDzs) are separated by 1e-7.  The CDF is evaluated at the bin edges of the
  output grid and differenced.  decode(..., kind='linear') uses straight lines between the same knots instead.
Output grid: by default the 601 bins 0, 0.01, ..., 6, renormalized to sum 1; the probability above the last edge (6.005) is returned as
  P_ZGT6 (tail=True).  An object whose whole PDz lies above 6 has an all-zero 601-bin PDz and P_ZGT6 = 1.

Command line:
  python -m demp.quantiles IN_QUANT.fits OUT.fits           601-bin PDz file (ID, PDF 601E renormalized, P_ZGT6) for 0 ... 6
  python -m demp.quantiles IN_QUANT.fits OUT.fits --full    the file's whole range (e.g. 801 bins 0 ... 8), sums to 1
In Python:
  from demp.quantiles import read
  ids, pdf, p_zgt6 = read('PDzQ30_....fits')               # (N,), (N, 601), (N,)
  bins, ids, pdf, _ = read(f, full=True, bins=True)          # whole range of the file
  or decode(codes, zlo, zhi) with (zlo, zhi) = file_range(header)
Needs numpy and scipy (astropy for the file interface)."""
import numpy as np
from scipy.special import ndtr

NQ = 30
LEVELS = ndtr(np.linspace(-3.0, 3.0, NQ))
SCALE = 65535
FORMAT_FIXED = 'QUANT30G16'                  # fixed range Z_LO ... Z_HI = -0.005 ... 6.005
FORMAT = 'QUANT30G16R'                       # range in the header (QZLO, QZHI)
Z_LO, Z_HI = -0.005, 6.005                   # QUANT30G16 range = the outer edges of the 601-bin grid
DZ = 0.01
Z_CENTERS = np.round(np.arange(601) * DZ, 2)                 # default output grid 0 ... 6
Z_EDGES = np.concatenate([[Z_CENTERS[0] - DZ / 2], Z_CENTERS + DZ / 2])


def grid(zmin, zmax, dz=DZ):
    """bin centers and edges of a grid zmin ... zmax (inclusive) in steps of dz"""
    n = int(round((zmax - zmin) / dz)) + 1; c = np.round(zmin + np.arange(n) * dz, 6)
    return c, np.concatenate([[c[0] - dz / 2], c + dz / 2])


def file_range(header):
    """(QZLO, QZHI) of a quantile file from its header"""
    f = header.get('PDFFMT')
    if f == FORMAT_FIXED:
        return Z_LO, Z_HI
    if f == FORMAT:
        return float(header['QZLO']), float(header['QZHI'])
    raise ValueError(f'not a 30-quantile PDz file (PDFFMT {f!r})')


def quantiles(pdf, levels=LEVELS, edges=Z_EDGES):
    """(N, nbin) PDzs on the grid with these bin edges -> (N, len(levels)) float64 quantiles (CDF linear inside each bin; first
    edge where the CDF reaches the level)."""
    p = np.clip(np.asarray(pdf, np.float64), 0, None); p = p / np.maximum(p.sum(1, keepdims=True), 1e-300)
    assert p.shape[1] + 1 == len(edges), 'PDz bins and edges differ'
    C = np.zeros((len(p), p.shape[1] + 1)); np.cumsum(p, 1, out=C[:, 1:]); r = np.arange(len(p))
    q = np.empty((len(p), len(levels)))
    for k, l in enumerate(levels):
        j = np.clip((C < l).sum(1), 1, p.shape[1]); c0, c1 = C[r, j - 1], C[r, j]
        f = np.clip((l - c0) / np.maximum(c1 - c0, 1e-15), 0, 1); q[:, k] = edges[j - 1] + f * (edges[j] - edges[j - 1])
    return q


def encode(pdf, edges=Z_EDGES):
    """(N, nbin) PDzs -> (N, 30) uint16; range = the outer edges (QZLO = edges[0], QZHI = edges[-1])"""
    zlo, zhi = float(edges[0]), float(edges[-1])
    return np.round((quantiles(pdf, edges=edges) - zlo) / (zhi - zlo) * SCALE).astype(np.uint16)


def knots(u, zlo=Z_LO, zhi=Z_HI):
    """(N, 30) uint16 -> CDF knots x, y (N, 32)"""
    u = np.asarray(u)
    if u.dtype.kind == 'i' and u.dtype.itemsize == 2:                              # column read without TZERO = 32768
        u = u.view(u.dtype.str.replace('i', 'u'))
    return knots_q(zlo + u.astype(np.float64) / SCALE * (zhi - zlo), zlo, zhi)


def knots_q(q, zlo=Z_LO, zhi=Z_HI):
    """(N, 30) float quantiles (redshift) -> CDF knots x, y (N, 32) as knots() (which calls it after converting the codes); the student
    PDzs of demp.core use it on the unrounded quantiles"""
    q = np.clip(np.asarray(q, np.float64), zlo, zhi); L = LEVELS
    a = np.maximum(zlo, q[:, 0] - np.maximum(q[:, 1] - q[:, 0], 1e-4) * L[0] / (L[1] - L[0]))
    b = np.minimum(zhi, q[:, -1] + np.maximum(q[:, -1] - q[:, -2], 1e-4) * (1 - L[-1]) / (L[-1] - L[-2]))
    x = np.concatenate([a[:, None], q, b[:, None]], 1)
    x = np.maximum.accumulate(x, 1) + np.arange(NQ + 2) * 1e-7                     # strictly increasing knots
    y = np.broadcast_to(np.concatenate([[0.0], L, [1.0]]), x.shape)
    return x, y


def _pchip_slopes(x, y):
    h = np.diff(x, axis=1); m = np.diff(y, axis=1) / h; d = np.empty_like(x)       # y strictly increasing: all m > 0
    w1, w2 = 2 * h[:, 1:] + h[:, :-1], h[:, 1:] + 2 * h[:, :-1]
    d[:, 1:-1] = (w1 + w2) / (w1 / m[:, :-1] + w2 / m[:, 1:])
    for e, (h0, h1, m0, m1) in ((0, (h[:, 0], h[:, 1], m[:, 0], m[:, 1])), (-1, (h[:, -1], h[:, -2], m[:, -1], m[:, -2]))):
        de = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1); d[:, e] = np.where(de < 0, 0.0, de)
    return d


def decode(u, zlo=Z_LO, zhi=Z_HI, kind='pchip', chunk=20000, edges=Z_EDGES, tail=False):
    """(N, 30) uint16 codes of a file with range zlo ... zhi -> (N, len(edges) - 1) float64 PDzs on the output grid, renormalized to sum 1;
    tail=True also returns the probability above the last output edge.  Defaults = the 601-bin 0 ... 6 grid."""
    u = np.asarray(u); edges = np.asarray(edges, np.float64); out = np.empty((len(u), len(edges) - 1)); pt = np.empty(len(u))
    for s in range(0, len(u), chunk):
        x, y = knots(u[s:s + chunk], zlo, zhi)
        out[s:s + len(x)], pt[s:s + len(x)] = decode_knots(x, y, edges, kind)
    return (out, np.clip(pt, 0, 1)) if tail else out


def decode_knots(x, y, edges=Z_EDGES, kind='pchip'):
    """CDF knots x, y (N, 32) (from knots(), or the locs / quants of a rail_demp qp.quant ensemble) -> (PDzs on the output grid
    renormalized to sum 1, unclipped probability above the last edge); the computation of decode()."""
    edges = np.asarray(edges, np.float64); n = len(x); r = np.arange(n)[:, None]
    ze = np.clip(np.broadcast_to(edges, (n, len(edges))), x[:, :1], x[:, -1:])
    k = np.zeros(ze.shape, np.int64)
    for j in range(1, NQ + 1):
        k += ze >= x[:, j:j + 1]                                                   # segment index 0 .. 30
    x0, x1, y0, y1 = x[r, k], x[r, k + 1], y[r, k], y[r, k + 1]; hh = x1 - x0; t = (ze - x0) / hh
    if kind == 'linear':
        C = y0 + t * (y1 - y0)
    else:
        d = _pchip_slopes(x, y); d0, d1 = d[r, k], d[r, k + 1]; t2, t3 = t * t, t * t * t
        C = (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * hh * d0 + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * hh * d1
    C = np.clip(C, 0, 1); p = np.clip(np.diff(C, axis=1), 0, None)
    return p / np.maximum(p.sum(1, keepdims=True), 1e-300), 1.0 - C[:, -1]


def read(fname, full=False, bins=False, kind='pchip'):
    """quantile file -> ids, PDzs, P(z > last edge) [bins first if bins=True].  full=False: the 601-bin 0 ... 6 grid; full=True: the
    file's whole range (P(z > last edge) = 0)."""
    from astropy.io import fits
    with fits.open(fname, memmap=True) as h:
        zlo, zhi = file_range(h[1].header); d = h[1].data; ids = np.asarray(d['ID']); u = np.asarray(d['PDF_Q'])
    if full:
        c, e = grid(zlo + DZ / 2, zhi - DZ / 2)
    else:
        c, e = Z_CENTERS, Z_EDGES
    p, t = decode(u, zlo, zhi, kind=kind, edges=e, tail=True)
    if full or zhi <= e[-1] + 1e-6:
        t[:] = 0.0                                                     # nothing above the file's own range (knot spacing leaves ~1e-5)
    return (c, ids, p, t) if bins else (ids, p, t)


if __name__ == '__main__':
    import sys
    from astropy.io import fits
    full = '--full' in sys.argv; a = [x for x in sys.argv[1:] if not x.startswith('--')]
    h = fits.open(a[0], memmap=True); zlo, zhi = file_range(h[1].header)
    c, ids, p, t = read(a[0], full=full, bins=True)
    cols = [fits.Column(name='ID', format='K', array=ids), fits.Column(name='PDF', format=f'{len(c)}E', array=p.astype(np.float32))]
    if not full and zhi > Z_HI + 1e-6:
        cols.append(fits.Column(name='P_ZGT6', format='E', array=t.astype(np.float32)))
    hd = fits.BinTableHDU.from_columns(cols, name='DATA')
    hd.header['Z_MIN'] = float(c[0]); hd.header['Z_MAX'] = float(c[-1]); hd.header['DELTA_Z'] = DZ
    if 'P_ZGT6' in hd.columns.names:
        hd.header['PNORM'] = (True, 'PDz renormalized over 0-6; P_ZGT6 = P(z > 6.005)')
    hb = fits.BinTableHDU.from_columns([fits.Column(name='BINS', format='E', array=c.astype(np.float32))], name='BINS')
    fits.HDUList([fits.PrimaryHDU(), hd, hb]).writeto(a[1])
