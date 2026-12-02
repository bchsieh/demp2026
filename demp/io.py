"""FITS input of the classifiers of the standalone DEmP2026 (the runner reads its own inputs; the RAIL stages use in-memory tables).

Input files carry the columns <mag_prefix>0 ... <mag_prefix>{n_mag - 1} and <err_prefix>0 ... <err_prefix>{n_mag - 1} (features.n_mag
columns each), the object id and, in training files, the true redshift (config data.mag_prefix, err_prefix, id_column, z_column; defaults
mag, err, id, zspec); missing values are < -50 (e.g. -99)."""
import numpy as np
from astropy.io import fits


def load_fits(files, n_features, require_zspec=True, mag_prefix='mag', err_prefix='err', id_column='id', z_column='zspec'):
    """(X, E, Z, ID) from HDU 1 of every file; Z = NaN for targets (require_zspec False)."""
    X, E, Z, ID = [], [], [], []
    for f in files:
        d = fits.open(f)[1].data
        mags = np.vstack([d[f'{mag_prefix}{i}'] for i in range(n_features)]).T
        errs = np.vstack([d[f'{err_prefix}{i}'] for i in range(n_features)]).T
        X.append(mags); E.append(errs)
        if require_zspec:
            Z.append(d[z_column])
        else:
            Z.append(np.full(len(mags), np.nan, dtype=np.float64))
        ID.append(d[id_column])
    return np.vstack(X), np.vstack(E), np.hstack(Z), np.hstack(ID)
