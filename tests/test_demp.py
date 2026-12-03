"""Tests of DEmP2026 on a small synthetic catalog: training and estimation on the CPU, the 30-quantile PDz codes, and the RAIL stages
(skipped when RAIL is not installed).  The settings are shrunk so that everything runs in about a minute."""
import numpy as np
import pytest

from demp import quantiles as dq
from demp import core

N_TRAIN, N_TARGET = 3000, 500
TARGET_IDS = 10 ** 6 + np.arange(N_TARGET)       # object ids select each target's networks (calibration.target_nets fold)
CONFIG = dict(
    features=dict(n_mag=11, err_columns=[0, 1, 2, 3, 4, 5], imag_column=3, aug_mode='independent'),
    network=dict(n_networks=4, nets_per_fold=2, layers=3, hidden=64, epochs=40, batch=256),
    calibration=dict(min_cell=20, zslice_min=20),
    pdz=dict(n_draws=32),
    compute=dict(threads=2),
    student=dict(layers=3, hidden=64, epochs=80, batch=256),
    ood=dict(columns=list(range(11))),
)


def catalog(n, seed):
    """magnitudes u g r i z y, the five adjacent colors and the magnitude errors of galaxies at 0.05 < z < 2.5 (11 input columns)"""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.05, 2.5, n)
    i = rng.uniform(19.0, 24.0, n)
    slope = np.array([2.0, 1.5, 0.8, 0.0, -0.3, -0.5])
    bump = np.array([0.6, 0.4, 0.2, 0.0, 0.1, 0.2])
    m = i[:, None] + slope[None, :] * np.log1p(z)[:, None] + bump[None, :] * np.sin(3.0 * z)[:, None]
    err = 0.01 + 0.05 * 10 ** (0.4 * (m - 24.0))
    m = m + err * rng.standard_normal(m.shape)
    X = np.hstack([m, m[:, :-1] - m[:, 1:]])
    E = np.hstack([err, np.full((n, 5), -99.0)])
    return X, E, z


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    import torch

    torch.set_num_threads(CONFIG['compute']['threads'])            # as the RAIL stages and the runner do
    X, E, z = catalog(N_TRAIN, 1)
    model = core.train_model(CONFIG, X, E, z, ('cpu',), work_dir=str(tmp_path_factory.mktemp('work')), log=lambda s: None)
    core.set_train_ids(model, np.arange(N_TRAIN))
    return model, X, E, z


@pytest.fixture(scope='module')
def estimated(trained):
    model, *_ = trained
    X, E, z = catalog(N_TARGET, 2)
    return core.estimate(model, X, E, 0, 'cpu', ids=TARGET_IDS), z


def test_pdz_normalized(estimated):
    out, _ = estimated
    for key in ('raw', 'cal'):
        p = np.asarray(out[key], np.float64)
        assert np.all(p >= 0)
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-4)


def test_point_estimates(estimated):
    """BEST follows the true redshift (even this tiny network learns the color-redshift relation)"""
    out, z = estimated
    best = np.asarray(out['point']['zbest'])
    assert best.shape == z.shape and np.all(np.isfinite(best))
    dz = (best - z) / (1 + z)
    assert np.median(np.abs(dz)) < 0.2


def test_calibration(estimated):
    """the 68 % interval of the calibrated PDz contains the true redshift for roughly 68 % of the objects"""
    out, z = estimated
    zc, ze = core.grid(core.settings(CONFIG)['pdz'])
    cdf = np.cumsum(np.asarray(out['cal'], np.float64), 1)
    pit = cdf[np.arange(len(z)), np.clip(np.searchsorted(ze, z) - 1, 0, len(zc) - 1)]
    cover = np.mean((pit > 0.16) & (pit < 0.84))
    assert 0.5 < cover < 0.85


def test_q30_codes(estimated):
    """the 30-quantile codes are increasing and decode (with the range of the model's grid, as demp.quantiles.read uses the file's range)
    to a normalized PDz whose CDF is close to that of the calibrated PDz on the grid"""
    out, _ = estimated
    codes = np.asarray(out['q30'])
    assert codes.dtype == np.uint16 and codes.shape == (N_TARGET, dq.NQ)
    assert np.all(np.diff(codes.astype(np.int64), axis=1) >= 0)
    ze = core.grid(core.settings(CONFIG)['pdz'])[1]
    p = dq.decode(codes, float(ze[0]), float(ze[-1]), edges=ze)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-9)
    assert np.abs(np.cumsum(p, 1) - np.cumsum(np.asarray(out['cal'], np.float64), 1)).max() < 0.06


def test_save_load(trained, estimated, tmp_path):
    model, *_ = trained
    out, _ = estimated
    path = tmp_path / 'model.pt'
    core.save(model, str(path))
    X, E, _ = catalog(N_TARGET, 2)
    again = core.estimate(core.load(str(path)), X, E, 0, 'cpu', ids=TARGET_IDS)
    np.testing.assert_array_equal(np.asarray(again['q30']), np.asarray(out['q30']))
    np.testing.assert_array_equal(np.asarray(again['point']['zbest']), np.asarray(out['point']['zbest']))


def test_chunks_identical(trained, estimated):
    """every random number is keyed by the object's global row: estimating in blocks gives the same result"""
    model, *_ = trained
    out, _ = estimated
    X, E, _ = catalog(N_TARGET, 2)
    parts = [core.estimate(model, X[s:s + 123], E[s:s + 123], s, 'cpu', ids=TARGET_IDS[s:s + 123]) for s in range(0, N_TARGET, 123)]
    np.testing.assert_array_equal(np.vstack([p['q30'] for p in parts]), np.asarray(out['q30']))


def _table(X, E, z, ids):
    t = {f'mag{k}': X[:, k] for k in range(X.shape[1])}
    t.update({f'err{k}': E[:, k] for k in range(E.shape[1])})
    t.update(zspec=z, id=ids)
    return t


def test_rail_equals_standalone(trained, estimated, tmp_path, monkeypatch):
    """the RAIL stages give bit for bit the same quantile knots and PHOTOZ_* columns (point estimates, intervals, ood columns) as the
    library calls above"""
    pytest.importorskip('rail.estimation.estimator')
    import rail_demp
    from rail.core.data import DataStore, TableHandle
    import tables_io

    import yaml

    monkeypatch.chdir(tmp_path)
    DataStore.allow_overwrite = True
    with open('config.yaml', 'w') as f:
        yaml.safe_dump(CONFIG, f)
    X, E, z = catalog(N_TRAIN, 1)
    inf = rail_demp.DEmPInformer.make_stage(name='inform_demp', demp_config='config.yaml', hdf5_groupname='', model='model.pkl')
    inf.inform(_table(X, E, z, np.arange(N_TRAIN)))
    Xt, Et, zt = catalog(N_TARGET, 2)
    tables_io.write(_table(Xt, Et, zt, TARGET_IDS), 'targets.hdf5')
    est = rail_demp.DEmPEstimator.make_stage(name='estimate_demp', model='model.pkl', demp_config='config.yaml', chunk_size=200,
                                             hdf5_groupname='', output='out.hdf5')
    ens = est.estimate(DataStore().read_file('targets_in', handle_class=TableHandle, path='targets.hdf5')).data

    out, _ = estimated
    ze = core.grid(core.settings(CONFIG)['pdz'])[1]
    x, _ = dq.knots(np.asarray(out['q30']), float(ze[0]), float(ze[-1]))
    np.testing.assert_array_equal(np.asarray(ens.objdata['locs']), x)
    np.testing.assert_array_equal(np.asarray(ens.ancil['zbest']).ravel(), np.asarray(out['point']['zbest'], np.float32))
    from demp.pointest import COLUMNS, OOD_COLUMNS
    cols = [(n, k, np.float32) for n, k in COLUMNS] + [(n, k, np.float32 if f == 'E' else np.int16) for n, k, f in OOD_COLUMNS
                                                      if k in out['point']]
    for name, key, dt in cols:
        np.testing.assert_array_equal(np.asarray(ens.ancil[name]).ravel(), np.asarray(out['point'][key]).astype(dt), err_msg=name)
