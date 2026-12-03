"""RAIL stages of DEmP2026 (photo-z only): DEmPInformer and DEmPEstimator, thin wrappers around the shared core (demp/core.py: engression
networks + PIT calibration), the same code as the standalone run_demp.py.

DEmPInformer: training table (columns mag_cols / err_cols, redshift_col, id_col; with student.enabled optionally unlabeled_file, a
table of unlabeled objects of the same fields) -> model = the DEmP2026 model dict
(preprocessing, network states, calibration maps; cross-fitting: the fold of every training id) + the P_STAR / P_QSO classifier blobs,
pickled by RAIL.  DEmPEstimator: table -> qp.quant ensemble per object (the 30 DEmP quantiles at the Gaussian levels plus the two end
knots of the DEmP decoder; decode with rail_demp.decode) + ancillary columns id, zmode / zmean / zmedian /
zbest, every PHOTOZ_* column of the standalone catalog (with ood.enabled also PHOTOZ_KNN_DIST, PHOTOZ_OOD), P_STAR, P_QSO.

All DEmP settings come from a DEmP2026 YAML config (demp_config: path or dict; classifier files relative to the config's directory); the
stage options only map the table columns, the unlabeled table and the devices.  data.train_files / target_files / unlabeled_files and
data.group_column of the config are not used (no grouping of the folds).  Every random number of an object is keyed by its global row
(network noise, MC draw), so the output equals the standalone run with the same configuration on the same objects in the same order for
any chunk_size.  CPU by default; gpus '0,1,...' trains (one network per GPU) and estimates (first GPU) on GPUs - the CPU gives the same
estimates up to float rounding."""
import os
import tempfile
import numpy as np
import qp
import yaml
from ceci.config import StageParameter as Param

from rail.estimation.estimator import CatEstimator
from rail.estimation.informer import CatInformer

from demp import core
from demp import quantiles as dq
from demp.classifiers import TypeClassifier

_OPTS = dict(
    demp_config=Param(str, '', msg="DEmP2026 YAML config file (all DEmP settings; data.* file entries are ignored except the classifier files)"),
    mag_cols=Param(list, [], msg="input columns of the features.n_mag DEmP columns (default mag0 ... magN)"),
    err_cols=Param(list, [], msg="their error columns (default err0 ... errN)"),
    id_col=Param(str, 'id', msg="object id column (cross-fitting: training objects among the targets get their out-of-fold PDz)"),
    gpus=Param(str, '', msg="'' = CPU (default); '0,1,...' = these GPUs (ROCm / CUDA torch)"),
    tree_cache=Param(int, 0, msg="estimation, ood: keep this many missing-pattern k-d trees (0: the model's ood.tree_cache; speed only)"),
)


def _config(path_or_cfg):
    cfg, base = path_or_cfg, os.getcwd()
    if isinstance(cfg, str):
        base = os.path.dirname(os.path.abspath(cfg))
        with open(cfg) as f:
            cfg = yaml.safe_load(f)
    return core.settings(cfg), (lambda p: p if os.path.isabs(p) else os.path.join(base, p))


def _arrays(data, cfg, mag_cols, err_cols):
    """(X, E) float64 arrays from a table; non-finite magnitudes -> -99 (DEmP missing value)"""
    n = int(cfg['features']['n_mag'])
    mc = mag_cols or [f'mag{i}' for i in range(n)]
    ec = err_cols or [f'err{i}' for i in range(n)]
    if len(mc) != n or len(ec) != n:
        raise ValueError(f"mag_cols / err_cols need {n} entries (features.n_mag)")
    X = np.column_stack([np.asarray(data[c], np.float64) for c in mc])
    E = np.column_stack([np.asarray(data[c], np.float64) for c in ec])
    X[~np.isfinite(X)] = -99.0
    return X, E


def _devices(gpus):
    return [f'cuda:{g}' for g in gpus.split(',')] if gpus else ['cpu']


class DEmPInformer(CatInformer):
    """Train DEmP2026: networks + PIT calibration (holdout or cross-fitting, as the config) + P_STAR / P_QSO classifiers."""
    name = 'DEmPInformer'
    config_options = CatInformer.config_options.copy()
    config_options.update(_OPTS, redshift_col=Param(str, 'zspec', msg="true redshift column"),
                          unlabeled_file=Param(str, '', msg="table of unlabeled objects of the same fields (mag_cols / err_cols) for "
                                                            "the students (student.enabled); '' = labeled objects only"))

    def run(self):
        cfg, pth = _config(self.config.demp_config)
        data = self.get_data('input')
        X, E = _arrays(data, cfg, self.config.mag_cols, self.config.err_cols)
        Z = np.asarray(data[self.config.redshift_col], np.float64); ID = np.asarray(data[self.config.id_col]).astype(np.int64)
        torch_threads(cfg)
        Xu = Eu = None
        if cfg['student'].get('enabled') and self.config.unlabeled_file:
            from astropy.table import Table
            Xu, Eu = _arrays(Table.read(self.config.unlabeled_file), cfg, self.config.mag_cols, self.config.err_cols)
        with tempfile.TemporaryDirectory(prefix='demp_') as wd:
            model = core.train_model(cfg, X, E, Z, _devices(self.config.gpus), work_dir=wd, Xu=Xu, Eu=Eu)
        core.set_train_ids(model, ID)
        cs = core.ClassifierSettings(cfg, pth, [])
        model['classifiers'] = {}
        for kind in ('star', 'qso'):
            c = TypeClassifier(cs, kind)
            if c.on:
                model['classifiers'][kind] = c.train(X, ID, files=False)
        self.model = model
        self.add_data('model', self.model)


class DEmPEstimator(CatEstimator):
    """DEmP2026 photo-z PDzs as 30 Gaussian-level quantiles (qp.quant) + DEmP point estimates + P_STAR / P_QSO."""
    name = 'DEmPEstimator'
    config_options = CatEstimator.config_options.copy()
    config_options.update(_OPTS)

    def open_model(self, **kwargs):
        super().open_model(**kwargs)
        m = self.model; torch_threads(m['cfg'])
        if self.config.tree_cache and 'eff' in m.get('ood', {}):
            m['ood']['eff']['tree_cache'] = int(self.config.tree_cache)
        self._dev = _devices(self.config.gpus)[0]
        self._nets = core.build_nets(m, self._dev)
        cs = core.ClassifierSettings(m['cfg'], lambda p: p, [])
        self._clf = {}
        for kind, blob in m.get('classifiers', {}).items():
            c = TypeClassifier(cs, kind); c.blob = blob; self._clf[kind] = c

    def _process_chunk(self, start, end, data, first):
        m = self.model
        X, E = _arrays(data, m['cfg'], self.config.mag_cols, self.config.err_cols)
        ID = np.asarray(data[self.config.id_col]).astype(np.int64)
        r = core.estimate(m, X, E, start, self._dev, self._nets, ID)
        ze = core.grid(m['cfg']['pdz'])[1]
        x, y = dq.knots(r['q30'], float(ze[0]), float(ze[-1]))
        ens = qp.Ensemble(qp.quant, data=dict(quants=y[0], locs=x, ensure_extent=False))
        from demp.pointest import COLUMNS, OOD_COLUMNS
        cols = {n: np.asarray(r['point'][k], np.float32) for n, k in COLUMNS}
        anc = dict(id=ID, zmode=cols['PHOTOZ_MODE'], zmean=cols['PHOTOZ_MEAN'], zmedian=cols['PHOTOZ_MEDIAN'], zbest=cols['PHOTOZ_BEST'])
        anc.update(cols)
        anc.update({n: np.asarray(r['point'][k]).astype(np.float32 if f == 'E' else np.int16) for n, k, f in OOD_COLUMNS if k in r['point']})
        for kind, label in (('star', 'P_STAR'), ('qso', 'P_QSO')):
            if kind in self._clf:
                anc[label] = self._clf[kind].predict(X, ID).astype(np.float32)
        ens.set_ancil(anc)
        self._do_chunk_output(ens, start, end, first, data=data)


def torch_threads(cfg):
    import torch
    torch.set_num_threads(int(cfg['compute']['threads']))


def decode(ens, edges=None, kind='pchip', tail=False):
    """PDzs (N, nbin) on the bin edges `edges` (default: the DEmP2026 grid 0 ... 8 in bins of 0.01) from a DEmPEstimator ensemble, with
    the DEmP decoder (monotone PCHIP CDF through the 32 knots); tail=True also returns P(z > last edge)."""
    x = np.asarray(ens.objdata['locs'], np.float64)
    q = np.asarray(ens.metadata['quants'], np.float64).ravel()
    y = np.broadcast_to(q, x.shape)
    e = dq.grid(0.0, 8.0, 0.01)[1] if edges is None else np.asarray(edges, np.float64)
    out, pt = [], []
    for i in range(0, len(x), 20000):
        p, t = dq.decode_knots(x[i:i + 20000], y[i:i + 20000], e, kind)
        out.append(p); pt.append(t)
    out = np.concatenate(out) if out else np.empty((0, len(e) - 1))
    return (out, np.clip(np.concatenate(pt), 0, 1)) if tail else out
