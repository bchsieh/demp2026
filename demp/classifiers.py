"""P_STAR / P_QSO: cross-fitted gradient-boosting classifiers on all input columns, positive class up-weighted in the fit, odds
divided by that weight afterwards, then an isotonic map on the out-of-fold probabilities.  They only add catalog columns; the PDzs are
untouched.  Training / star-file objects get their out-of-fold value.
P_STAR: a training-file object that is also in a star file counts
as a star only (its galaxy row is dropped).  Option star_classifier.mag_prior {file, min_mag (default 21)}: the training mix has far
fewer faint stars than the sky, so the odds of every object are multiplied by r(i) = [pi_real / (1 - pi_real)] / [pi_train /
(1 - pi_train)] at its i (column features.imag_column; log odds interpolated between 1-mag bins; weight 0 below min_mag rising to 1 at
min_mag + 1; no i: no change), pi_real = the star fraction of the real mix of objects per bin (file: imag_lo, imag_hi, n, frac), pi_train
that of the training mix; the isotonic map is fitted with the matching importance weights.  P_STAR is then the probability that an
object of that magnitude is a star in the real mix (prior 1-mag bins with fewer than 30 objects in either mix are skipped).
P_QSO labels: the catalog_files of qso_classifier (columns catalog_id_column, default object_id, and catalog_type_column, default
object_type; types separated by '/'): an object whose types are all 'Q' is a QSO, one with 'Q' among other types is ambiguous (not fitted
when it is not a QSO otherwise).
Input FITS columns (training and star files): data.mag_prefix, err_prefix, id_column, z_column (defaults mag, err, id, zspec)."""
import os
import numpy as np
import joblib
from astropy.io import fits
from sklearn.ensemble import HistGradientBoostingClassifier
from . import io


def nan_sentinel(X):
    X = np.asarray(X, dtype=np.float64).copy(); X[X < -50] = np.nan; return X


class TypeClassifier:
    def __init__(self, s, kind):
        self.s, self.kind = s, kind
        self.c = c = s.cfg.get(f'{kind}_classifier', {}) or {}
        self.label = 'P_STAR' if kind == 'star' else 'P_QSO'
        self.on = bool(c.get('enabled', False))
        self.file = c.get('models_file', f'{kind}_classifier.joblib')
        self.w = float(c.get('star_weight' if kind == 'star' else 'qso_weight', 1.0))
        self.blob = None

    def _prior_correct(self, p):
        """Undo the up-weighting of the positive class: odds / weight."""
        o = p / np.clip(1.0 - p, 1e-12, None) / self.w
        return o / (1.0 + o)

    def _mag_prior(self, imag, y, fit):
        """mag_prior block of the blob from the training i magnitudes / labels (None: option off)"""
        mp = self.c.get('mag_prior')
        if not mp:
            return None
        t = fits.getdata(mp['file'], 1); lo_, hi_ = np.asarray(t['imag_lo'], float), np.asarray(t['imag_hi'], float)
        c, lr, lt = [], [], []
        for a, b, n, f in zip(lo_, hi_, np.asarray(t['n']), np.asarray(t['frac'], float)):
            m = fit & (imag >= a) & (imag < b)
            if n >= 30 and m.sum() >= 30:
                ft = np.clip(y[m].mean(), 1e-4, 1 - 1e-4); fr = np.clip(f, 1e-4, 1 - 1e-4)
                c.append(0.5 * (a + b)); lr.append(np.log(fr / (1 - fr))); lt.append(np.log(ft / (1 - ft)))
        return dict(i=np.array(c), logit_real=np.array(lr), logit_train=np.array(lt), min_mag=float(mp.get('min_mag', 21.0)))

    @staticmethod
    def _shift(mp, imag):
        """log r(i) and the target star fraction's log odds minus the training one, per object (0 without i)"""
        ok = np.isfinite(imag); i = np.where(ok, imag, mp['i'][0])
        ramp = np.clip(i - mp['min_mag'], 0.0, 1.0)
        d = (np.interp(i, mp['i'], mp['logit_real']) - np.interp(i, mp['i'], mp['logit_train'])) * ramp
        return np.where(ok, d, 0.0), np.where(ok, np.interp(i, mp['i'], mp['logit_train']), 0.0)

    def _apply_prior(self, blob, p, imag):
        mp = blob.get('mag_prior')
        if not mp:
            return p
        o = p / np.clip(1.0 - p, 1e-12, None) * np.exp(self._shift(mp, imag)[0])
        return o / (1.0 + o)

    def _add_isotonic(self, blob):
        from sklearn.isotonic import IsotonicRegression
        fit = blob.get('fit_mask', np.ones(len(blob['y']), bool)); x, sw = blob['oof'], None
        if blob.get('mag_prior'):                            # importance weights: the training mix -> the real mix at each i
            d, lt = self._shift(blob['mag_prior'], blob['imag']); pt = 1 / (1 + np.exp(-lt)); pr = 1 / (1 + np.exp(-(lt + d)))
            sw = np.where(blob['y'] == 1, pr / pt, (1 - pr) / (1 - pt))[fit]; x = self._apply_prior(blob, x, blob['imag'])
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds='clip').fit(x[fit], blob['y'][fit], sample_weight=sw)
        blob['iso'] = iso; cal = iso.predict(x); rows = []
        for lo, hi in ((0.0, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)):
            mk = (cal >= lo) & (cal < hi) & fit
            if mk.sum():
                rows.append(f"calibrated {self.label} {lo:.2f}-{hi:.2f}: N {int(mk.sum()):8d}  mean {cal[mk].mean():.3f}  "
                            f"{self.kind} fraction {blob['y'][mk].mean():.3f}")
        blob['report'] = list(blob.get('report', [])) + rows
        for r in rows:
            print("[DEmP2026]   " + r)
        return blob

    def _training_set(self, Xg=None, IDg=None):
        """(X, y, ids, fit mask): the training galaxies (Xg, IDg, or the config's training files) + the star files; QSO labels from
        the catalog files."""
        s = self.s; dc = s.cfg.get('data') or {}
        cols = dict(mag_prefix=dc.get('mag_prefix', 'mag'), err_prefix=dc.get('err_prefix', 'err'), id_column=dc.get('id_column', 'id'),
                    z_column=dc.get('z_column', 'zspec'))
        if Xg is None:
            Xg, _, _, IDg = io.load_fits(dc['train_files'], s.NT, **cols)
        sf = self.c.get('star_files') or []
        if sf:
            Xs, _, _, IDs = io.load_fits(sf, s.NT, require_zspec=False, **cols)
        else:
            Xs, IDs = np.empty((0, s.NT)), np.empty(0, np.int64)
        X = nan_sentinel(np.vstack([Xg, Xs])); ids = np.concatenate([IDg, IDs])
        gc = dc.get('group_column')                                            # folds by group (e.g. several entries of the same object)
        Gg = None
        if gc and not dc.get('train_files'):                                   # e.g. the RAIL informer (in-memory table, no files)
            print(f"[DEmP2026] {self.kind} classifier: data.group_column set but no training files - folds not grouped")
        elif gc:
            G = []
            for f in dc['train_files']:
                with fits.open(f, memmap=True) as h:
                    G.append(np.asarray(h[1].data[gc if gc in h[1].columns.names else cols['id_column']]).astype(np.int64))
            Gg = np.concatenate(G)
            assert len(Gg) == len(IDg), 'group column: rows differ from the training files'
        if self.kind == 'star':
            keep = ~np.isin(IDg, IDs)                                          # a star-file object is a star only
            if not keep.all():
                print(f"[DEmP2026] star classifier: {int((~keep).sum()):,} training objects are in the star files - star rows only")
                Xg, IDg = Xg[keep], IDg[keep]; X = nan_sentinel(np.vstack([Xg, Xs])); ids = np.concatenate([IDg, IDs])
                Gg = Gg[keep] if Gg is not None else None
            y = np.r_[np.zeros(len(Xg), int), np.ones(len(Xs), int)]; fit = np.ones(len(y), bool)
        else:
            oid, ot = [], []; ci, ct = self.c.get('catalog_id_column', 'object_id'), self.c.get('catalog_type_column', 'object_type')
            for f in self.c['catalog_files']:
                d = fits.open(f, memmap=True)[1].data
                oid.append(np.asarray(d[ci])); ot.append(np.asarray(d[ct]).astype(str))
            oid, ot = np.concatenate(oid), np.concatenate(ot)
            allq = np.array([all(t == 'Q' for t in s_.split('/')) for s_ in ot])
            anyq = np.array(['Q' in s_.split('/') for s_ in ot])
            q_ids = np.unique(oid[allq]); amb_ids = np.setdiff1d(np.unique(oid[anyq & ~allq]), q_ids)
            y = np.isin(ids, q_ids).astype(int); y[len(Xg):] = 0                          # stars are never QSOs
            fit = ~(np.isin(ids, amb_ids) & (y == 0))
        self._groups = None if Gg is None else np.concatenate([Gg, np.asarray(IDs, np.int64)])
        return X, y, ids, fit

    def train(self, Xg=None, IDg=None, files=True):
        """Classifier blob: kept, loaded from models_file (files=True) or fitted (and saved when files=True)."""
        if self.blob is not None:
            return self.blob
        if files and os.path.exists(self.file):
            blob = joblib.load(self.file)
            print(f"[DEmP2026] {self.kind} classifier loaded from {self.file} ({len(blob['models'])} models)")
            self.blob = blob
            return blob
        self.blob = blob = self.fit(*self._training_set(Xg, IDg))
        if files:
            joblib.dump(blob, self.file)
            print(f"[DEmP2026] {self.kind} classifier saved to {self.file}")
        return blob

    def fit(self, X, y, ids, fit):
        """Cross-fitted models, out-of-fold probabilities and isotonic map of (X with NaN, labels, ids, fit mask) -> blob."""
        s = self.s
        nf = int(self.c.get('n_folds', 5))
        fold = np.random.default_rng(int(self.c.get('seed', 11))).integers(0, nf, len(y))
        g = getattr(self, '_groups', None)
        if g is not None and len(g) == len(y):                         # rows of one group (data.group_column) share their fold
            h = ((np.asarray(g, np.int64) ^ np.int64(int(self.c.get('seed', 11)))).view(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(33)
            fold = (h % np.uint64(nf)).astype(np.int64)
            print(f"[DEmP2026] {self.kind} classifier: folds by group ({len(np.unique(g)):,} groups for {len(y):,} rows)")
        oof = np.empty(len(y)); models = []
        print(f"[DEmP2026] {self.kind} classifier: {len(y):,} objects, {int(y.sum()):,} positives, "
              f"{int((~fit).sum()):,} ambiguous (not fitted), {X.shape[1]} inputs, {nf} folds")
        nb = int(self.c.get('n_bags', 1))
        hp = dict(max_iter=int(self.c.get('max_iter', 300)), learning_rate=float(self.c.get('learning_rate', 0.1)),
                  max_leaf_nodes=int(self.c.get('max_leaf_nodes', 63)), min_samples_leaf=int(self.c.get('min_samples_leaf', 50)),
                  l2_regularization=float(self.c.get('l2_regularization', 0.0)), early_stopping=self.c.get('early_stopping', 'auto'),
                  validation_fraction=float(self.c.get('validation_fraction', 0.1)), n_iter_no_change=int(self.c.get('n_iter_no_change', 10)),
                  max_features=float(self.c.get('max_features', 1.0)))
        for k in range(nf):
            tr = (fold != k) & fit; pk = []
            for b in range(nb):
                mm = HistGradientBoostingClassifier(random_state=k if nb == 1 else 100 * k + b, **hp)
                mm.fit(X[tr], y[tr], sample_weight=np.where(y[tr] == 1, self.w, 1.0))
                pk.append(self._prior_correct(mm.predict_proba(X[fold == k])[:, 1])); models.append(mm)
            oof[fold == k] = np.mean(pk, axis=0)
            print(f"[DEmP2026]   {self.kind} model {k + 1}/{nf} trained" + (f" ({nb} bags, {int(np.median([mm.n_iter_ for mm in models[-nb:]]))} iterations)" if nb > 1 else ""))
        ic = s.imag_col
        mi = X[:, ic] if X.shape[1] > ic else np.full(len(y), np.nan)
        lines = []
        for lo, hi in ((0, 20), (20, 21), (21, 22), (22, 23), (23, 24), (24, 99)):
            sel = (mi >= lo) & (mi < hi) & fit
            st = sel & (y == 1)
            txt = f"i {lo}-{hi}: {self.kind}s {int(st.sum()):7d}  others {int((sel & (y == 0)).sum()):8d}"
            for thr in (0.5, 0.2, 0.05):
                cl = sel & (oof > thr)
                comp = (cl & (y == 1)).sum() / max(st.sum(), 1); pur = (cl & (y == 1)).sum() / max(cl.sum(), 1)
                txt += f" | P>{thr}: completeness {comp:.3f} purity {pur:.3f}"
            lines.append(txt)
        for l in lines:
            print("[DEmP2026]   " + l)
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(y[fit], oof[fit]); lines.append(f"out-of-fold AUC {auc:.4f}")
            print(f"[DEmP2026]   out-of-fold AUC {auc:.4f}")
        except Exception:
            pass
        blob = dict(models=models, oof=oof, ids=ids, y=y, fit_mask=fit, report=lines, weight=self.w)
        mp = self._mag_prior(mi, y, fit) if self.kind == 'star' else None
        if mp:
            blob.update(mag_prior=mp, imag=mi)
            print(f"[DEmP2026]   magnitude prior ({self.c['mag_prior']['file']}): {len(mp['i'])} bins, from i = {mp['min_mag']:g}")
        return self._add_isotonic(blob)

    def predict(self, X_raw, ids):
        blob = self.train()
        X = nan_sentinel(X_raw); p = np.empty(len(X))
        for s0 in range(0, len(X), 200000):
            e0 = min(len(X), s0 + 200000)
            p[s0:e0] = np.mean([self._prior_correct(mm.predict_proba(X[s0:e0])[:, 1]) for mm in blob['models']], axis=0)
        pos = {g: i for i, g in enumerate(blob['ids'])}
        j = np.array([pos.get(g, -1) for g in ids]); hit = j >= 0
        p[hit] = blob['oof'][j[hit]]
        ic = self.s.imag_col
        p = blob['iso'].predict(self._apply_prior(blob, p, X[:, ic] if X.shape[1] > ic else np.full(len(X), np.nan)))
        print(f"[DEmP2026] {self.label} computed for {len(p):,} targets ({int(hit.sum()):,} with out-of-fold values); "
              f"{self.label} > 0.5: {int((p > 0.5).sum()):,}")
        return p
