"""run_demp.py - standalone DEmP2026 run (engression ensemble + PIT calibration; demp/core.py).

  python run_demp.py config.yaml [--gpus 0,1,2] [--train-only] [--targets F ...] [--out-cat CAT] [--out-pdzq Q30] [--out-dir DIR]
                     [--tree-cache N]

The model (output.model_file, relative to the config's directory) is trained from data.train_files when it does not exist, else loaded.
Input FITS tables (HDU 1): columns <data.mag_prefix>k and <data.err_prefix>k, k = 0 ... features.n_mag - 1 (defaults mag, err),
data.id_column (default id) and, in the training files, data.z_column (default zspec); data.unlabeled_files (optional, students
only); data.group_column (optional): rows with the same value share their cross-fitting fold.  File entries are relative to the config's
directory.
Then every target file (data.target_files, or --targets) is estimated in blocks of 20000 objects; outputs: the catalog (output.catalog
or --out-cat; ID + PHOTOZ_*, from the calibrated PDz) and the 30-quantile PDz file (output.pdzq or --out-pdzq; QUANT30G16R, calibrated
PDz), with the DEmP version, git commit and config file in the headers.
CPU by default; --gpus uses those GPUs (training: one network per GPU in parallel; estimation: the first GPU).
P_STAR / P_QSO (config sections star_classifier / qso_classifier, enabled: true): gradient-boosting classifiers (demp.classifiers,
CPU), loaded from their models_file or trained; catalog columns only.
ood.enabled (demp.ood): broadened PDz for objects far from the training set + catalog columns PHOTOZ_KNN_DIST, PHOTOZ_OOD.
--out-dir DIR: every target file estimated on its own, as a run with that file alone, into DIR/cat_<name>.fits
(+ DIR/PDzQ30_<name>.fits), with the model, networks and ood tree cache kept between files; finished files are skipped (restart).
--tree-cache N: keep N ood pattern k-d trees (the model's ood.tree_cache, default 64) - speed only, the trees are exact; raise it when
the targets have many more missing patterns than that (otherwise most trees are rebuilt in every block)."""
import argparse
import os
import time
import numpy as np
import yaml
from astropy.io import fits

import demp
from demp import core, pointest
from demp import quantiles as dq


def read(files, d, need_z):
    """(X, E, ids, z) from FITS tables with columns <mag_prefix>k, <err_prefix>k, id, z"""
    X, E, I, Z = [], [], [], []
    for f in files:
        t = fits.getdata(f, 1)
        X.append(np.column_stack([np.asarray(t[f"{d['mag_prefix']}{k}"], np.float64) for k in range(d['n_columns'])]))
        E.append(np.column_stack([np.asarray(t[f"{d['err_prefix']}{k}"], np.float64) for k in range(d['n_columns'])]))
        I.append(np.asarray(t[d['id_column']]).astype(np.int64))
        if need_z:
            Z.append(np.asarray(t[d['z_column']], np.float64))
    return np.vstack(X), np.vstack(E), np.concatenate(I), (np.concatenate(Z) if need_z else None)


def read_groups(files, d):
    """data.group_column: the group id of every training row (rows of a file without the column: their own id)"""
    G = []
    for f in files:
        t = fits.getdata(f, 1); c = d['group_column'] if d['group_column'] in t.columns.names else d['id_column']
        G.append(np.asarray(t[c]).astype(np.int64))
    return np.concatenate(G)


def write_q30(codes, ids, edges, path, prov):
    hd = fits.BinTableHDU.from_columns([fits.Column(name='ID', format='K', array=ids),
                                        fits.Column(name='PDF_Q', format='30I', bzero=32768, array=codes)], name='DATA')
    hd.header['PITCAL'] = (True, 'T = PIT-calibrated PDz')
    hd.header['PDFFMT'] = (dq.FORMAT, '30 quantiles, levels Phi(linspace(-3,3,30))')
    hd.header['QZLO'] = (float(edges[0]), 'z = QZLO + PDF_Q / QSCALE * (QZHI - QZLO)'); hd.header['QZHI'] = float(edges[-1])
    hd.header['QSCALE'] = dq.SCALE
    for k, v in prov.items():
        hd.header[k] = v
    hl = fits.BinTableHDU.from_columns([fits.Column(name='LEVEL', format='D', array=dq.LEVELS)], name='LEVELS')
    fits.HDUList([fits.PrimaryHDU(), hd, hl]).writeto(path, overwrite=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config'); ap.add_argument('--gpus', default='')
    ap.add_argument('--train-only', action='store_true'); ap.add_argument('--targets', nargs='*')
    ap.add_argument('--out-cat'); ap.add_argument('--out-pdzq')
    ap.add_argument('--out-dir', help='estimate every target file on its own: DIR/cat_<name>.fits + DIR/PDzQ30_<name>.fits, existing skipped')
    ap.add_argument('--tree-cache', type=int, default=0, help='ood: keep this many pattern k-d trees (speed only; same results)')
    a = ap.parse_args()
    cfg = core.settings(yaml.safe_load(open(a.config))); base = os.path.dirname(os.path.abspath(a.config))
    pth = lambda f: f if os.path.isabs(f) else os.path.join(base, f)
    d = dict(dict(core.DATA_COLUMNS, n_columns=cfg['features']['n_mag']), **cfg['data'])
    devices = [f'cuda:{g}' for g in a.gpus.split(',')] if a.gpus else ['cpu']
    prov = demp.provenance(a.config); t0 = time.time()
    log = lambda s: print(f'[{time.time() - t0:8.1f}s] {s}', flush=True)
    log(f"DEmP2026 {demp.__version__} ({demp.git_commit()}), devices {devices}")
    mf = pth(cfg['output']['model_file'])
    if os.path.exists(mf):
        model = core.load(mf); log(f'model loaded: {mf}')
        if a.tree_cache and 'eff' in model.get('ood', {}):
            model['ood']['eff']['tree_cache'] = a.tree_cache
    else:
        X, E, Itr, z = read([pth(f) for f in d['train_files']], d, True)
        Xu = Eu = None
        if cfg['student'].get('enabled') and d.get('unlabeled_files'):            # unlabeled objects of the same fields
            Xu, Eu, _, _ = read([pth(f) for f in d['unlabeled_files']], d, False); log(f'{len(Xu):,} unlabeled objects for the students')
        grp = read_groups([pth(f) for f in d['train_files']], d) if d.get('group_column') else None
        model = core.train_model(cfg, X, E, z, devices, work_dir=os.path.dirname(mf), log=log, Xu=Xu, Eu=Eu, groups=grp)
        core.set_train_ids(model, Itr)
        core.save(model, mf); log(f'model written: {mf}')
    if 'ood' in model:
        prov['OODBRD'] = (True, 'PDz broadened by kNN distance (demp.ood); MEAN/MODE/MEDIAN/BEST before it')
    from demp.classifiers import TypeClassifier
    cs = core.ClassifierSettings(cfg, pth, [pth(f) for f in d['train_files']])
    clf = [c for c in (TypeClassifier(cs, 'star'), TypeClassifier(cs, 'qso')) if c.on]
    for c in clf:
        if not os.path.exists(c.file):
            Xg, _, Ig, _ = read([pth(f) for f in d['train_files']], d, False)
            c.train(Xg, Ig); log(f'{c.label} classifier trained: {c.file}')
    if a.train_only:
        return
    import torch
    torch.set_num_threads(int(cfg['compute']['threads']))
    nets = core.build_nets(model, devices[0])
    targets = a.targets or [pth(f) for f in d['target_files']]
    if not a.out_dir:
        X, E, ids, _ = read(targets, d, False)
        estimate_write(model, X, E, ids, devices[0], nets, clf, prov, a.out_cat or pth(cfg['output']['catalog']),
                       a.out_pdzq or pth(cfg['output']['pdzq']), log)
        return
    os.makedirs(a.out_dir, exist_ok=True)                   # --out-dir: every target file on its own (rows numbered from 0 in each, as
    for k, f in enumerate(targets):                         # a run with that file alone); model, networks and tree cache kept
        stem = os.path.splitext(os.path.basename(f))[0]
        oc = os.path.join(a.out_dir, f'cat_{stem}.fits'); oq = os.path.join(a.out_dir, f'PDzQ30_{stem}.fits')
        if os.path.exists(oc) and os.path.exists(oq):
            log(f'[{k + 1} / {len(targets)}] {stem}: outputs exist, skipped'); continue
        X, E, ids, _ = read([f], d, False); log(f'[{k + 1} / {len(targets)}] {stem}: {len(ids):,} objects')
        estimate_write(model, X, E, ids, devices[0], nets, clf, prov, oc + '.part', oq + '.part', log)
        os.replace(oq + '.part', oq)                        # written under .part, renamed when complete: a restart redoes partial files
        os.replace(oc + '.part', oc)


def estimate_write(model, X, E, ids, device, nets, clf, prov, out_cat, out_q, log):
    """estimate the objects (X, E, ids) in blocks of 20000 and write the catalog (+ P_STAR / P_QSO) and the Q30 file"""
    ze = core.grid(model['cfg']['pdz'])[1]; B = 20000
    codes = np.empty((len(ids), dq.NQ), np.uint16); pts = []; noof = 0

    def collect(s, r):
        nonlocal noof
        noof += r['n_oof']; pts.append(r['point'])
        codes[s:s + B] = r['q30']
        log(f'{min(s + B, len(ids)):,} / {len(ids):,} objects')
    if device == 'cpu':
        for s in range(0, len(ids), B):
            collect(s, core.estimate(model, X[s:s + B], E[s:s + B], s, device, nets, ids[s:s + B]))
    else:                                                    # GPU: the CPU part of block k runs while the networks do block k + 1
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as pool:
            prev = None
            for s in range(0, len(ids), B):
                p = core.estimate_raw(model, X[s:s + B], E[s:s + B], s, device, nets, ids[s:s + B])
                if prev is not None:
                    collect(prev[0], prev[1].result())
                prev = (s, pool.submit(core.estimate_finish, model, X[s:s + B], s, *p, device=device))
            if prev is not None:
                collect(prev[0], prev[1].result())
    pt = {k: np.concatenate([p[k] for p in pts]).astype(np.float32) for k in pointest.RED_KEYS}
    pt.update({k: np.concatenate([p[k] for p in pts]) for _, k, _ in pointest.OOD_COLUMNS if k in pts[0]})
    cat = pointest.catalog_hdu(pt, ids); cat.header.update(core.CAT_HEADER)
    if clf:
        cols = [fits.Column(name=c.label, format='E', array=c.predict(X, ids).astype(np.float32)) for c in clf]
        cat = fits.BinTableHDU.from_columns(cat.columns + fits.ColDefs(cols)); cat.header.update(core.CAT_HEADER)   # rebuilt table: keep the keywords
    for k, v in prov.items():
        cat.header[k] = v
    fits.HDUList([fits.PrimaryHDU(), cat]).writeto(out_cat, overwrite=True)
    write_q30(codes, ids, ze, out_q, prov)
    log(f'written {out_cat}, {out_q}' + (f'; {noof:,} training objects with out-of-fold PDzs' if 'oof' in model else ''))

if __name__ == '__main__':
    main()
