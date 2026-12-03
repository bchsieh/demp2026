# DEmP2026

DEmP2026 estimates photometric redshifts. For every object it gives a calibrated redshift probability distribution (PDz) and point
estimates. An ensemble of engression networks learns the distribution of redshift given the photometry. A calibration of the
probability integral transform (PIT) then makes the PDz statistically reliable, so that, for example, the 68 % interval contains the
true redshift for 68 % of the objects. Each PDz is stored compactly as 30 quantiles (60 bytes per object).

The method is described in Hsieh (2026), arXiv:[2611.35439](https://arxiv.org/abs/2611.35439). Please cite this paper when you use the
code.

The package contains:

| Path | Content |
|---|---|
| `demp/` | the core: training, PDz, calibration, point estimates (`demp.core`), the networks (`demp.stonet`, `demp.student`), the 30-quantile format (`demp.quantiles`), out-of-distribution broadening (`demp.ood`), star / QSO classifiers (`demp.classifiers`) |
| `demp_lsst/` | the input columns from the Rubin Object table (`demp_lsst.features`); `LSST6_v1`, the 77-column layout of `demp_lsst.features`, is the default of the configuration |
| `rail_demp/` | RAIL stages `DEmPInformer` and `DEmPEstimator`, with `qp` output |
| `run_demp.py` | standalone runner for FITS catalogs (command `demp-run`) |
| `tests/` | tests on a small synthetic catalog |

The RAIL stages and the standalone runner call the same core code and give identical results for the same configuration and the same
objects in the same order. Two inputs are set differently in RAIL: the unlabeled objects for the students come from the stage option
`unlabeled_file` instead of `data.unlabeled_files`, and `data.group_column` is not used by the RAIL informer (its folds are not grouped).

## Installation

```
pip install "demp2026[rail] @ git+https://github.com/bchsieh/demp2026"
```

Without `[rail]` only the core and the standalone runner are installed. Reading Rubin parquet files as in the example below needs
`pyarrow` and `pandas` (extra `[lsst]`). PyTorch is required. DEmP2026 runs on the CPU by default; GPUs
(CUDA or ROCm builds of PyTorch) are optional and give the same results up to float rounding.

## Usage

### RAIL

```python
import rail_demp

inform = rail_demp.DEmPInformer.make_stage(name='inform_demp', demp_config='config.yaml', model='demp_model.pkl',
                                           hdf5_groupname='', redshift_col='zspec')
inform.inform(training_table)
estimate = rail_demp.DEmPEstimator.make_stage(name='estimate_demp', demp_config='config.yaml', model='demp_model.pkl',
                                              hdf5_groupname='', output='demp_pdz.hdf5')
ensemble = estimate.estimate(target_table).data
```

The input tables have the columns `mag0 ... magN-1` and `err0 ... errN-1` (or the names given by `mag_cols` / `err_cols`) and `id`.
The output is a `qp` ensemble with the 30 quantiles of each PDz plus ancillary columns: `id`, `zmode`, `zmean`, `zmedian`, `zbest`
and every `PHOTOZ_*` column listed below. `rail_demp.decode(ensemble, edges)` turns the ensemble into PDz on a redshift grid (default
bins 0, 0.01, ..., 8).

### Library

```python
from demp import core

model = core.train_model(config, X, E, z, work_dir='work_model1')   # X: (N, n_mag) magnitudes, E: errors, z: true redshifts
core.set_train_ids(model, train_ids)                         # training objects among the targets then get their out-of-fold PDz
core.save(model, 'model.pt')
out = core.estimate(model, X_target, E_target, 0, ids=target_ids)
```

`work_dir` holds intermediate files; use a fresh directory for every model. `out['cal']` is the calibrated PDz on the grid of
`pdz.z_min ... z_max`, `out['q30']` the 30-quantile codes and `out['point']` a dict of point estimates; `demp.pointest.COLUMNS` maps
its keys (`zmean`, `zmode`, `zmed`, `zbest`, `zmc`, ...) to the catalog column names.

### Standalone runner

```
demp-run config.yaml [--gpus 0,1] [--targets targets.fits ...] [--out-cat CAT] [--out-pdzq Q30] [--out-dir DIR]
```

The runner trains the model (or loads it if `output.model_file` exists) and writes a catalog of point estimates and a file with the
30-quantile PDz of every object. A minimal configuration (file names relative to the directory of the configuration):

```yaml
data:
  train_files: [train.fits]        # FITS tables (HDU 1) with mag0 ... magN-1, err0 ... errN-1, id and zspec
  target_files: [targets.fits]     # same columns without zspec (or give --targets)
  # unlabeled_files: [unlab.fits]  # optional, only with student.enabled
  # mag_prefix: mag                # column names, defaults shown
  # err_prefix: err
  # id_column: id
  # z_column: zspec
output:
  model_file: model.pt             # trained when missing, else loaded
  catalog: photoz.fits             # point estimates (or --out-cat)
  pdzq: pdz_q30.fits               # 30-quantile PDz (or --out-pdzq)
```

`--out-dir DIR` instead writes one catalog and one PDz file per target file into `DIR`.

P_STAR and P_QSO come from optional gradient-boosting classifiers (on the CPU):

```yaml
star_classifier:
  enabled: true
  star_files: [stars.fits]         # stars, same columns as the training files
  models_file: star_classifier.joblib   # loaded when present, else trained and saved (default: <kind>_classifier.joblib)
qso_classifier:
  enabled: true
  star_files: [stars.fits]
  catalog_files: [specz_types.fits]     # spectroscopic object types, matched to the training objects by id
  catalog_id_column: object_id          # defaults shown; types separated by '/', 'Q' = QSO
  catalog_type_column: object_type
  models_file: qso_classifier.joblib
```

## Configuration

All settings are given in a YAML file (or a dict). Missing entries take the defaults in `demp.core.DEFAULTS`. The defaults assume the
77 columns built from the Rubin Object table:

```python
import pyarrow.parquet as pq
from demp_lsst import features

table = pq.read_table('object_tract.parquet', columns=features.columns()).to_pandas()
mag, err = features.build(table)                           # (N, 77) each, extinction corrected, -99 = missing
```

For other inputs the input columns have to be described:

```yaml
features:
  n_mag: 11                      # number of photometry columns (magnitudes, colors, ...); missing values < -50 (e.g. -99)
  err_columns: [0, 1, 2, 3, 4, 5]  # columns that have errors (their log10 is a network input)
  imag_column: 3                 # the i-band magnitude column
  aug_mode: independent          # noise augmentation: each column of err_columns perturbed by its own error
ood:
  columns: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]   # input columns of the out-of-distribution distance (default: the first 16)
```

The defaults are the configuration of the DEmP2026 catalogs: 30 engression networks of 8 x 1024 units (10 folds x 3 networks,
cross-fitted calibration in 8 magnitude bins) trained with noise augmentation and band hiding, and 30 student networks of the same
size that give the 30 quantiles of each PDz directly.
`tests/test_demp.py` contains a shrunk configuration that trains in about a minute.

## Outputs

Point estimates (from the calibrated PDz): `PHOTOZ_MEAN`, `PHOTOZ_MEDIAN`, `PHOTOZ_MODE`, `PHOTOZ_BEST` (minimizes the expected risk),
`PHOTOZ_MC` (a random draw); for MEAN, MEDIAN, MODE and BEST also `PHOTOZ_STD_*`, `PHOTOZ_CONF_*` (probability within
+-0.03 (1 + z)) and `PHOTOZ_RISK_*`;
the 68 % and 95 % intervals `PHOTOZ_ERR68_MIN / MAX` and `PHOTOZ_ERR95_MIN / MAX`. With out-of-distribution broadening (default),
also `PHOTOZ_KNN_DIST` and `PHOTOZ_OOD`; with the classifiers enabled, `P_STAR` and `P_QSO`.

PDz: 30 quantiles at the Gaussian levels Phi(s), s = -3 ... 3 in 30 equal steps, stored as uint16 codes over the redshift range of the
file (`z = QZLO + code / 65535 (QZHI - QZLO)`). `demp.quantiles.read(file)` returns the ids and the PDz rebuilt with a monotone cubic
(PCHIP) CDF through the quantiles, using the range stored in the file (`full=True` for the whole range, otherwise bins 0 ... 6 plus the
probability above 6). `demp.quantiles.decode(codes, zlo, zhi)` does the same for codes in memory: give it the range of the file,
`(zlo, zhi) = demp.quantiles.file_range(header)`, since its defaults are the fixed range -0.005 ... 6.005. The same format is proposed for `qp` as the `demp_quant`
parameterization.

## Tests

```
git clone https://github.com/bchsieh/demp2026 && cd demp2026 && pip install ".[rail,test]" && pytest
```

## Versions

1.1.0: `demp.v3` renamed `demp.core`, and the RAIL stages `DEmP3Informer` / `DEmP3Estimator` renamed `DEmPInformer` /
`DEmPEstimator`; the old names still work in Python. Results are identical to 1.0.0.

## License

MIT, copyright Bau-Ching Hsieh. See `LICENSE`.
