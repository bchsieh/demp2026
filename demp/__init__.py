"""DEmP2026 (Bau-Ching Hsieh, ASIAA): photo-z PDzs from an ensemble of engression networks (demp.stonet) with PIT calibration,
30-quantile PDz output and point estimates (demp.core); P_STAR / P_QSO from gradient-boosting classifiers (demp.classifiers).  Shared core of
the standalone runner (run_demp.py) and the RAIL plugin (rail_demp)."""
import os
import subprocess

__version__ = '1.1.0'


def git_commit():
    """Commit of the repository this package is imported from ('+dirty' when it has uncommitted changes), or 'unknown' (also when
    the directory above the package holds no .git entry, e.g. after pip install)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.exists(os.path.join(root, '.git')):
        return 'unknown'
    try:
        c = subprocess.run(['git', '-C', root, 'rev-parse', '--short=12', 'HEAD'], capture_output=True, text=True, timeout=10).stdout.strip()
        d = subprocess.run(['git', '-C', root, 'status', '--porcelain', '--untracked-files=no', '--', 'demp', 'demp_lsst', 'run_demp.py', 'rail_demp'],
                           capture_output=True, text=True, timeout=10).stdout.strip()
        return (c + ('+dirty' if d else '')) if c else 'unknown'
    except Exception:
        return 'unknown'


def provenance(config_path=None):
    """FITS header keywords recording the code version, commit and config file."""
    h = {'DEMPVER': (__version__, 'DEmP version'), 'DEMPGIT': (git_commit(), 'DEmP git commit')}
    if config_path:
        h['DEMPCFG'] = (os.path.basename(config_path)[:68], 'DEmP config file')
    return h
