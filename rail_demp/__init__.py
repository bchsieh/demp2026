"""rail_demp - DEmP2026 photo-z as RAIL stages (DEmPInformer, DEmPEstimator) on the shared core demp/; decode() turns the estimator's
qp.quant ensembles into binned PDzs with the DEmP decoder.  Same version number as demp."""
from demp import __version__
from .stages import DEmPInformer, DEmPEstimator, decode

DEmP3Informer, DEmP3Estimator = DEmPInformer, DEmPEstimator      # names in version 1.0.0

__all__ = ["DEmPInformer", "DEmPEstimator", "DEmP3Informer", "DEmP3Estimator", "decode", "__version__"]
