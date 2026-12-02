"""rail_demp - DEmP2026 photo-z as RAIL stages (DEmP3Informer, DEmP3Estimator; also exported as DEmPInformer / DEmPEstimator) on the shared
core demp/; decode() turns the estimator's qp.quant ensembles into binned PDzs with the DEmP decoder.  Same version number as demp."""
from demp import __version__
from .stages3 import DEmP3Informer, DEmP3Estimator, decode

DEmPInformer, DEmPEstimator = DEmP3Informer, DEmP3Estimator

__all__ = ["DEmP3Informer", "DEmP3Estimator", "DEmPInformer", "DEmPEstimator", "decode", "__version__"]
