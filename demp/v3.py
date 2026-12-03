"""Name of demp.core in version 1.0.0, kept so that `from demp import v3` still works."""
import sys

from demp import core

sys.modules[__name__] = core
