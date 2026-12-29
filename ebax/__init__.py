"""An Einstein-Boltzmann code in JAX, with compiled CPU and CUDA solvers.

Modules have the names and the order of those of CLASS: :mod:`background`, :mod:`thermodynamics`, :mod:`primordial`, :mod:`perturbations`, :mod:`fourier`, :mod:`harmonic` and :mod:`lensing`.
:class:`engine.Engine` chains them, for one of the cosmological models of :mod:`models`.
"""
from .engine import Engine
from .models import MODELS
