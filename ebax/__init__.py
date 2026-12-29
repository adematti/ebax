"""Another Einstein-Boltzmann code in JAX, with compiled CPU and CUDA solvers.

Modules have the names and the order of those of CLASS: :mod:`background`, :mod:`thermodynamics`, :mod:`primordial`, :mod:`perturbations`, :mod:`fourier`, :mod:`harmonic` and :mod:`lensing`.
:class:`engine.EbaxEngine` chains them, for one of the cosmological models of :mod:`models`.
"""
from .engine import EbaxEngine
from .models import MODELS
