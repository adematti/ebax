"""An Einstein-Boltzmann code in JAX, with compiled CPU and CUDA solvers.

Modules follow the steps of the calculation: :mod:`background`, :mod:`thermodynamics`, :mod:`perturbations`. :class:`model.Model` chains them.
"""
from .model import Model
