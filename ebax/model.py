"""The whole calculation, for one set of wavenumbers."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .background import DEFAULT_PARAMETERS, Background
from .perturbations import Perturbations, PhaseSwitches, StepGrid
from .thermodynamics import Thermodynamics, recombination_steps


@jax.tree_util.register_dataclass
@dataclass
class Solution:
    params: dict
    k: jax.Array
    background: Background
    thermodynamics: Thermodynamics
    perturbations: Perturbations

    def matter_power(self, z=0.):
        """Linear power spectrum of cdm and baryons at the wavenumbers of the model, in Mpc^3, of shape (len(z), len(k))."""
        params = self.params
        contrast = self.perturbations.at(-jnp.log1p(jnp.asarray(z, dtype='f8')))
        delta = (params['omega_cdm'] * contrast[..., 0] + params['omega_b'] * contrast[..., 1]) / (params['omega_cdm'] + params['omega_b'])
        primordial = params['A_s'] * (self.k / params['k_pivot'])**(params['n_s'] - 1.)
        return 2. * np.pi**2 / self.k**3 * primordial * delta**2


class Model:
    """Function of the cosmological parameters that returns a :class:`Solution`. It can be compiled with ``jax.jit`` and batched with ``jax.vmap``.

    The time steps are chosen here, with error control, for a fiducial cosmology.

    Parameters
    ----------
    k : array, optional
        Wavenumbers in 1/Mpc.
    fiducial : dict, optional
        Cosmological parameters that differ from ``background.DEFAULT_PARAMETERS``.
    tolerance : float, optional
        Relative tolerance on the perturbations.
    precision : str, optional
        'standard' or 'double'.
    """
    def __init__(self, k=np.geomspace(1e-3, 10., 100), fiducial=None, tolerance=1e-4, precision='standard', switches=PhaseSwitches()):
        if not jax.config.jax_enable_x64: raise RuntimeError("ebax needs jax.config.update('jax_enable_x64', True)")
        self.fiducial = DEFAULT_PARAMETERS | (fiducial or {})
        self.precision = precision
        background = Background.compute(self.fiducial)
        self.recombination_steps = recombination_steps(self.fiducial, background)
        thermodynamics = Thermodynamics.compute(self.fiducial, background, self.recombination_steps)
        self.grid = StepGrid(k, background, thermodynamics, tolerance=tolerance, switches=switches)

    def __call__(self, params):
        params = self.fiducial | params
        background = Background.compute(params)
        thermodynamics = Thermodynamics.compute(params, background, self.recombination_steps)
        perturbations = Perturbations.compute(background, thermodynamics, self.grid, precision=self.precision)
        return Solution(params, jnp.asarray(self.grid.k), background, thermodynamics, perturbations)
