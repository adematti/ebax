"""The whole calculation, for one set of wavenumbers."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .background import DEFAULT_PARAMETERS, LNA, Background, interpolate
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

    def matter_power(self, z=0., massive_neutrinos=True):
        """Linear power spectrum of matter at the wavenumbers of the model, in Mpc^3, of shape (len(z), len(k)).

        massive_neutrinos : whether matter includes them, or only cdm and baryons.
        """
        params, background = self.params, self.background
        lna = -jnp.log1p(jnp.atleast_1d(jnp.asarray(z, dtype='f8')))
        species = ['cdm', 'baryon']
        weights = [background.densities[name] for name in species]  # of the contrasts
        if massive_neutrinos and background.massive_neutrinos is not None:
            species.append('massive_neutrino')
            weights.append(background.massive_neutrinos.density_massless)
        density = interpolate(lna, LNA, sum(background.densities[name] for name in species))
        weights = jnp.stack([interpolate(lna, LNA, weight) / density for weight in weights], axis=-1)
        delta = jnp.sum(weights[:, None, :] * self.perturbations.at(lna)[..., :len(species)], axis=-1)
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
        Cosmological parameters that differ from ``background.DEFAULT_PARAMETERS[content]``.
    content : str, optional
        'minimal' for massless neutrinos and a cosmological constant, or 'extended' for massive neutrinos and dark energy with a free equation of state.
    tolerance : float, optional
        Relative tolerance on the perturbations.
    precision : str, optional
        'standard' or 'double'.
    """
    def __init__(self, k=np.geomspace(1e-3, 10., 100), fiducial=None, content='minimal', tolerance=1e-4, precision='standard', switches=PhaseSwitches()):
        if not jax.config.jax_enable_x64: raise RuntimeError("ebax needs jax.config.update('jax_enable_x64', True)")
        self.fiducial = DEFAULT_PARAMETERS[content]
        self.fiducial = self.update(fiducial or {})
        self.precision = precision
        background = Background.compute(self.fiducial)
        self.recombination_steps = recombination_steps(self.fiducial, background)
        thermodynamics = Thermodynamics.compute(self.fiducial, background, self.recombination_steps)
        self.grid = StepGrid(k, background, thermodynamics, tolerance=tolerance, switches=switches)

    def update(self, params):
        """All parameters, from those that differ from the fiducial ones."""
        unknown = set(params) - set(self.fiducial)
        if unknown: raise ValueError(f'unknown parameters {sorted(unknown)}; expected some of {list(self.fiducial)}')
        return self.fiducial | params

    def __call__(self, params):
        params = self.update(params)
        background = Background.compute(params)
        thermodynamics = Thermodynamics.compute(params, background, self.recombination_steps)
        perturbations = Perturbations.compute(background, thermodynamics, self.grid, precision=self.precision)
        return Solution(params, jnp.asarray(self.grid.k), background, thermodynamics, perturbations)
