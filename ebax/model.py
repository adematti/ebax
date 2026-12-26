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
        params = self.params
        primordial = params['A_s'] * (self.k / params['k_pivot'])**(params['n_s'] - 1.)
        return 2. * np.pi**2 / self.k**3 * primordial * self.contrasts(z)['delta_m' if massive_neutrinos else 'delta_cb']**2

    def contrasts(self, z=0.):
        """Perturbations at the wavenumbers of the model, for a unit curvature perturbation, each of shape (len(z), len(k)).

        delta_cdm, delta_b, delta_cb, delta_ncdm, delta_m : density contrasts of cdm, baryons, both, massive neutrinos, and all of them, in the synchronous gauge.
        theta_cdm, theta_b, theta_cb : divergences of the velocities in the Newtonian gauge, divided by the conformal Hubble rate.
        """
        densities, massive_neutrinos = self.background.densities, self.background.massive_neutrinos
        lna = -jnp.log1p(jnp.atleast_1d(jnp.asarray(z, dtype='f8')))
        values, slopes = self.perturbations.at(lna)
        baryons = self.params['omega_b'] / (self.params['omega_b'] + self.params['omega_cdm'])
        contrasts = {'delta_cdm': values[..., 0], 'delta_b': values[..., 1], 'theta_cdm': 3. * slopes[..., 2] - slopes[..., 0], 'theta_b': 3. * slopes[..., 2] - slopes[..., 1]}
        contrasts |= {f'{name}_cb': (1. - baryons) * contrasts[f'{name}_cdm'] + baryons * contrasts[f'{name}_b'] for name in ['delta', 'theta']}
        if massive_neutrinos is None: return contrasts | {'delta_m': contrasts['delta_cb']}
        cdm_baryon, massive, massless = (interpolate(lna, LNA, density)[:, None] for density in
                                         [densities['cdm'] + densities['baryon'], densities['massive_neutrino'], massive_neutrinos.density_massless])
        perturbation = massless * values[..., 3]
        return contrasts | {'delta_ncdm': perturbation / massive, 'delta_m': (cdm_baryon * contrasts['delta_cb'] + perturbation) / (cdm_baryon + massive)}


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
    def __init__(self, k=np.geomspace(1e-3, 10., 100), fiducial=None, content='minimal', tolerance=1e-3, precision='standard', switches=PhaseSwitches()):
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
