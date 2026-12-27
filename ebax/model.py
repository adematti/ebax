"""The whole calculation, for one set of wavenumbers."""
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from .background import DEFAULT_PARAMETERS, LNA, Background, interpolate, primordial_spectrum
from .harmonic import LineOfSight, Sampling
from .interpolation import extrapolate
from .lensing import LensedSpectra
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
    cmb_perturbations: Perturbations = None  # for the wavenumbers of the CMB

    def matter_power(self, z=0., massive_neutrinos=True):
        """Linear power spectrum of matter at the wavenumbers of the model, in Mpc^3, of shape (len(z), len(k)).

        massive_neutrinos : whether matter includes them, or only cdm and baryons.
        """
        return 2. * np.pi**2 / self.k**3 * primordial_spectrum(self.params, self.k) * self.contrasts(z)['delta_m' if massive_neutrinos else 'delta_cb']**2

    def contrasts(self, z=0.):
        """Perturbations at the wavenumbers of the model, for a unit curvature perturbation, each of shape (len(z), len(k)).

        delta_cdm, delta_b, delta_cb, delta_ncdm, delta_m : density contrasts of cdm, baryons, both, massive neutrinos, and all of them, in the synchronous gauge.
        theta_cdm, theta_b, theta_cb : divergences of the velocities in the Newtonian gauge, divided by the conformal Hubble rate.
        """
        densities, massive_neutrinos = self.background.densities, self.background.massive_neutrinos
        lna = -jnp.log1p(jnp.atleast_1d(jnp.asarray(z, dtype='f8')))
        perturbations = self.perturbations.at(lna)
        baryons = self.params['omega_b'] / (self.params['omega_b'] + self.params['omega_cdm'])
        contrasts = {name: perturbations[name] for name in ['delta_cdm', 'delta_b']} | {'theta_cdm': perturbations['velocity_cdm']}
        contrasts['theta_b'] = self.k / interpolate(lna, LNA, self.background.aH)[:, None] * perturbations['velocity_b']
        contrasts |= {f'{name}_cb': (1. - baryons) * contrasts[f'{name}_cdm'] + baryons * contrasts[f'{name}_b'] for name in ['delta', 'theta']}
        if massive_neutrinos is None: return contrasts | {'delta_m': contrasts['delta_cb']}
        cdm_baryon, massive, massless = (interpolate(lna, LNA, density)[:, None] for density in
                                         [densities['cdm'] + densities['baryon'], densities['massive_neutrino'], massive_neutrinos.density_massless])
        perturbation = massless * perturbations['delta_ncdm']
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
        Relative tolerance on the perturbations at these wavenumbers.
    precision : str, optional
        'standard' or 'double'.
    ell_max : int, optional
        Largest multipole of the CMB spectra of :meth:`cmb`, which are not available without it.
    lensing : bool, optional
        Whether :meth:`cmb` also returns the lensed spectra.
    sampling : Sampling, optional
        Precision of the CMB spectra.
    """
    def __init__(self, k=np.geomspace(1e-3, 10., 100), fiducial=None, content='minimal', tolerance=1e-3, precision='standard', switches=PhaseSwitches(),
                 ell_max=None, lensing=True, sampling=Sampling()):
        if not jax.config.jax_enable_x64: raise RuntimeError("ebax needs jax.config.update('jax_enable_x64', True)")
        self.fiducial = DEFAULT_PARAMETERS[content]
        self.fiducial = self.update(fiducial or {})
        self.precision = precision
        background = Background.compute(self.fiducial)
        self.recombination_steps = recombination_steps(self.fiducial, background)
        thermodynamics = Thermodynamics.compute(self.fiducial, background, self.recombination_steps)
        self.k, self.line_of_sight, self.lensed_spectra = np.asarray(k, dtype='f8'), None, None
        if ell_max is not None:
            ell_max_unlensed = ell_max + sampling.ell_margin * lensing
            if ell_max > 12000. * sampling.k_edges[-1]: raise ValueError(f'multipoles up to {ell_max} need larger wavenumbers: increase the last one of sampling.k_edges')
            self.line_of_sight = LineOfSight(ell_max_unlensed, background, thermodynamics, sampling)
            if lensing: self.lensed_spectra = LensedSpectra(ell_max, ell_max_unlensed)
            nodes = self.line_of_sight.wavenumbers.nodes
            k = np.concatenate([self.k, nodes])
            tolerance = np.concatenate([np.full(len(self.k), tolerance), np.where(nodes > sampling.k_edges[-1], sampling.tolerance_lensing, sampling.tolerance)])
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
        size = len(self.k)
        matter, cmb = jax.tree.map(lambda array: array[:size], perturbations), jax.tree.map(lambda array: array[size:], perturbations)
        return Solution(params, jnp.asarray(self.k), background, thermodynamics, matter, cmb if self.line_of_sight is not None else None)

    def lensing_contrasts(self, solution, k, z):
        """Density contrasts 'delta_m' and 'delta_cb', of shape (len(k), len(z)), from the wavenumbers of the CMB, for the non-linear corrections to lensing.

        k : wavenumbers in 1/Mpc, of any size: at large ones, contrasts are linear functions of ln(k), like the growth of cold dark matter during radiation domination.
        """
        wavenumbers = self.line_of_sight.wavenumbers
        contrasts, matrix, k = replace(solution, k=wavenumbers.nodes, perturbations=solution.cmb_perturbations).contrasts(z), wavenumbers.matrix(k), k[:, None]
        return {name: jnp.where(k > wavenumbers.nodes[-1], extrapolate(k, wavenumbers.nodes, contrasts[name]), matrix @ contrasts[name].T) for name in ['delta_m', 'delta_cb']}

    def cmb(self, solution, boost=None):
        """Power spectra C_l of the CMB, without units, for multipoles from 2: 'unlensed' ('tt', 'ee', 'te', and the lensing potential 'pp') and, with ``lensing``, 'lensed' ('tt', 'ee', 'te', 'bb').

        boost : function of the wavenumber (1/Mpc) and the redshift, optional: ratio of the non-linear matter power spectrum to the linear one, for lensing.
        """
        if self.line_of_sight is None: raise ValueError('ell_max is required for the spectra of the CMB')
        unlensed = self.line_of_sight(solution.params, solution.background, solution.thermodynamics, solution.cmb_perturbations, boost=boost)
        return {'unlensed': unlensed} | ({'lensed': self.lensed_spectra(unlensed)} if self.lensed_spectra is not None else {})
