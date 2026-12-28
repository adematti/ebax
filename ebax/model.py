"""The whole calculation, for one set of wavenumbers."""
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from .background import CONTENTS, Background, primordial_spectrum
from .grid import LNA, interpolate
from .harmonic import LineOfSight, Sampling
from .interpolation import PiecewiseChebyshev, extrapolate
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
    wavenumbers: PiecewiseChebyshev = field(default=None, metadata={'static': True})  # the nodes are those of the perturbations; None if they are k

    def matter_power(self, z=0., massive_neutrinos=True):
        """Linear power spectrum of matter at the wavenumbers of the model, in Mpc^3, of shape (len(z), len(k)).

        massive_neutrinos : whether matter includes them, or only cdm and baryons.
        """
        return 2. * np.pi**2 / self.k**3 * primordial_spectrum(self.params, self.k) * self.contrasts(z)['delta_m' if massive_neutrinos else 'delta_cb']**2

    def contrasts(self, z=0., k=None):
        """Perturbations at the wavenumbers of the model, for a unit curvature perturbation, each of shape (len(z), len(k)).

        k : other wavenumbers in 1/Mpc, if perturbations are interpolated. Beyond the last node, contrasts are linear functions of ln(k), like the growth of cold dark
        matter during radiation domination.

        delta_cdm, delta_b, delta_cb, delta_ncdm, delta_m : density contrasts of cdm, baryons, both, massive neutrinos, and all of them, in the synchronous gauge.
        theta_cdm, theta_b, theta_cb : divergences of the velocities in the Newtonian gauge, divided by the conformal Hubble rate.
        """
        densities, massive_neutrinos = self.background.densities, self.background.massive_neutrinos
        lna = -jnp.log1p(jnp.atleast_1d(jnp.asarray(z, dtype='f8')))
        perturbations = self.perturbations.at(lna)
        baryons = interpolate(lna, LNA, densities['baryon'] / (densities['baryon'] + densities['cdm']))[:, None]
        contrasts = {name: perturbations[name] for name in ['delta_cdm', 'delta_b']} | {'theta_cdm': perturbations['velocity_cdm']}
        nodes, k = self.k if self.wavenumbers is None else self.background.from_grid(self.wavenumbers.nodes), self.k if k is None else k
        contrasts['theta_b'] = nodes / interpolate(lna, LNA, self.background.aH)[:, None] * perturbations['velocity_b']
        contrasts |= {f'{name}_cb': (1. - baryons) * contrasts[f'{name}_cdm'] + baryons * contrasts[f'{name}_b'] for name in ['delta', 'theta']}
        if massive_neutrinos is None: contrasts['delta_m'] = contrasts['delta_cb']
        else:
            cdm_baryon, massive, massless = (interpolate(lna, LNA, density)[:, None] for density in
                                             [densities['cdm'] + densities['baryon'], densities['massive_neutrino'], massive_neutrinos.density_massless])
            perturbation = massless * perturbations['delta_ncdm']
            contrasts |= {'delta_ncdm': perturbation / massive, 'delta_m': (cdm_baryon * contrasts['delta_cb'] + perturbation) / (cdm_baryon + massive)}
        if self.wavenumbers is None: return contrasts

        def shape(k):
            """That of contrasts, approximately, for the accuracy at small k: they are proportional to the Laplacian of the potential, plus 3 K times it."""
            square = k**2 - 3. * self.background.curvature
            return square / (square + 0.015**2)

        matrices = self.wavenumbers.matrices(self.background.to_grid(k))
        return {name: jnp.where(k > self.wavenumbers.nodes[-1], extrapolate(k, self.wavenumbers.nodes, values), self.wavenumbers.product(matrices, (values / shape(nodes)).T).T * shape(k)) for name, values in contrasts.items()}


class Model:
    """Function of the cosmological parameters that returns a :class:`Solution`. It can be compiled with ``jax.jit`` and batched with ``jax.vmap``.

    The time steps are chosen here, with error control, for a fiducial cosmology and variations around it.

    Parameters
    ----------
    k : array, optional
        Wavenumbers in 1/Mpc. With ``ell_max``, perturbations are integrated for those of the CMB, up to the largest k, and interpolated.
    fiducial : dict, optional
        Cosmological parameters that differ from ``background.CONTENTS[content].parameters``.
    variations : list of dict, optional
        Other cosmologies for which the time steps are also short enough: parameters that differ from the fiducial ones. The default is ``background.CONTENTS[content].variations``.
    content : str, optional
        'minimal' for massless neutrinos and a cosmological constant, 'extended' for massive neutrinos and dark energy, or another one of ``background.CONTENTS``.
    dark_energy : callable, optional
        Density of dark energy relative to today, function of the dictionary of parameters and of ln(a). It must be smooth, but can cross 0, and depend on parameters
        that are only given in ``fiducial``. The default is that of the content: for most of them, the equation of state is w0_fld + wa_fld (1 - a).
    tolerance : float, optional
        Relative tolerance on the perturbations.
    precision : str, optional
        'standard' or 'double'.
    ell_max : int, optional
        Largest multipole of the CMB spectra of :meth:`cmb`, which are not available without it.
    lensing : bool, optional
        Whether :meth:`cmb` also returns the lensed spectra.
    sampling : Sampling, optional
        Precision of the CMB spectra.
    clip : bool, default=False
        Where the theory has no solution, by ``solution.background.diagnostics['violation']`` > 0, give the spectra of another theory, that has one, instead of nan.
    """
    def __init__(self, k=np.geomspace(1e-3, 10., 100), fiducial=None, variations=None, content='minimal', dark_energy=None, tolerance=1e-3, precision='standard', switches=PhaseSwitches(),
                 ell_max=None, lensing=True, sampling=Sampling(), clip=False):
        if not jax.config.jax_enable_x64: raise RuntimeError("ebax needs jax.config.update('jax_enable_x64', True)")
        fiducial = fiducial or {}
        self.content, self.dark_energy, self.fiducial = content, dark_energy, CONTENTS[content].parameters
        if dark_energy is not None: self.fiducial = self.fiducial | fiducial
        self.fiducial = self.update(fiducial)
        self.precision, self.clip = precision, clip
        background = Background.compute(self.fiducial, content, dark_energy)
        self.recombination_steps = recombination_steps(self.fiducial, background)
        thermodynamics = Thermodynamics.compute(self.fiducial, background, self.recombination_steps)
        others = []
        for params in CONTENTS[content].variations if variations is None else variations:
            params = self.update(params)
            others.append((other := Background.compute(params, content, dark_energy), Thermodynamics.compute(params, other, self.recombination_steps)))
        self.k, self.line_of_sight, self.lensed_spectra = np.asarray(k, dtype='f8'), None, None
        if ell_max is not None:
            ell_max_unlensed = ell_max + sampling.ell_margin * lensing
            if ell_max > 12000. * sampling.k_edges[-1]: raise ValueError(f'multipoles up to {ell_max} need larger wavenumbers: increase the last one of sampling.k_edges')
            self.line_of_sight = LineOfSight(ell_max_unlensed, background, thermodynamics, sampling, k_max=self.k.max(), precision=precision)
            if lensing: self.lensed_spectra = LensedSpectra(ell_max, self.line_of_sight.multipoles)
            k = self.line_of_sight.wavenumbers.nodes
            tolerance = np.where(k > max(sampling.k_edges[-1], self.k.max()), sampling.tolerance_lensing, tolerance)
        self.grid = StepGrid(k, background, thermodynamics, variations=others, tolerance=tolerance, switches=switches, interpolated=ell_max is not None, resolution=CONTENTS[content].resolution)

    def update(self, params):
        """All parameters, from those that differ from the fiducial ones."""
        unknown = set(params) - set(self.fiducial)
        if unknown: raise ValueError(f'unknown parameters {sorted(unknown)}; expected some of {list(self.fiducial)}')
        return self.fiducial | params

    def __call__(self, params):
        params = self.update(params)
        background = Background.compute(params, self.content, self.dark_energy)
        thermodynamics = Thermodynamics.compute(params, background, self.recombination_steps)
        perturbations = Perturbations.compute(background, thermodynamics, self.grid, precision=self.precision, clip=self.clip)
        return Solution(params, jnp.asarray(self.k), background, thermodynamics, perturbations, None if self.line_of_sight is None else self.line_of_sight.wavenumbers)

    def cmb(self, solution, boost=None):
        """Power spectra C_l of the CMB, without units, for multipoles from 2: 'unlensed' ('tt', 'ee', 'te', and the lensing potential 'pp') and, with ``lensing``, 'lensed' ('tt', 'ee', 'te', 'bb').

        boost : function of the wavenumber (1/Mpc) and the redshift, optional: ratio of the non-linear matter power spectrum to the linear one, for lensing.
        """
        if self.line_of_sight is None: raise ValueError('ell_max is required for the spectra of the CMB')
        unlensed = self.line_of_sight(solution.params, solution.background, solution.thermodynamics, solution.perturbations, boost=boost)
        return {'unlensed': unlensed} | ({'lensed': self.lensed_spectra(unlensed)} if self.lensed_spectra is not None else {})
