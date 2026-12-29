"""The whole calculation, from cosmological parameters to power spectra."""
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from .background import Background
from .fourier import Fourier
from .harmonic import Harmonic, LineOfSight, Sampling
from .interpolation import PiecewiseChebyshev
from .lensing import LensedSpectra
from .models import MODELS
from .perturbations import Perturbations
from .primordial import Primordial
from .steps import PhaseSwitches, StepGrid
from .thermodynamics import Thermodynamics, recombination_steps


@jax.tree_util.register_dataclass
@dataclass
class Solution:
    """What an :class:`Engine` returns for one cosmology, by section. The spectra of the CMB come from :meth:`Engine.harmonic`, as they need the tables of the engine."""
    background: Background
    thermodynamics: Thermodynamics
    primordial: Primordial
    perturbations: Perturbations
    k: jax.Array  # wavenumbers of the power spectra, in 1/Mpc
    interpolator: PiecewiseChebyshev = field(default=None, metadata={'static': True})  # its nodes are the wavenumbers of the perturbations; None if these are k

    @property
    def fourier(self):
        """Transfer functions and matter power spectra."""
        return Fourier(self.k, self.background, self.primordial, self.perturbations, self.interpolator)


class Engine:
    """Function of a dictionary of cosmological parameters that returns a :class:`Solution`. It can be compiled with ``jax.jit``, batched with ``jax.vmap``, and differentiated in reverse mode.

    Everything that does not depend on the parameters is done here, once: the choice of the time steps, with control of the error for a fiducial cosmology and variations around it, and the
    tables of Bessel and Wigner functions for the CMB.

    Parameters
    ----------
    k : array, optional
        Wavenumbers in 1/Mpc. With ``ellmax``, perturbations are integrated for those of the CMB, up to the largest k, and interpolated.
    fiducial : dict, optional
        Cosmological parameters that differ from ``models.MODELS[model].parameters``.
    variations : list of dict, optional
        Other cosmologies for which the time steps are also short enough: parameters that differ from the fiducial ones. The default is ``models.MODELS[model].variations``.
    model : str, optional
        'minimal' for massless neutrinos and a cosmological constant, 'extended' for massive neutrinos and dark energy, or another one of :data:`models.MODELS`.
    dark_energy : callable, optional
        Density of dark energy relative to today, function of the dictionary of parameters and of ln(a). It must be smooth, but can cross 0, and depend on parameters
        that are only given in ``fiducial``. The default is that of the model: for most of them, the equation of state is w0_fld + wa_fld (1 - a).
    tolerance : float, optional
        Relative tolerance on the perturbations.
    precision : str, optional
        'standard' or 'double'.
    switches : PhaseSwitches, optional
        Conditions at which approximations start and end.
    ellmax : int, optional
        Largest multipole of the CMB spectra of :meth:`harmonic`, which are not available without it.
    lensing : bool, optional
        Whether :meth:`harmonic` also returns the lensed spectra.
    sampling : Sampling, optional
        Precision of the CMB spectra.
    clip : bool, optional
        Where the theory has no solution, by ``solution.background.diagnostics['violation']`` > 0, give the spectra of another theory, that has one, instead of nan.
    """
    def __init__(self, k=np.geomspace(1e-3, 10., 100), fiducial=None, variations=None, model='minimal', dark_energy=None, tolerance=1e-3, precision='standard', switches=PhaseSwitches(),
                 ellmax=None, lensing=True, sampling=Sampling(), clip=False):
        if not jax.config.jax_enable_x64: raise RuntimeError("ebax needs jax.config.update('jax_enable_x64', True)")
        self.model, self.dark_energy, self.precision, self.clip = model, dark_energy, precision, clip
        fiducial = fiducial or {}
        self.fiducial = MODELS[model].parameters
        if dark_energy is not None: self.fiducial = self.fiducial | fiducial  # which can have other parameters
        self.fiducial = self.update(fiducial)

        # Background and thermodynamics of the cosmologies for which the steps are chosen
        background = Background.compute(self.fiducial, model, dark_energy)
        self.recombination_steps = recombination_steps(self.fiducial, background)
        thermodynamics = Thermodynamics.compute(self.fiducial, background, self.recombination_steps)
        others = []
        for params in MODELS[model].variations if variations is None else variations:
            params = self.update(params)
            other = Background.compute(params, model, dark_energy)
            others.append((other, Thermodynamics.compute(params, other, self.recombination_steps)))

        # Wavenumbers, and tables for the CMB
        self.k, self.line_of_sight, self.lensed_spectra = np.asarray(k, dtype='f8'), None, None
        if ellmax is not None:
            if ellmax > 12000. * sampling.k_edges[-1]: raise ValueError(f'multipoles up to {ellmax} need larger wavenumbers: increase the last one of sampling.k_edges')
            ellmax_unlensed = ellmax + sampling.ell_margin * lensing
            self.line_of_sight = LineOfSight(ellmax_unlensed, background, thermodynamics, sampling, k_max=self.k.max(), precision=precision)
            if lensing: self.lensed_spectra = LensedSpectra(ellmax, self.line_of_sight.multipoles)
            k = self.line_of_sight.interpolator.nodes
            tolerance = np.where(k > max(sampling.k_edges[-1], self.k.max()), sampling.tolerance_lensing, tolerance)
        self.steps = StepGrid(k, background, thermodynamics, variations=others, tolerance=tolerance, switches=switches, interpolated=ellmax is not None, max_step=MODELS[model].max_step)

    def update(self, params):
        """All parameters, from those that differ from the fiducial ones."""
        unknown = set(params) - set(self.fiducial)
        if unknown: raise ValueError(f'unknown parameters {sorted(unknown)}; expected some of {list(self.fiducial)}')
        return self.fiducial | params

    def __call__(self, params):
        params = self.update(params)
        background = Background.compute(params, self.model, self.dark_energy)
        thermodynamics = Thermodynamics.compute(params, background, self.recombination_steps)
        perturbations = Perturbations.compute(background, thermodynamics, self.steps, precision=self.precision, clip=self.clip)
        interpolator = None if self.line_of_sight is None else self.line_of_sight.interpolator
        return Solution(background, thermodynamics, Primordial.compute(params), perturbations, jnp.asarray(self.k), interpolator)

    def harmonic(self, solution, boost=None):
        """Power spectra of the CMB.

        Parameters
        ----------
        solution : Solution
            What the engine returns.
        boost : callable, optional
            Function of the wavenumber (1/Mpc) and the redshift, ratio of the non-linear matter power spectrum to the linear one, for lensing.

        Returns
        -------
        harmonic : Harmonic
            Spectra before and after lensing, and that of the lensing potential.
        """
        if self.line_of_sight is None: raise ValueError('ellmax is required for the spectra of the CMB')
        unlensed, potential = self.line_of_sight(solution.background, solution.thermodynamics, solution.primordial, solution.perturbations, boost=boost)
        return Harmonic(unlensed, potential, None if self.lensed_spectra is None else self.lensed_spectra(unlensed, potential))
