"""The whole calculation, from cosmological parameters to power spectra."""
from dataclasses import dataclass, field, replace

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
    """What an :class:`EbaxEngine` returns for one cosmology, by section."""
    thermodynamics: Thermodynamics
    primordial: Primordial
    perturbations: Perturbations
    k: jax.Array  # wavenumbers of the power spectra, in 1/Mpc
    interpolator: PiecewiseChebyshev = field(default=None, metadata={'static': True})  # its nodes are the wavenumbers of the perturbations; None if these are k
    harmonic: Harmonic = None  # spectra of the CMB; None if the engine has no ellmax

    @property
    def background(self):
        """Expansion."""
        return self.thermodynamics.background

    @property
    def fourier(self):
        """Transfer functions and matter power spectra."""
        return Fourier(self.k, self.background, self.primordial, self.perturbations, self.interpolator)


class EbaxEngine:
    """Function of a dictionary of cosmological parameters that returns a :class:`Solution`. It can be compiled with ``jax.jit``, batched with ``jax.vmap``, and differentiated once.

    Everything that does not depend on the parameters is done here, once: the choice of the time steps, with control of the error for a fiducial cosmology and variations around it, and the
    tables of Bessel and Wigner functions for the CMB. An engine does not change afterwards, as compiled functions would ignore it.

    Parameters
    ----------
    params : dict, optional
        Fiducial cosmology: parameters that differ from ``models.MODELS[model].params``. They are the default values when the engine is called.
    k : array, optional
        Wavenumbers in 1/Mpc. With ``ellmax``, perturbations are integrated for those of the CMB, up to the largest k, and interpolated.
    ellmax : int, optional
        Largest multipole of the spectra of the CMB, ``solution.harmonic``, which are not calculated without it.
    model : str, optional
        'minimal' for massless neutrinos and a cosmological constant, 'base' for massive neutrinos and dark energy, or another one of :data:`models.MODELS`, to which you can add yours.
    variations : list of dict, optional
        Other cosmologies for which the time steps are also short enough: parameters that differ from the fiducial ones. The default is ``models.MODELS[model].variations``.
    tolerance : float, optional
        Relative tolerance on the perturbations.
    precision : str, optional
        'standard' or 'double'.
    switches : PhaseSwitches, optional
        Conditions at which approximations start and end.
    lensing : bool, optional
        Whether to calculate the lensed spectra too.
    sampling : Sampling, optional
        Precision of the CMB spectra.
    clip : bool, optional
        Where the theory has no solution, by ``solution.background.diagnostics['violation']`` > 0, give the spectra of another theory, that has one, instead of nan.
    """
    def __init__(self, params=None, k=np.geomspace(1e-3, 10., 100), ellmax=None, model='minimal', variations=None, tolerance=1e-3, precision='standard',
                 switches=PhaseSwitches(), lensing=True, sampling=Sampling(), clip=False):
        if not jax.config.jax_enable_x64: raise RuntimeError("ebax needs jax.config.update('jax_enable_x64', True)")
        self.model, self.precision, self.clip = model, precision, clip
        self.params = MODELS[model].params
        self.params = self.get_params(params or {})

        # Background and thermodynamics of the cosmologies for which the steps are chosen
        background = Background.compute(self.params, model)
        self.recombination_steps = recombination_steps(self.params, background)
        thermodynamics = Thermodynamics.compute(self.params, background, self.recombination_steps)
        others = []
        for variation in MODELS[model].variations if variations is None else variations:
            params = self.get_params(variation)
            others.append(Thermodynamics.compute(params, Background.compute(params, model), self.recombination_steps))

        # Wavenumbers, and tables for the CMB
        self.k, self.ellmax, self.line_of_sight, self.lensed_spectra = np.asarray(k, dtype='f8'), ellmax, None, None
        if ellmax is not None:
            if ellmax > 12000. * sampling.k_edges[-1]: raise ValueError(f'multipoles up to {ellmax} need larger wavenumbers: increase the last one of sampling.k_edges')
            ellmax_unlensed = ellmax + sampling.ell_margin * lensing
            self.line_of_sight = LineOfSight(ellmax_unlensed, thermodynamics, sampling, k_max=self.k.max(), precision=precision)
            if lensing: self.lensed_spectra = LensedSpectra(ellmax, self.line_of_sight.multipoles)
            k = self.line_of_sight.interpolator.nodes
            tolerance = np.where(k > max(sampling.k_edges[-1], self.k.max()), sampling.tolerance_lensing, tolerance)
        self.steps = StepGrid(k, thermodynamics, variations=others, tolerance=tolerance, switches=switches, interpolated=ellmax is not None, max_step=MODELS[model].max_step)

    def __setattr__(self, name, value):
        if hasattr(self, 'steps'): raise AttributeError(f'cannot set {name}: an engine does not change, make another one')  # steps are the last attribute that is set
        super().__setattr__(name, value)

    def get_params(self, params):
        """All parameters, from those that differ from the fiducial ones."""
        unknown = set(params) - set(self.params)
        if unknown: raise ValueError(f'unknown parameters {sorted(unknown)}; expected some of {list(self.params)}')
        return self.params | params

    def __call__(self, params, harmonic=True):
        """Solve the equations.

        Parameters
        ----------
        params : dict
            Cosmological parameters that differ from the fiducial ones.
        harmonic : bool, optional
            Whether to calculate the spectra of the CMB, if the engine has ``ellmax``. If not, :meth:`get_harmonic` can do it later.

        Returns
        -------
        solution : Solution
            All sections.
        """
        params = self.get_params(params)
        background = Background.compute(params, self.model)
        thermodynamics = Thermodynamics.compute(params, background, self.recombination_steps)
        perturbations = Perturbations.compute(thermodynamics, self.steps, precision=self.precision, clip=self.clip)
        interpolator = None if self.line_of_sight is None else self.line_of_sight.interpolator
        solution = Solution(thermodynamics, Primordial.compute(params), perturbations, jnp.asarray(self.k), interpolator)
        return solution if self.ellmax is None or not harmonic else replace(solution, harmonic=self.get_harmonic(solution))

    def get_harmonic(self, solution, boost=None):
        """Power spectra of the CMB, for a solution that does not have them, or with non-linear corrections to lensing.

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
        if self.ellmax is None: raise ValueError('ellmax is required for the spectra of the CMB')
        unlensed, potential = self.line_of_sight(solution.thermodynamics, solution.primordial, solution.perturbations, boost=boost)
        lensed = None if self.lensed_spectra is None else self.lensed_spectra(unlensed, potential)

        def from_zero(spectra): return {name: jnp.concatenate([jnp.zeros(2), values[:self.ellmax - 1]]) for name, values in spectra.items()}  # they are calculated from l = 2

        return Harmonic(jnp.arange(self.ellmax + 1), from_zero(unlensed), from_zero(potential), None if lensed is None else from_zero(lensed))
