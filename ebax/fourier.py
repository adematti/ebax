"""Transfer functions of densities and velocities, and matter power spectra."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .background import Background
from .grid import LNA
from .interpolation import PiecewiseChebyshev, extrapolate, interpolate
from .perturbations import Perturbations
from .primordial import Primordial


@dataclass(frozen=True)
class Fourier:
    """Transfer functions and power spectra, as functions of redshift and wavenumber."""
    k: jax.Array  # wavenumbers, in 1/Mpc
    background: Background
    primordial: Primordial
    perturbations: Perturbations
    interpolator: PiecewiseChebyshev = None  # its nodes are the wavenumbers of the perturbations; None if these are k

    def transfer_functions(self, k=None, z=0.):
        """Perturbations for a unit curvature perturbation.

        Parameters
        ----------
        k : array, optional
            Wavenumbers in 1/Mpc. The default is those of the engine, ``self.k``: others need an engine with ``ellmax``, which interpolates perturbations. Beyond the last node, transfer functions
            are linear functions of ln(k), like the growth of cold dark matter during radiation domination.
        z : float, array, optional
            Redshifts.

        Returns
        -------
        transfer : dict
            Arrays of shape (len(k), len(z)), or (len(k),) if ``z`` is a number:

            - 'delta_cdm', 'delta_b', 'delta_cb', 'delta_ncdm', 'delta_m' : density contrasts of cold dark matter, baryons, both, massive neutrinos, and all of them, in the synchronous gauge.
            - 'theta_cdm', 'theta_b', 'theta_cb' : divergences of the velocities in the Newtonian gauge, divided by the conformal Hubble rate.
        """
        if self.interpolator is None and k is not None: raise ValueError('perturbations are only interpolated in k by an engine with ellmax')
        background, densities, massive_neutrinos = self.background, self.background.densities, self.background.massive_neutrinos
        lna = -jnp.log1p(jnp.atleast_1d(jnp.asarray(z, dtype='f8')))

        def at_z(values): return interpolate(lna, LNA, values)[:, None]

        perturbations = self.perturbations.at(lna)
        transfer = {name: perturbations[name] for name in ['delta_cdm', 'delta_b', 'theta_cdm']}
        fraction_b = at_z(densities['b'] / (densities['b'] + densities['cdm']))
        k = self.k if k is None else k
        k_perturbations = self.k if self.interpolator is None else background.nodes_to_k(self.interpolator.nodes)
        transfer['theta_b'] = k_perturbations / at_z(background.aH) * perturbations['velocity_b']
        transfer |= {f'{name}_cb': (1. - fraction_b) * transfer[f'{name}_cdm'] + fraction_b * transfer[f'{name}_b'] for name in ['delta', 'theta']}
        if massive_neutrinos is None: transfer['delta_m'] = transfer['delta_cb']
        else:
            density_cb, density_ncdm = at_z(densities['cdm'] + densities['b']), at_z(densities['ncdm'])
            delta_rho_ncdm = at_z(massive_neutrinos.density_massless) * perturbations['delta_rho_ncdm']
            transfer |= {'delta_ncdm': delta_rho_ncdm / density_ncdm, 'delta_m': (density_cb * transfer['delta_cb'] + delta_rho_ncdm) / (density_cb + density_ncdm)}
        if self.interpolator is None: return {name: values[0] if np.ndim(z) == 0 else values.T for name, values in transfer.items()}

        def shape(k):
            """That of transfer functions, approximately, for the accuracy at small k: they are proportional to the Laplacian of the potential, plus 3 K times it."""
            laplacian = k**2 - 3. * background.curvature
            return laplacian / (laplacian + 0.015**2)

        interpolator, matrices = self.interpolator, self.interpolator.matrices(background.k_to_nodes(k))

        def interpolate_k(values):
            beyond = extrapolate(k, interpolator.nodes, values)
            inside = interpolator.product(matrices, (values / shape(k_perturbations)).T).T * shape(k)
            values = jnp.where(k > interpolator.nodes[-1], beyond, inside)
            return values[0] if np.ndim(z) == 0 else values.T

        return {name: interpolate_k(values) for name, values in transfer.items()}

    def pk_kz(self, k=None, z=0., of='delta_m'):
        """Linear power spectrum, in Mpc^3.

        Parameters
        ----------
        k : array, optional
            Wavenumbers in 1/Mpc, by default those of the engine, see :meth:`transfer_functions`.
        z : float, array, optional
            Redshifts.
        of : str, tuple, optional
            One of the quantities of :meth:`transfer_functions`: for instance, 'delta_m' for all matter, or 'delta_cb' for cold dark matter and baryons only.
            Two of them, e.g. ('delta_cb', 'theta_cb'), for their cross-spectrum.

        Returns
        -------
        pk : array
            Of shape (len(k), len(z)), or (len(k),) if ``z`` is a number.
        """
        transfer, k = self.transfer_functions(k, z), self.k if k is None else k
        first, second = (transfer[name] for name in ([of, of] if isinstance(of, str) else of))
        primordial = 2. * np.pi**2 / k**3 * self.primordial.pk_k(k)
        return (primordial if np.ndim(z) == 0 else primordial[:, None]) * (first * second)
