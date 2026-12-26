"""Expansion of the universe: cdm, baryons, photons, massless neutrinos and a cosmological constant, without curvature."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import constants

#: Uniform grid of ln(a) on which the functions of time are tabulated.
LNA = np.linspace(np.log(1e-9), 0., 24000)
SPACING = float(LNA[-1] - LNA[0]) / (len(LNA) - 1)

DEFAULT_PARAMETERS = {'h': 0.6736, 'omega_b': 0.02237, 'omega_cdm': 0.12, 'N_eff': 3.044, 'T_cmb': 2.7255, 'YHe': 0.2454, 'tau_reio': 0.0544,
                      'A_s': 2.1e-9, 'n_s': 0.9649, 'k_pivot': 0.05}


def cumulative_integral(values):
    """Integral of ``values`` over ln(a) from the start of the grid, with the trapezoidal rule."""
    return jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (values[1:] + values[:-1]) * SPACING)])


def interpolate(x, nodes, values):
    """Linear interpolation, like ``jnp.interp`` for increasing nodes, with a search that compiles to a single operation on a GPU."""
    nodes, values = jnp.asarray(nodes), jnp.asarray(values)  # NumPy arrays cannot be indexed by traced integers
    index = jnp.clip(jnp.searchsorted(nodes, x, side='right', method='scan_unrolled'), 1, len(nodes) - 1)
    fraction = jnp.clip((x - nodes[index - 1]) / (nodes[index] - nodes[index - 1]), 0., 1.)
    return values[index - 1] + fraction * (values[index] - values[index - 1])


@jax.tree_util.register_dataclass
@dataclass
class Background:
    """Functions of ln(a) on the grid :data:`LNA`, in units of Mpc."""
    aH: jax.Array  # conformal Hubble rate, in 1/Mpc
    tau: jax.Array  # conformal time, in Mpc
    densities: dict  # 4 pi G a^2 rho of each species, in 1/Mpc^2

    @classmethod
    def compute(cls, params):
        hubble2 = (1e5 / constants.light)**2  # (H_0 / h)^2 in 1/Mpc^2
        omega_photon = 4. * constants.stefan_boltzmann * params['T_cmb']**4 / constants.light**3 / constants.critical_density
        omega = {'cdm': params['omega_cdm'], 'baryon': params['omega_b'], 'photon': omega_photon,
                 'neutrino': omega_photon * params['N_eff'] * 7. / 8. * (4. / 11.)**(4. / 3.)}
        omega['lambda'] = params['h']**2 - sum(omega.values())
        powers = {'cdm': -1., 'baryon': -1., 'photon': -2., 'neutrino': -2., 'lambda': 2.}  # of a, in a^2 rho
        densities = {name: 1.5 * hubble2 * omega[name] * np.exp(powers[name] * LNA) for name in omega}
        aH = jnp.sqrt(2. / 3. * sum(densities.values()))
        # radiation domination before the start of the grid
        return cls(aH=aH, tau=1. / aH[0] + cumulative_integral(1. / aH), densities=densities)
