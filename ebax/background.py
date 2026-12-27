"""Expansion of the universe, without curvature. Two contents are possible:

- 'minimal': cdm, baryons, photons, massless neutrinos and a cosmological constant;
- 'extended': the same with massive neutrinos, and dark energy of equation of state w0_fld + wa_fld (1 - a).
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import constants

#: Uniform grid of ln(a) on which the functions of time are tabulated.
LNA = np.linspace(np.log(1e-9), 0., 24000)
SPACING = float(LNA[-1] - LNA[0]) / (len(LNA) - 1)

#: Parameters of each content. N_eff includes massive neutrinos: N_ncdm species of mass m_ncdm (eV), and temperature T_ncdm_over_cmb relative to photons.
DEFAULT_PARAMETERS = {'minimal': {'h': 0.6736, 'omega_b': 0.02237, 'omega_cdm': 0.12, 'N_eff': 3.044, 'T_cmb': 2.7255, 'YHe': 0.2454, 'tau_reio': 0.0544,
                                  'A_s': 2.1e-9, 'n_s': 0.9649, 'alpha_s': 0., 'beta_s': 0., 'k_pivot': 0.05}}
DEFAULT_PARAMETERS['extended'] = DEFAULT_PARAMETERS['minimal'] | {'m_ncdm': 0.06, 'N_ncdm': 1., 'T_ncdm_over_cmb': 0.71611, 'w0_fld': -1., 'wa_fld': 0.}


def primordial_spectrum(params, k):
    """Power spectrum of the curvature perturbations at wavenumbers k (1/Mpc), without units. The spectral index n_s has a running alpha_s, that has a running beta_s."""
    lnk = jnp.log(k / params['k_pivot'])
    return params['A_s'] * jnp.exp((params['n_s'] - 1. + params['alpha_s'] / 2. * lnk + params['beta_s'] / 6. * lnk**2) * lnk)


def cumulative_integral(values):
    """Integral of ``values`` over ln(a) from the start of the grid, with the trapezoidal rule."""
    return jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (values[1:] + values[:-1]) * SPACING)])


def interpolate(x, nodes, values):
    """Linear interpolation, like ``jnp.interp`` for increasing nodes, with a search that compiles to a single operation on a GPU."""
    nodes, values = jnp.asarray(nodes), jnp.asarray(values)  # NumPy arrays cannot be indexed by traced integers
    index = jnp.clip(jnp.searchsorted(nodes, x, side='right', method='scan_unrolled'), 1, len(nodes) - 1)
    fraction = jnp.clip((x - nodes[index - 1]) / (nodes[index] - nodes[index - 1]), 0., 1.)
    return values[index - 1] + fraction * (values[index] - values[index - 1])


def momentum_quadrature(size):
    """Gauss quadrature for averages over the momentum q of neutrinos, in units of their temperature, with the weight q^2 / (exp(q) + 1)."""
    fine, weights = np.polynomial.legendre.leggauss(400)
    fine, weights = 25. * (fine + 1.), 25. * weights
    measure = weights * fine**2 / (np.exp(fine) + 1.)
    # the nodes are the eigenvalues of the matrix of the recurrence between orthogonal polynomials
    polynomials = [np.zeros_like(fine), np.ones_like(fine) / np.sqrt(measure.sum())]
    diagonal, beside = [], [0.]
    for _ in range(size):
        diagonal.append(np.sum(measure * fine * polynomials[-1]**2))
        following = (fine - diagonal[-1]) * polynomials[-1] - beside[-1] * polynomials[-2]
        beside.append(np.sqrt(np.sum(measure * following**2)))
        polynomials.append(following / beside[-1])
    nodes, vectors = np.linalg.eigh(np.diag(diagonal) + np.diag(beside[1:-1], 1) + np.diag(beside[1:-1], -1))
    return nodes, vectors[0]**2


#: The density of massive neutrinos is accurate to 3e-6 at any mass.
MOMENTUM_NODES, MOMENTUM_WEIGHTS = momentum_quadrature(16)


@jax.tree_util.register_dataclass
@dataclass
class MassiveNeutrinos:
    """Functions of ln(a) on the grid :data:`LNA`. Densities and pressures are relative to the density that neutrinos would have without mass."""
    mass: jax.Array  # times a, in units of their temperature today
    density_massless: jax.Array  # 4 pi G a^2 rho without mass, in 1/Mpc^2
    density: jax.Array
    pressure: jax.Array

    @classmethod
    def compute(cls, params, density_massless):
        mass = params['m_ncdm'] * constants.electronvolt / (constants.boltzmann * params['T_ncdm_over_cmb'] * params['T_cmb']) * np.exp(LNA)
        energy = jnp.sqrt(MOMENTUM_NODES[:, None]**2 + mass**2)
        average = MOMENTUM_WEIGHTS / np.sum(MOMENTUM_WEIGHTS * MOMENTUM_NODES)
        return cls(mass=mass, density_massless=density_massless, density=average @ energy, pressure=average * MOMENTUM_NODES**2 / 3. @ (1. / energy))


@jax.tree_util.register_dataclass
@dataclass
class Background:
    """Functions of ln(a) on the grid :data:`LNA`, in units of Mpc."""
    aH: jax.Array  # conformal Hubble rate, in 1/Mpc
    tau: jax.Array  # conformal time, in Mpc
    densities: dict  # 4 pi G a^2 rho of each species, in 1/Mpc^2
    massive_neutrinos: MassiveNeutrinos = None  # for the content 'extended'
    equation_of_state: jax.Array = None  # of dark energy, for the content 'extended'

    @property
    def content(self):
        return 'minimal' if self.massive_neutrinos is None else 'extended'

    @classmethod
    def compute(cls, params):
        """params : those of :data:`DEFAULT_PARAMETERS`, for either content."""
        unit = 1.5 * (1e5 / constants.light)**2  # 4 pi G a^2 rho = unit * omega * a^2, for a density rho = omega * constants.critical_density
        scale_factor = np.exp(LNA)
        omega_photon = 4. * constants.stefan_boltzmann * params['T_cmb']**4 / constants.light**3 / constants.critical_density
        omega_species = omega_photon * 7. / 8. * (4. / 11.)**(4. / 3.)  # of one massless neutrino in N_eff
        species, massive_neutrinos, equation_of_state = params['N_eff'], None, None
        if 'm_ncdm' in params:
            massive_species = params['N_ncdm'] * params['T_ncdm_over_cmb']**4 / (4. / 11.)**(4. / 3.)
            species = species - massive_species
            massive_neutrinos = MassiveNeutrinos.compute(params, unit * omega_species * massive_species / scale_factor**2)
        densities = {'cdm': unit * params['omega_cdm'] / scale_factor, 'baryon': unit * params['omega_b'] / scale_factor,
                     'photon': unit * omega_photon / scale_factor**2, 'neutrino': unit * omega_species * species / scale_factor**2}
        if massive_neutrinos is not None: densities['massive_neutrino'] = massive_neutrinos.density_massless * massive_neutrinos.density
        dark_energy = (unit * params['h']**2 - sum(density[-1] for density in densities.values())) * scale_factor**2
        if 'w0_fld' in params:
            w0, wa = params['w0_fld'], params['wa_fld']
            equation_of_state = w0 + wa * (1. - scale_factor)
            dark_energy = dark_energy * jnp.exp(-3. * (1. + w0 + wa) * LNA - 3. * wa * (1. - scale_factor))
        densities['dark_energy'] = dark_energy
        aH = jnp.sqrt(2. / 3. * sum(densities.values()))
        # radiation domination before the start of the grid
        return cls(aH=aH, tau=1. / aH[0] + cumulative_integral(1. / aH), densities=densities, massive_neutrinos=massive_neutrinos, equation_of_state=equation_of_state)
