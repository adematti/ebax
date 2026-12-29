"""Recombination, reionization, and the quantities that depend on free electrons.

Recombination is that of RECFAST with the corrections of CAMB 2, fitted to CosmoRec, see include/ebax/recombination.h.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import constants, solvers
from .background import Background
from .grid import LNA, SPACING, cumulative_integral, integral_until_today
from .interpolation import interpolate

#: Helium recombines for the first time (He++ to He+) before this redshift, in Saha equilibrium; everything else happens after.
START_REDSHIFT = 3500.

#: Point of the grid at z = 50, between recombination and reionization: before it, the mean free path of photons only increases.
BEFORE_REIONIZATION = np.searchsorted(LNA, -np.log1p(50.))

# Wavenumbers (1/m) of the photons that ionize H, He and He+
IONIZATION_H, IONIZATION_HE, IONIZATION_HE_II = 1.096787737e7, 1.98310772e7, 4.389088863e7


def helium_fraction(omega_b, N_eff):
    """Mass fraction of helium after nucleosynthesis: fit to PArthENoPE of the Planck 2015 papers, for a neutron lifetime of 880.3 s."""
    species = N_eff - 3.046
    nucleons = (0.2311 + 0.9502 * omega_b - 11.27 * omega_b**2 + species * (0.01356 + 0.008581 * omega_b - 0.1810 * omega_b**2)
                + species**2 * (-0.0009795 - 0.001370 * omega_b + 0.01746 * omega_b**2))
    # from the fraction of nucleons to that of the mass, with atomic masses
    return nucleons * 4.00260325413 / (nucleons * 4.00260325413 + 4. * (1. - nucleons) * 1.00782503207)


def _recombination_params(params):
    """Temperature of the CMB (K), density of hydrogen nuclei today (1/m^3), number of helium nuclei per hydrogen nucleus.

    The mass of the electron sets the scale of all energies, rates and lengths of recombination. With a mass m_e, relative to the usual one, recombination is thus the usual one
    at the temperature T / m_e and the density n / m_e^3, in a universe that expands at the rate H / m_e: these are the values below. The width of the lines of helium, which also
    depends on the mass of nuclei, is the only exception, and it is neglected.
    """
    hydrogen = (1. - params['YHe']) * params['omega_b'] * constants.critical_density / constants.hydrogen_mass
    return params['T_cmb'] / params['m_e'], hydrogen / params['m_e']**3, params['YHe'] / (constants.helium_to_hydrogen_mass * (1. - params['YHe']))


def _saha_neutral(temperature, density, level, weight, other_electrons):
    """Neutral fraction n in Saha equilibrium: (1 - n) (1 - n + other_electrons) / n = ratio.

    Parameters
    ----------
    temperature, density : array
        Temperature (K), and density of the nuclei (1/m^3).
    level : float
        Wavenumber (1/m) of the photons that ionize them.
    weight : float
        Statistical weight of the ion and of the free electron, relative to that of the atom.
    other_electrons : float
        Number of electrons from other atoms, per nucleus.
    """
    kelvin = constants.planck * constants.light / constants.boltzmann  # from a wavenumber in 1/m to K
    thermal = 2. * np.pi * (constants.electron_mass / constants.planck) * (constants.boltzmann / constants.planck)  # (thermal T)^1.5 is the density of the states of electrons
    ratio = weight * (thermal * temperature)**1.5 * jnp.exp(-kelvin * level / temperature) / density
    linear = ratio + 2. + other_electrons
    return 2. * (1. + other_electrons) / (linear + jnp.sqrt(linear**2 - 4. * (1. + other_electrons)))


def recombination_steps(params, background, tolerance=1e-5):
    """Choose the steps of the recombination history with error control. Returns ln(a) at the start of the first one, and at the end of each."""
    return solvers.cpu.adapt_recombination(np.array(_recombination_params(params), dtype='f8'), np.asarray(background.aH / params['m_e']), LNA[0], SPACING,
                                           -np.log1p(START_REDSHIFT), tolerance)


@dataclass(frozen=True)
class Reionization:
    """Reionization as in CAMB: a hyperbolic tangent in (1 + z)^1.5 for hydrogen and the first electron of helium, another for the second one."""
    width: float = 0.5
    z_helium: float = 3.5
    width_helium: float = 0.5

    def x_e(self, z, z_reio, helium_fraction, x_e_recombination):
        """
        Free electrons per hydrogen nucleus at the redshift ``z``, given those left by recombination, ``x_e_recombination``.
        ``helium_fraction`` is the number of helium nuclei per hydrogen nucleus.
        """
        argument = ((1. + z_reio)**1.5 - (1. + z)**1.5) / (1.5 * jnp.sqrt(1. + z_reio) * self.width)
        helium = 0.5 * helium_fraction * (1. + jnp.tanh((self.z_helium - z) / self.width_helium))
        return x_e_recombination + (1. + helium_fraction - x_e_recombination) * 0.5 * (1. + jnp.tanh(argument)) + helium

    def z_reio(self, tau_reio, optical_depth):
        """Redshift for which the function ``optical_depth`` is ``tau_reio``, with Newton's method."""
        z_reio = 7.7 * (tau_reio / 0.055)**(2. / 3.)
        for _ in range(5):
            # The derivative of the solution is that of the last iteration, for a fixed starting point and slope.
            z_reio = jax.lax.stop_gradient(z_reio)
            value, slope = jax.jvp(optical_depth, (z_reio,), (jnp.ones_like(z_reio),))
            z_reio = jnp.clip(z_reio - (value - tau_reio) / jax.lax.stop_gradient(slope), 1., 40.)
        return z_reio


@jax.tree_util.register_dataclass
@dataclass
class Thermodynamics:
    """Functions of ln(a) on the grid :data:`grid.LNA`, in units of Mpc, and times at which photons and baryons decouple."""
    background: Background
    x_e: jax.Array  # free electrons per hydrogen nucleus
    opacity: jax.Array  # Thomson scattering rate, in 1/Mpc
    cs2_b: jax.Array  # squared sound speed of baryons
    T_b: jax.Array  # temperature of baryons, in K
    z_reio: jax.Array
    z_drag: jax.Array  # redshift at which baryons decouple, where the optical depth of their drag is 1
    rs_drag: jax.Array  # comoving sound horizon at z_drag, in Mpc
    z_star: jax.Array  # redshift at which photons decouple, where the optical depth is 1
    rs_star: jax.Array  # comoving sound horizon at z_star, in Mpc

    @classmethod
    def compute(cls, params, background, steps, reionization=Reionization()):
        """``steps`` come from :func:`recombination_steps`. The heating of baryons by reionization is neglected."""
        a, m_e = np.exp(LNA), params['m_e']
        T_cmb, hydrogen, helium_fraction = _recombination_params(params)
        history = solvers.recombination(jnp.stack([T_cmb, hydrogen, helium_fraction]), background.aH / m_e, jnp.asarray(steps))

        # The history on the grid, and its derivative: this is the continuous extension of the integrator, see include/ebax/rodas5p.h
        index = np.clip(np.searchsorted(steps, LNA, side='right') - 1, 0, len(steps) - 2)
        step = (steps[index + 1] - steps[index])[:, None]
        t = np.clip((LNA[:, None] - steps[index][:, None]) / step, 0., 1.)
        begin, (w0, w1, w2), end = history[index, :3], (history[index, 3 * dense:3 * dense + 3] for dense in [1, 2, 3]), history[index + 1, :3]
        values = (1. - t) * begin + t * end + t * (1. - t) * (w0 + t * (w1 + t * w2))
        slopes = (end - begin + (1. - 2. * t) * w0 + t * (2. - 3. * t) * w1 + t**2 * (3. - 4. * t) * w2) / step
        x_H, x_He, ratio, ratio_slope = values[:, 0], values[:, 1], values[:, 2], slopes[:, 2]  # ratio is the temperature of matter relative to radiation

        # Before the integration: Saha equilibrium, and matter as hot as radiation
        temperature, density = T_cmb / a, hydrogen / a**3
        early = LNA < steps[0]
        x_H = jnp.where(early, 1. - _saha_neutral(temperature, density, IONIZATION_H, 1., helium_fraction), x_H)
        x_He = jnp.where(early, 1. - _saha_neutral(temperature, density * helium_fraction, IONIZATION_HE, 4., 1. / helium_fraction), x_He)
        x_He_II = 1. - _saha_neutral(temperature, density * helium_fraction, IONIZATION_HE_II, 1., 1. + 1. / helium_fraction)
        ratio, ratio_slope = jnp.where(early, 1., ratio), jnp.where(early, 0., ratio_slope)
        x_e_recombination = x_H + helium_fraction * (x_He + x_He_II)

        # Opacity of one electron per hydrogen nucleus; the cross section is proportional to 1 / m_e^2, until the usual mass is back at z = 50
        m_e_reionization = 1. + (m_e - 1.) * 0.5 * (1. - np.tanh((LNA + np.log(51.)) / 0.1))
        scattering = hydrogen * m_e**3 / m_e_reionization**2 * constants.thomson * constants.megaparsec / a**2

        # Reionization: its redshift is such that the optical depth is tau_reio
        stride = 4
        late = slice(BEFORE_REIONIZATION, None, stride)
        integrand = (scattering / background.aH)[late]

        def optical_depth(z_reio):
            x_e = reionization.x_e(1. / a[late] - 1., z_reio, helium_fraction, x_e_recombination[late])
            # the electrons left by recombination do not count before reionization
            return jnp.sum((x_e - x_e_recombination[late]) * integrand) * stride * SPACING

        z_reio = reionization.z_reio(params['tau_reio'], optical_depth)
        x_e = reionization.x_e(1. / a - 1., z_reio, helium_fraction, x_e_recombination)

        T_b = ratio * params['T_cmb'] / a
        particles = 1. + (1. / constants.helium_to_hydrogen_mass - 1.) * params['YHe'] + (1. - params['YHe']) * x_e  # per hydrogen mass
        cs2_b = constants.boltzmann / (constants.hydrogen_mass * constants.light**2) * particles * T_b * (1. - (ratio_slope / ratio - 1.) / 3.)
        opacity = scattering * x_e

        # Decoupling, and sound horizon
        ratio = 0.75 * background.densities['b'] / background.densities['g']
        # radiation domination before the start of the grid
        sound_horizon = 1. / (np.sqrt(3.) * background.aH[0]) + cumulative_integral(1. / (background.aH * jnp.sqrt(3. * (1. + ratio))))
        scales = {}
        for name, rate in {'drag': opacity / ratio, 'star': opacity}.items():
            depth = integral_until_today(rate / background.aH)
            lna = interpolate(-1., -depth, LNA)  # where the optical depth is 1
            scales |= {f'z_{name}': jnp.exp(-lna) - 1., f'rs_{name}': interpolate(lna, LNA, sound_horizon)}
        return cls(background=background, x_e=x_e, opacity=opacity, cs2_b=cs2_b, T_b=T_b, z_reio=z_reio, **scales)

    @property
    def theta_star(self):
        """Angle under which the sound horizon is seen at z_star, in radians."""
        return self.rs_star / self.background.comoving_transverse_distance(self.z_star)


@jax.tree_util.register_dataclass
@dataclass
class Visibility:
    """Last scattering, on the grid :data:`grid.LNA`."""
    transmission: jax.Array  # exp(-kappa), kappa being the optical depth from today
    rate: jax.Array  # visibility kappa' exp(-kappa), in 1/Mpc
    distance: jax.Array  # to the maximum of the visibility, i.e. to the CMB, in Mpc

    @classmethod
    def compute(cls, thermodynamics):
        background = thermodynamics.background
        transmission = jnp.exp(-integral_until_today(thermodynamics.opacity / background.aH))
        rate = thermodynamics.opacity * transmission
        # maximum of the parabola through the three points around the largest value
        peak = jax.lax.stop_gradient(jnp.argmax(rate))
        below, largest, above = rate[peak - 1], rate[peak], rate[peak + 1]
        offset = 0.5 * (below - above) / (below - 2. * largest + above)
        tau = background.tau[peak] + offset * 0.5 * (background.tau[peak + 1] - background.tau[peak - 1])
        return cls(transmission=transmission, rate=rate, distance=background.tau[-1] - tau)
