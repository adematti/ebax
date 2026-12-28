"""Recombination (RECFAST with the corrections of CAMB 2, fitted to CosmoRec, in include/ebax/recombination.h), reionization, and the quantities that depend on the free electrons."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import constants, library
from .grid import LNA, SPACING, cumulative_integral, interpolate

#: Helium recombines for the first time (He++ to He+) before this redshift, in Saha equilibrium; everything else happens after.
START_REDSHIFT = 3500.
_KELVIN = 6.62607015e-34 * constants.light / constants.boltzmann  # from a level in 1/m to K
_THERMAL = 2. * np.pi * (9.1093837015e-31 / 6.62607015e-34) * (constants.boltzmann / 6.62607015e-34)


def helium_fraction(omega_b, N_eff):
    """Mass fraction of helium after nucleosynthesis: fit to PArthENoPE of the Planck 2015 papers, for a neutron lifetime of 880.3 s."""
    species = N_eff - 3.046
    nucleons = (0.2311 + 0.9502 * omega_b - 11.27 * omega_b**2 + species * (0.01356 + 0.008581 * omega_b - 0.1810 * omega_b**2)
                + species**2 * (-0.0009795 - 0.001370 * omega_b + 0.01746 * omega_b**2))
    # from the fraction of nucleons to that of the mass, with atomic masses
    return nucleons * 4.00260325413 / (nucleons * 4.00260325413 + 4. * (1. - nucleons) * 1.00782503207)


def _recombination_parameters(params):
    """Temperature of the CMB (K), density of hydrogen nuclei today (1/m^3), number of helium nuclei per hydrogen nucleus.

    The mass of the electron sets the scale of all energies, rates and lengths of recombination. With a mass m_e, relative to the usual one, recombination is thus the usual one
    at the temperature T / m_e and the density n / m_e^3, in a universe that expands at the rate H / m_e: these are the values below. The width of the lines of helium, which also
    depends on the mass of nuclei, is the only exception, and it is neglected.
    """
    hydrogen = (1. - params['YHe']) * params['omega_b'] * constants.critical_density / constants.hydrogen_mass
    return params['T_cmb'] / params['m_e'], hydrogen / params['m_e']**3, params['YHe'] / (constants.helium_to_hydrogen_mass * (1. - params['YHe']))


def _saha_neutral(temperature, density, level, weight, other_electrons):
    """Neutral fraction n in Saha equilibrium: (1 - n) (1 - n + other_electrons) / n = ratio."""
    ratio = weight * (_THERMAL * temperature)**1.5 * jnp.exp(-_KELVIN * level / temperature) / density
    linear = ratio + 2. + other_electrons
    return 2. * (1. + other_electrons) / (linear + jnp.sqrt(linear**2 - 4. * (1. + other_electrons)))


def recombination_steps(params, background, tolerance=1e-5):
    """Choose the steps of the recombination history with error control. Returns ln(a) at the start of the first one, and at the end of each."""
    return library.cpu.adapt_recombination(np.array(_recombination_parameters(params), dtype='f8'), np.asarray(background.aH / params['m_e']), LNA[0], SPACING,
                                           -np.log1p(START_REDSHIFT), tolerance)


@dataclass(frozen=True)
class Reionization:
    """Reionization as in CAMB: a hyperbolic tangent in (1 + z)^1.5 for hydrogen and the first electron of helium, another for the second one."""
    width: float = 0.5
    helium_redshift: float = 3.5
    helium_width: float = 0.5

    def electrons(self, redshift, fraction, helium_fraction, recombined):
        """Free electrons per hydrogen nucleus, given those left by recombination."""
        change = ((1. + redshift)**1.5 - (1. + fraction)**1.5) / (1.5 * jnp.sqrt(1. + redshift) * self.width)
        helium = 0.5 * helium_fraction * (1. + jnp.tanh((self.helium_redshift - fraction) / self.helium_width))
        return recombined + (1. + helium_fraction - recombined) * 0.5 * (1. + jnp.tanh(change)) + helium

    def redshift(self, tau_reio, optical_depth):
        """Redshift that gives the optical depth ``tau_reio``, with Newton's method."""
        redshift = 7.7 * (tau_reio / 0.055)**(2. / 3.)
        for _ in range(5):
            # The derivative of the solution is that of the last iteration, for a fixed starting point and slope.
            redshift = jax.lax.stop_gradient(redshift)
            value, slope = jax.jvp(optical_depth, (redshift,), (jnp.ones_like(redshift),))
            redshift = jnp.clip(redshift - (value - tau_reio) / jax.lax.stop_gradient(slope), 1., 40.)
        return redshift


@jax.tree_util.register_dataclass
@dataclass
class Thermodynamics:
    """Functions of ln(a) on the grid :data:`grid.LNA`, in units of Mpc."""
    electrons: jax.Array  # free electrons per hydrogen nucleus
    opacity: jax.Array  # Thomson scattering rate, in 1/Mpc
    sound_speed2: jax.Array  # squared sound speed of baryons
    temperature: jax.Array  # of baryons, in K
    z_reio: jax.Array

    @classmethod
    def compute(cls, params, background, steps, reionization=Reionization()):
        """``steps`` come from :func:`recombination_steps`. The heating of baryons by reionization is neglected."""
        a, m_e = np.exp(LNA), params['m_e']
        temperature_cmb, hydrogen, helium_fraction = _recombination_parameters(params)
        history = library.recombination(jnp.stack([temperature_cmb, hydrogen, helium_fraction]), background.aH / m_e, jnp.asarray(steps))
        ionized, ratio, ratio_slope = cls._interpolate(history, steps)

        # Before the integration: Saha equilibrium, and matter as hot as radiation
        radiation, density = temperature_cmb / a, hydrogen / a**3
        early = LNA < steps[0]
        hydrogen_ionized = jnp.where(early, 1. - _saha_neutral(radiation, density, 1.096787737e7, 1., helium_fraction), ionized[0])
        helium_ionized = jnp.where(early, 1. - _saha_neutral(radiation, density * helium_fraction, 1.98310772e7, 4., 1. / helium_fraction), ionized[1])
        helium_ionized_twice = 1. - _saha_neutral(radiation, density * helium_fraction, 4.389088863e7, 1., 1. + 1. / helium_fraction)
        ratio, ratio_slope = jnp.where(early, 1., ratio), jnp.where(early, 0., ratio_slope)
        recombined = hydrogen_ionized + helium_fraction * (helium_ionized + helium_ionized_twice)

        # opacity of one electron per hydrogen nucleus; the cross section is proportional to 1 / m_e^2, until the usual mass is back at z = 50
        m_e_reionization = 1. + (m_e - 1.) * 0.5 * (1. - np.tanh((LNA + np.log(51.)) / 0.1))
        scattering = hydrogen * m_e**3 / m_e_reionization**2 * constants.thomson * constants.megaparsec / a**2
        late = slice(np.searchsorted(LNA, -np.log1p(50.)), None, 4)
        integrand = (scattering / background.aH)[late]

        def optical_depth(z_reio):
            fraction = reionization.electrons(z_reio, 1. / a[late] - 1., helium_fraction, recombined[late])
            # the electrons left by recombination do not count before reionization
            return jnp.sum((fraction - recombined[late]) * integrand) * 4. * SPACING

        z_reio = reionization.redshift(params['tau_reio'], optical_depth)
        electrons = reionization.electrons(z_reio, 1. / a - 1., helium_fraction, recombined)
        temperature = ratio * params['T_cmb'] / a
        particles = 1. + (1. / constants.helium_to_hydrogen_mass - 1.) * params['YHe'] + (1. - params['YHe']) * electrons  # per hydrogen mass
        sound_speed2 = (constants.boltzmann / (constants.hydrogen_mass * constants.light**2) * particles * temperature
                        * (1. - (ratio_slope / ratio - 1.) / 3.))
        return cls(electrons=electrons, opacity=scattering * electrons, sound_speed2=sound_speed2, temperature=temperature, z_reio=z_reio)

    @staticmethod
    def _interpolate(history, steps):
        """History on the grid: x_H and x_He, the matter temperature relative to radiation, and its derivative.

        This is the continuous extension of the integrator, see include/ebax/rodas5p.h.
        """
        index = np.clip(np.searchsorted(steps, LNA, side='right') - 1, 0, len(steps) - 2)
        step = (steps[index + 1] - steps[index])[:, None]
        t = np.clip((LNA[:, None] - steps[index][:, None]) / step, 0., 1.)
        begin, (w0, w1, w2), end = history[index, :3], (history[index, 3 * dense:3 * dense + 3] for dense in [1, 2, 3]), history[index + 1, :3]
        values = (1. - t) * begin + t * end + t * (1. - t) * (w0 + t * (w1 + t * w2))
        slopes = (end - begin + (1. - 2. * t) * w0 + t * (2. - 3. * t) * w1 + t**2 * (3. - 4. * t) * w2) / step
        return (values[:, 0], values[:, 1]), values[:, 2], slopes[:, 2]

    def acoustic_scales(self, background):
        """Redshift at which baryons ('drag') or photons ('star') decouple, and the sound horizon at that time in Mpc."""
        ratio = 0.75 * background.densities['baryon'] / background.densities['photon']
        horizon = 1. / (np.sqrt(3.) * background.aH[0]) + cumulative_integral(1. / (background.aH * jnp.sqrt(3. * (1. + ratio))))
        scales = {}
        for name, rate in {'drag': self.opacity / ratio, 'star': self.opacity}.items():
            depth = cumulative_integral((rate / background.aH)[::-1])[::-1]  # from today: it is huge at early times
            lna = interpolate(-1., -depth, LNA)
            scales[name] = jnp.exp(-lna) - 1., interpolate(lna, LNA, horizon)
        return scales
