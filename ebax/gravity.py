"""Theories of gravity: Horndeski theories, with the full equation of their scalar field, and strengths of gravity that depend on time and scale.

Each function takes the parameters and the background, whose expansion is that of dark energy with the chosen density, and returns columns of include/ebax/columns.h.
"""
import jax.numpy as jnp
import numpy as np

from . import constants
from .grid import LNA, cumulative_integral, derivative


def horndeski(background, alpha_K, alpha_B, alpha_M, mass2):
    """Horndeski gravity with gravitational waves at the speed of light, from the functions of ln(a) of Bellini & Sawicki (2014), with the sign of hi_class for ``alpha_B``.

    The equations are those of Zumalacarregui et al. (2017, arXiv:1605.06102), appendix A, in terms of aH V_X, dV_X / dtau and derivatives with respect to ln(a).
    Dark energy is replaced by its contribution to (aH)', which avoids the difference of large terms at early times.

    mass2 : square of the Planck mass, relative to its usual value; its logarithmic derivative is ``alpha_M``.
    """
    aH2 = background.aH**2
    matter, dark = background.inertia / aH2, background.inertia_dark / aH2  # their sum is 1 - (aH)' / aH
    pressure = background.inertia - sum(density for name, density in background.densities.items() if name != 'dark_energy')
    inverse_mass, braiding, growth = 1. / mass2, 2. - alpha_B, -(matter + dark)
    alpha_B_slope, kinetic = derivative(alpha_B), alpha_K + 1.5 * alpha_B**2
    lambda2 = 2. * dark + 2. * matter * (1. - inverse_mass) + alpha_B * growth + alpha_B_slope
    friction = braiding * (4. + alpha_M + 2. * growth + derivative(jnp.log(kinetic)))
    lambda7 = kinetic / 8. * (friction + lambda2)
    lambda8 = (-lambda2 / 8. * (kinetic - 3. * lambda2 + 3. * alpha_B_slope) - kinetic / 8. * friction
               + braiding / 8. * ((3. * lambda2 - kinetic) * growth - 3. * alpha_B * inverse_mass * (derivative(pressure) - 2. * pressure) / aH2))
    sound_speed2 = lambda2 + 0.5 * braiding * (alpha_B + 2. * alpha_M)  # times kinetic
    total, mixing = kinetic * braiding, (alpha_K + 3. * alpha_B) / braiding
    columns = {'INVERSE_MASS': inverse_mass, 'HALF_MASS_GROWTH': 0.5 * alpha_M,
               'H_CONTRAST': 4. * inverse_mass / braiding, 'H_CURVATURE': 4. / (braiding * aH2), 'H_FIELD_RATE': -2. * mixing,
               'H_FIELD': -2. * (mixing - 3. * dark + 3. * matter * (2. * inverse_mass / braiding - 1.)), 'H_FIELD_GRADIENT': -2. * alpha_B / (braiding * aH2),
               'E_FIELD_RATE': 0.5 * alpha_B, 'E_FIELD': 0.5 * alpha_B - dark + matter * (inverse_mass - 1.), 'FIELD_GROWTH': 1. + growth,
               'RATE_FRICTION': 8. * lambda7 / total, 'RATE_FIELD': 8. * lambda8 / total, 'RATE_GRADIENT': 2. * sound_speed2 / (total * aH2),
               'RATE_CONTRAST': 2. * lambda2 * inverse_mass / total, 'RATE_PRESSURE': 3. * alpha_B * inverse_mass / kinetic}
    return columns, {'kinetic': kinetic, 'sound_speed2': sound_speed2 / kinetic}


def _dark_energy_fraction(background):
    """Density of dark energy, relative to the total."""
    return background.densities['dark_energy'] / sum(background.densities.values())


def propto_omega(params, background):
    """Horndeski gravity with functions proportional to the fraction of dark energy: alpha_K = c_K Omega_DE, alpha_B = c_B Omega_DE and alpha_M = c_M Omega_DE."""
    fraction = _dark_energy_fraction(background)
    alpha_M = params['c_M'] * fraction
    return horndeski(background, params['c_K'] * fraction, params['c_B'] * fraction, alpha_M, jnp.exp(cumulative_integral(alpha_M)))


def hill_valley(params, background):
    """Horndeski gravity where the Planck mass changes for some time around ``a_t`` (Linder 2018): alpha_M = c_M tanh(u) / cosh(u)^2, with u = tau / 2 ln(a / a_t).

    alpha_B = -braiding_ratio alpha_M, with a ratio of 2 for no slip, and alpha_K is constant.
    """
    u = 0.5 * params['tau_M'] * (LNA - jnp.log(params['a_t']))
    sech2 = 4. / (jnp.exp(u) + jnp.exp(-u))**2
    alpha_M = params['c_M'] * jnp.tanh(u) * sech2
    return horndeski(background, params['alpha_K'] * jnp.ones_like(u), -params['braiding_ratio'] * alpha_M, alpha_M, jnp.exp(-params['c_M'] / params['tau_M'] * sech2))


def strengths(background, force, curvature, force_transition=0., curvature_transition=0., inverse_scale2=1.):
    """Strengths of gravity relative to general relativity, mu for the gravitational potential Psi and nu for the curvature potential Phi (2 Sigma = mu + nu for lensing):

    k^2 Psi = -4 pi G a^2 mu (rho Delta + 3 (rho + p) sigma), k^2 Phi = -4 pi G a^2 nu rho Delta.

    They are ``force`` and ``curvature`` at large k, plus the transitions divided by 1 + k^2 ``inverse_scale2`` (Mpc^2). All are functions of ln(a).
    """
    aH2, ones = background.aH**2, jnp.ones_like(background.aH)
    force, curvature, force_transition, curvature_transition, inverse_scale2 = (value * ones for value in [force, curvature, force_transition, curvature_transition, inverse_scale2])
    shift = curvature_transition * derivative(jnp.log(inverse_scale2))
    return {'TRANSITION': inverse_scale2, 'CURVATURE_STRENGTH': curvature, 'CURVATURE_STRENGTH_T': curvature_transition, 'FORCE_STRENGTH': force, 'FORCE_STRENGTH_T': force_transition,
            'STRENGTH_GROWTH': derivative(curvature), 'STRENGTH_GROWTH_T': derivative(curvature_transition) - shift, 'STRENGTH_GROWTH_T2': shift,
            'MATTER_INERTIA': background.inertia / aH2, 'TOTAL_INERTIA': (background.inertia + background.inertia_dark) / aH2,
            'SCREENING': 3. * curvature * background.inertia, 'SCREENING_T': 3. * curvature_transition * background.inertia}, {}


def mu_sigma(params, background):
    """mu = 1 + mu0 Omega_DE(a) / Omega_DE(1) and Sigma = 1 + Sigma0 Omega_DE(a) / Omega_DE(1), at all scales."""
    fraction = _dark_energy_fraction(background)
    fraction = fraction / fraction[-1]
    force = 1. + params['mu0'] * fraction
    return strengths(background, force, 2. * (1. + params['Sigma0'] * fraction) - force)


def hu_sawicki(params, background):
    """f(R) gravity of Hu & Sawicki (2007) of exponent ``n_fR``, in the quasi-static limit. fR0 is the amplitude of the field today, as a positive number."""
    unit = (1e5 / constants.light)**2  # 1/Mpc^2
    dark = params['h']**2 * _dark_energy_fraction(background)[-1]
    matter, power = params['h']**2 - dark, params['n_fR'] + 2.  # of H^2 at late times
    curvature = matter * jnp.exp(-3. * LNA) + 4. * dark
    mass2 = unit * curvature * (curvature / (matter + 4. * dark))**(power - 1.) / ((power - 1.) * params['fR0'])
    # a third of the force of gravity is added within the Compton wavelength
    return strengths(background, 4. / 3., 2. / 3., -1. / 3., 1. / 3., np.exp(-2. * LNA) / mass2)


def ndgp(params, background):
    """Normal branch of the model of Dvali, Gabadadze & Porrati, in the quasi-static limit, for the same expansion as without it. omega_rc is (c / (2 r_c H_0))^2 h^2."""
    unit = (1e5 / constants.light)**2
    hubble2 = background.aH**2 * np.exp(-2. * LNA) / unit
    growth = -(background.inertia + background.inertia_dark) / background.aH**2  # H' / H
    beta = 1. + jnp.sqrt(hubble2 / params['omega_rc']) * (1. + growth / 3.)
    return strengths(background, 1. + 1. / (3. * beta), 1. - 1. / (3. * beta))
