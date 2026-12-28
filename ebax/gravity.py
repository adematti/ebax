"""Theories of gravity: Horndeski theories, with the full equation of their scalar field, and strengths of gravity that depend on time and scale.

Each function takes the parameters and the background, whose expansion is that of dark energy with the chosen density, and returns columns of include/ebax/columns.h.

They also return as diagnostics the strength of gravity well inside the horizon, 'quasi_static': the functions (h_1, D_0, N_3, N_5) of ln(a), shape (4, len(LNA)), of

mu = h_1 (D_0 + N_5 k^2) / (D_0 + N_3 k^2), with k in 1/Mpc.

It is exact for the theories given by their strengths, and the quasi-static limit (Pace et al. 2019, arXiv:1902.06978) of Horndeski theories.

The other diagnostic is 'violation', by how much a theory is outside the domain where its perturbations have a solution, 0 inside. The columns are then those of another theory, inside.
"""
import jax.numpy as jnp
import numpy as np

from . import constants
from .grid import LNA, cumulative_integral, derivative

#: Times (one in 20 of LNA, with today) and k^2 (1/Mpc^2) where the domain of validity of the strengths of gravity is computed
_TIMES = np.arange(len(LNA) - 1, -1, -20)
_K2 = np.append(0., np.geomspace(1e-6, 20., 75))[:, None]**2


def horndeski(background, alpha_K, alpha_B, alpha_M, log_mass2):
    """Horndeski gravity with gravitational waves at the speed of light, from the functions of ln(a) of Bellini & Sawicki (2014), with the sign of hi_class for ``alpha_B``.

    The equations are those of Zumalacarregui et al. (2017, arXiv:1605.06102), appendix A, in terms of aH V_X, dV_X / dtau and derivatives with respect to ln(a).
    Dark energy is replaced by its contribution to (aH)', which avoids the difference of large terms at early times.

    log_mass2 : logarithm of the square of the Planck mass, relative to its usual value; its derivative is ``alpha_M``.

    A theory is valid if the squared speed of sound of its scalar field is positive, and if alpha_B < 2. Outside, alpha_B and alpha_M are set to 0: gravity is that of general relativity.
    """
    aH2 = background.aH**2
    matter, dark = background.inertia / aH2, background.inertia_dark / aH2  # their sum is 1 - (aH)' / aH
    pressure = background.inertia - sum(density for name, density in background.densities.items() if name != 'dark_energy')
    growth = -(matter + dark)

    def get_field(alpha_B, alpha_M, mass_change):
        """Return the kinetic term, lambda2, and the squared speed of sound times the kinetic term."""
        lambda2 = 2. * dark - 2. * matter * mass_change + alpha_B * growth + derivative(alpha_B)
        return alpha_K + 1.5 * alpha_B**2, lambda2, lambda2 + 0.5 * (2. - alpha_B) * (alpha_B + 2. * alpha_M)

    mass_change = jnp.expm1(-log_mass2)  # 1 / mass2 - 1, without rounding errors at early times, when it is tiny
    kinetic, _, sound_speed2 = get_field(alpha_B, alpha_M, mass_change)
    # at the start of the grid, the Planck mass misses its change before
    violation = jnp.maximum(jnp.max(-(sound_speed2 / kinetic)[np.searchsorted(LNA, np.log(1e-7)):]), 0.) + jnp.maximum(jnp.max(alpha_B) - 1.98, 0.)
    diagnostics = {'violation': violation, 'kinetic': kinetic, 'sound_speed2': sound_speed2 / kinetic}
    alpha_B, alpha_M, mass_change = (jnp.where(violation > 0., 0., value) for value in [alpha_B, alpha_M, mass_change])
    kinetic, lambda2, sound_speed2 = get_field(alpha_B, alpha_M, mass_change)
    inverse_mass, braiding, alpha_B_slope = 1. + mass_change, 2. - alpha_B, derivative(alpha_B)
    friction = braiding * (4. + alpha_M + 2. * growth + derivative(jnp.log(kinetic)))
    lambda7 = kinetic / 8. * (friction + lambda2)
    lambda8 = (-lambda2 / 8. * (kinetic - 3. * lambda2 + 3. * alpha_B_slope) - kinetic / 8. * friction
               + braiding / 8. * ((3. * lambda2 - kinetic) * growth - 3. * alpha_B * inverse_mass * (derivative(pressure) - 2. * pressure) / aH2))
    total, mixing = kinetic * braiding, (alpha_K + 3. * alpha_B) / braiding
    columns = {'INVERSE_MASS': inverse_mass, 'HALF_MASS_GROWTH': 0.5 * alpha_M,
               'H_CONTRAST': 4. * inverse_mass / braiding, 'H_CURVATURE': 4. / (braiding * aH2), 'H_FIELD_RATE': -2. * mixing,
               'H_FIELD': -2. * (mixing - 3. * dark + 3. * matter * (2. * mass_change + alpha_B) / braiding), 'H_FIELD_GRADIENT': -2. * alpha_B / (braiding * aH2),
               'E_FIELD_RATE': 0.5 * alpha_B, 'E_FIELD': 0.5 * alpha_B - dark + matter * mass_change, 'FIELD_GROWTH': 1. + growth,
               'RATE_FRICTION': 8. * lambda7 / total, 'RATE_FIELD': 8. * lambda8 / total, 'RATE_GRADIENT': 2. * sound_speed2 / (total * aH2),
               'RATE_CONTRAST': 2. * lambda2 * inverse_mass / total, 'RATE_PRESSURE': 3. * alpha_B * inverse_mass / kinetic}
    # quasi-static limit: the mass of the field, times kinetic, comes from the derivative of the pressure of everything
    slip, pressure = alpha_B + 2. * alpha_M, pressure + background.inertia_dark - background.densities['dark_energy']
    mass = -3. * (alpha_B * (growth * alpha_M - (derivative(pressure) - 2. * pressure) / aH2) + growth * lambda2)
    quasi_static = jnp.stack([inverse_mass, aH2 * mass, sound_speed2, (1. + alpha_M) * slip + lambda2])
    return columns, diagnostics | {'quasi_static': quasi_static}


def _dark_energy_fraction(background):
    """Density of dark energy, relative to the total."""
    return background.densities['dark_energy'] / sum(background.densities.values())


def propto_omega(params, background):
    """Horndeski gravity with functions proportional to the fraction of dark energy: alpha_K = c_K Omega_DE, alpha_B = c_B Omega_DE and alpha_M = c_M Omega_DE."""
    fraction = _dark_energy_fraction(background)
    alpha_M = params['c_M'] * fraction
    return horndeski(background, params['c_K'] * fraction, params['c_B'] * fraction, alpha_M, cumulative_integral(alpha_M))


def hill_valley(params, background):
    """Horndeski gravity where the Planck mass changes for some time around ``a_t`` (Linder 2018): alpha_M = c_M tanh(u) / cosh(u)^2, with u = tau / 2 ln(a / a_t).

    alpha_B = -braiding_ratio alpha_M, with a ratio of 2 for no slip, and alpha_K is constant.
    """
    u = 0.5 * params['tau_M'] * (LNA - jnp.log(params['a_t']))
    sech2 = 4. / (jnp.exp(u) + jnp.exp(-u))**2
    alpha_M = params['c_M'] * jnp.tanh(u) * sech2
    return horndeski(background, params['alpha_K'] * jnp.ones_like(u), -params['braiding_ratio'] * alpha_M, alpha_M, -params['c_M'] / params['tau_M'] * sech2)


def strengths(background, force, curvature, force_transition=0., curvature_transition=0., inverse_scale2=1.):
    """Strengths of gravity relative to general relativity, mu for the gravitational potential Psi and nu for the curvature potential Phi (2 Sigma = mu + nu for lensing):

    k^2 Psi = -4 pi G a^2 mu (rho Delta + 3 (rho + p) sigma), k^2 Phi = -4 pi G a^2 nu rho Delta.

    They are ``force`` and ``curvature`` at large k, plus the transitions divided by 1 + k^2 ``inverse_scale2`` (Mpc^2). All are functions of ln(a).

    Phi is divided by 1 + 3 nu g / k^2, with g = 4 pi G a^2 (rho + p). If nu < 0 near the horizon, i.e. mu > 2 Sigma, this vanishes at some k, where the solution diverges.
    A theory is valid if it exceeds 1% of its value in general relativity at any k: for strengths that do not depend on k, nu > 0.01. Outside, nu - 1 is multiplied by a constant
    to satisfy this, which does not change the growth of matter well inside the horizon, as it only depends on mu.
    """
    aH2, ones = background.aH**2, jnp.ones_like(background.aH)
    force, curvature, force_transition, curvature_transition, inverse_scale2 = (value * ones for value in [force, curvature, force_transition, curvature_transition, inverse_scale2])
    source = 3. * background.inertia[_TIMES]
    decrease = jnp.max(source / (_K2 + source) * (1. - curvature[_TIMES] - curvature_transition[_TIMES] / (1. + _K2 * inverse_scale2[_TIMES])))  # relative to general relativity
    reduction = 1. - 0.99 / jnp.maximum(decrease, 0.99)
    curvature, curvature_transition = curvature + reduction * (1. - curvature), (1. - reduction) * curvature_transition
    shift = curvature_transition * derivative(jnp.log(jnp.maximum(inverse_scale2, 1e-100)))
    return {'TRANSITION': inverse_scale2, 'CURVATURE_STRENGTH': curvature, 'CURVATURE_STRENGTH_T': curvature_transition, 'FORCE_STRENGTH': force, 'FORCE_STRENGTH_T': force_transition,
            'STRENGTH_GROWTH': derivative(curvature), 'STRENGTH_GROWTH_T': derivative(curvature_transition) - shift, 'STRENGTH_GROWTH_T2': shift,
            'MATTER_INERTIA': background.inertia / aH2, 'TOTAL_INERTIA': (background.inertia + background.inertia_dark) / aH2,
            'SCREENING': 3. * curvature * background.inertia, 'SCREENING_T': 3. * curvature_transition * background.inertia}, {
            'violation': jnp.maximum(decrease - 0.99, 0.), 'quasi_static': jnp.stack([force + force_transition, ones, inverse_scale2, inverse_scale2 * force / (force + force_transition)])}


def scalar_tensor(background, force, force_transition=0., inverse_scale2=1.):
    """Strengths of gravity of theories where light is deflected as in general relativity (Sigma = 1): the strengths for Psi and Phi have opposite differences to 1."""
    return strengths(background, force, 2. - force, force_transition, -force_transition, inverse_scale2)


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
    return scalar_tensor(background, 4. / 3., -1. / 3., np.exp(-2. * LNA) / mass2)


def ndgp(params, background):
    """Normal branch of the model of Dvali, Gabadadze & Porrati, in the quasi-static limit, for the same expansion as without it. omega_rc is (c / (2 r_c H_0))^2 h^2."""
    unit = (1e5 / constants.light)**2
    hubble2 = background.aH**2 * np.exp(-2. * LNA) / unit
    growth = -(background.inertia + background.inertia_dark) / background.aH**2  # H' / H
    beta = 1. + jnp.sqrt(hubble2 / params['omega_rc']) * (1. + growth / 3.)
    return scalar_tensor(background, 1. + 1. / (3. * beta))


def bertschinger_zukin(params, background):
    """mu = (1 + beta_1 x) / (1 + x), with x = lambda_1^2 k^2 a^exp_s (Bertschinger & Zukin 2008), and Sigma = 1. The length lambda_1 is in Mpc."""
    return scalar_tensor(background, params['beta_1'], 1. - params['beta_1'], params['lambda_1']**2 * jnp.exp(params['exp_s'] * LNA))


def bertschinger_zukin_mass(params, background):
    """The same with the mass of a scalar field that depends on time (arXiv:2208.10508): x = (lambda_a lambda_dS k / (a D))^2, with D = lambda_dS / a^3 + lambda_a, and mu = mu_kinf for large x.

    The lengths lambda_a and lambda_dS are in Mpc. If they have opposite signs, the mass vanishes at some time, when mu = mu_kinf at all scales.
    """
    length2 = (params['lambda_a_BZmass'] * params['lambda_dS_BZmass'])**2
    mass2 = (params['lambda_dS_BZmass'] * np.exp(-2. * LNA) + params['lambda_a_BZmass'] * np.exp(LNA))**2
    return scalar_tensor(background, params['mu_kinf_BZmass'], 1. - params['mu_kinf_BZmass'], length2 / jnp.maximum(mass2, 1e-10 * length2 + 1e-30))


def growth_index(params, background):
    """mu for which matter grows at the rate Omega_m(a)^gamma, with gamma = gamma_0 + gamma_a (1 - a), without radiation and at all scales or, if t_k is not 0, well below the scale
    aH / t_k: mu - 1 is then multiplied by k^2 / (k^2 + (t_k aH)^2). Sigma = 1.
    """
    scale_factor, densities = np.exp(LNA), background.densities
    matter = densities['cdm'] + densities['baryon'] + densities['massive_neutrino']
    fraction = matter / (matter + densities['dark_energy'])
    growth = -1.5 * (matter + background.inertia_dark) / (matter + densities['dark_energy'])  # H' / H
    gamma = params['gamma_0'] + params['gamma_a'] * (1. - scale_factor)
    force = 2. / 3. * fraction**(gamma - 1.) * (fraction**gamma + 2. + growth - gamma * (3. + 2. * growth) - params['gamma_a'] * scale_factor * jnp.log(fraction))
    return scalar_tensor(background, force, 1. - force, 1. / ((params['t_k']**2 + 1e-10) * background.aH**2))


def binned(params, background):
    """mu and Sigma constant in four bins of redshift, of the same width up to z_TGR, with transitions of width z_tw between them; general relativity before."""
    redshift = np.exp(-LNA) - 1.

    def function(name):
        values = [params[f'{name}{number}'] for number in range(1, 5)] + [1.]
        steps = [jnp.tanh((redshift - number * params['z_TGR'] / 4.) / params['z_tw']) for number in range(1, 5)]
        return 0.5 * (1. + values[0]) + 0.5 * sum((after - before) * step for before, after, step in zip(values[:-1], values[1:], steps))

    force = function('mu')
    return strengths(background, force, 2. * function('Sigma') - force)
