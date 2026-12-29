"""Theories of gravity: Horndeski theories, with the full equation of their scalar field, and theories given by the strength of gravity as a function of time and scale.

Each theory is a function of the parameters and of the background, whose expansion is that of dark energy with the chosen density. It returns two dictionaries: the coefficients of
the perturbations, see include/ebax/content.h, and diagnostics:

- 'quasi_static' : strength of gravity well inside the horizon, by the functions (h_1, D_0, N_3, N_5) of ln(a), an array of shape (4, len(LNA)):
  mu = h_1 (D_0 + N_5 k^2) / (D_0 + N_3 k^2), with k in 1/Mpc. It is exact for theories given by the strength of gravity, and the quasi-static limit
  (Pace et al. 2019, arXiv:1902.06978) of Horndeski theories.
- 'violation' : by how much a theory is outside the domain where its perturbations have a solution, 0 inside. Outside, the coefficients are those of another theory, inside.
"""
import jax.numpy as jnp
import numpy as np

from . import constants
from .grid import LNA, cumulative_integral, derivative


def horndeski(background, alpha_K, alpha_B, alpha_M, log_mass2):
    """Horndeski gravity with gravitational waves at the speed of light, from the functions of ln(a) of Bellini & Sawicki (2014).

    The equations are those of Zumalacarregui et al. (2017, arXiv:1605.06102), appendix A, in terms of aH V_X, dV_X / dtau and derivatives with respect to ln(a).
    Dark energy is replaced by its contribution to (aH)', which avoids the difference of large terms at early times.

    A theory is valid if the squared speed of sound of its scalar field is positive, and if alpha_B < 2. Outside, alpha_B and alpha_M are set to 0: gravity is that of general relativity.

    Parameters
    ----------
    background : Background
        Expansion of the universe.
    alpha_K, alpha_B, alpha_M : array
        Functions of ln(a), with the sign of hi_class for ``alpha_B``.
    log_mass2 : array
        Logarithm of the square of the Planck mass, relative to its usual value; its derivative is ``alpha_M``.
    """
    aH2 = background.aH**2
    # 4 pi G a^2 (rho + p) / (aH)^2 of everything but dark energy, and of dark energy: their sum is minus the derivative of ln(H)
    matter, dark = background.rho_plus_p / aH2, background.rho_plus_p_de / aH2
    pressure = background.rho_plus_p - sum(density for name, density in background.densities.items() if name != 'de')  # of everything but dark energy
    dlnH = -(matter + dark)

    def get_field(alpha_B, alpha_M, mass_change):
        """Return the kinetic term, lambda2, and the squared speed of sound times the kinetic term."""
        lambda2 = 2. * dark - 2. * matter * mass_change + alpha_B * dlnH + derivative(alpha_B)
        return alpha_K + 1.5 * alpha_B**2, lambda2, lambda2 + 0.5 * (2. - alpha_B) * (alpha_B + 2. * alpha_M)

    # Whether the theory is valid
    mass_change = jnp.expm1(-log_mass2)  # 1 / mass2 - 1, without rounding errors at early times, when it is tiny
    kinetic, _, sound_speed2 = get_field(alpha_B, alpha_M, mass_change)
    # at the start of the grid, the Planck mass misses its change before
    stable = np.searchsorted(LNA, np.log(1e-7))
    violation = jnp.maximum(jnp.max(-(sound_speed2 / kinetic)[stable:]), 0.) + jnp.maximum(jnp.max(alpha_B) - 1.98, 0.)
    diagnostics = {'violation': violation, 'kinetic': kinetic, 'sound_speed2': sound_speed2 / kinetic}
    alpha_B, alpha_M, mass_change = (jnp.where(violation > 0., 0., value) for value in [alpha_B, alpha_M, mass_change])

    # Functions lambda_i of Zumalacarregui et al.
    kinetic, lambda2, sound_speed2 = get_field(alpha_B, alpha_M, mass_change)
    inverse_mass2, braiding, alpha_B_prime = 1. + mass_change, 2. - alpha_B, derivative(alpha_B)
    friction = braiding * (4. + alpha_M + 2. * dlnH + derivative(jnp.log(kinetic)))
    lambda7 = kinetic / 8. * (friction + lambda2)
    lambda8 = (-lambda2 / 8. * (kinetic - 3. * lambda2 + 3. * alpha_B_prime) - kinetic / 8. * friction
               + braiding / 8. * ((3. * lambda2 - kinetic) * dlnH - 3. * alpha_B * inverse_mass2 * (derivative(pressure) - 2. * pressure) / aH2))
    total, mixing = kinetic * braiding, (alpha_K + 3. * alpha_B) / braiding

    coefficients = {
        'INVERSE_MASS2': inverse_mass2,
        'HALF_ALPHA_M': 0.5 * alpha_M,
        # equation of h'
        'H_CONTRAST': 4. * inverse_mass2 / braiding,
        'H_CURVATURE': 4. / (braiding * aH2),
        'H_FIELD_RATE': -2. * mixing,
        'H_FIELD': -2. * (mixing - 3. * dark + 3. * matter * (2. * mass_change + alpha_B) / braiding),
        'H_FIELD_GRADIENT': -2. * alpha_B / (braiding * aH2),
        # equation of eta'
        'ETA_FIELD_RATE': 0.5 * alpha_B,
        'ETA_FIELD': 0.5 * alpha_B - dark + matter * mass_change,
        # equations of the field and of its derivative
        'FIELD_GROWTH': 1. + dlnH,
        'RATE_FRICTION': 8. * lambda7 / total,
        'RATE_FIELD': 8. * lambda8 / total,
        'RATE_GRADIENT': 2. * sound_speed2 / (total * aH2),
        'RATE_CONTRAST': 2. * lambda2 * inverse_mass2 / total,
        'RATE_PRESSURE': 3. * alpha_B * inverse_mass2 / kinetic}

    # Quasi-static limit: the mass of the field, times kinetic, comes from the derivative of the pressure of everything
    slip, total_pressure = alpha_B + 2. * alpha_M, pressure + background.rho_plus_p_de - background.densities['de']
    field_mass = -3. * (alpha_B * (dlnH * alpha_M - (derivative(total_pressure) - 2. * total_pressure) / aH2) + dlnH * lambda2)
    diagnostics['quasi_static'] = jnp.stack([inverse_mass2, aH2 * field_mass, sound_speed2, (1. + alpha_M) * slip + lambda2])
    return coefficients, diagnostics


def propto_omega(params, background):
    """Horndeski gravity with functions proportional to the fraction of dark energy: alpha_K = c_K Omega_de, alpha_B = c_B Omega_de and alpha_M = c_M Omega_de."""
    Omega_de = background.Omega_de
    alpha_M = params['c_M'] * Omega_de
    return horndeski(background, params['c_K'] * Omega_de, params['c_B'] * Omega_de, alpha_M, cumulative_integral(alpha_M))


def hill_valley(params, background):
    """Horndeski gravity where the Planck mass changes for some time around ``a_t`` (Linder 2018): alpha_M = c_M tanh(u) / cosh(u)^2, with u = tau_M / 2 ln(a / a_t).

    alpha_B = -braiding_ratio alpha_M, with a ratio of 2 for no slip, and alpha_K is constant.
    """
    u = 0.5 * params['tau_M'] * (LNA - jnp.log(params['a_t']))
    sech2 = 4. / (jnp.exp(u) + jnp.exp(-u))**2
    alpha_M = params['c_M'] * jnp.tanh(u) * sech2
    return horndeski(background, params['alpha_K'] * jnp.ones_like(u), -params['braiding_ratio'] * alpha_M, alpha_M, -params['c_M'] / params['tau_M'] * sech2)


def mu_nu(background, mu, nu, mu_transition=0., nu_transition=0., length2=1.):
    """Strengths of gravity relative to general relativity, mu for the gravitational potential Psi and nu for the curvature potential Phi (2 Sigma = mu + nu for lensing):

    k^2 Psi = -4 pi G a^2 mu (rho Delta + 3 (rho + p) sigma), k^2 Phi = -4 pi G a^2 nu rho Delta.

    Phi is divided by 1 + 3 nu g / k^2, with g = 4 pi G a^2 (rho + p). If nu < 0 near the horizon, i.e. mu > 2 Sigma, this vanishes at some k, where the solution diverges.
    A theory is valid if it exceeds 1% of its value in general relativity at any k: for strengths that do not depend on k, nu > 0.01. Outside, nu - 1 is multiplied by a constant
    to satisfy this, which does not change the growth of matter well inside the horizon, as it only depends on mu.

    Parameters
    ----------
    background : Background
        Expansion of the universe.
    mu, nu : float, array
        Strengths at large k, functions of ln(a).
    mu_transition, nu_transition : float, array, optional
        What is added to them, divided by 1 + k^2 ``length2``.
    length2 : float, array, optional
        Square of the comoving length of this transition, in Mpc^2.
    """
    aH2, ones = background.aH**2, jnp.ones_like(background.aH)
    mu, nu, mu_transition, nu_transition, length2 = (value * ones for value in [mu, nu, mu_transition, nu_transition, length2])

    # Decrease of 1 + 3 nu g / k^2 relative to general relativity, for one time in 20, with today
    times = np.arange(len(LNA) - 1, -1, -20)
    k2 = np.append(0., np.geomspace(1e-6, 20., 75))[:, None]**2
    horizon = 3. * background.rho_plus_p[times]
    decrease = jnp.max(horizon / (k2 + horizon) * (1. - nu[times] - nu_transition[times] / (1. + k2 * length2[times])))
    reduction = 1. - 0.99 / jnp.maximum(decrease, 0.99)
    nu, nu_transition = nu + reduction * (1. - nu), (1. - reduction) * nu_transition

    shift = nu_transition * derivative(jnp.log(jnp.maximum(length2, 1e-100)))  # from the change of the length with time
    coefficients = {
        'TRANSITION': length2,
        'NU': nu,
        'NU_T': nu_transition,
        'MU': mu,
        'MU_T': mu_transition,
        'NU_PRIME': derivative(nu),
        'NU_PRIME_T': derivative(nu_transition) - shift,
        'NU_PRIME_T2': shift,
        'MATTER_RHO_PLUS_P': background.rho_plus_p / aH2,
        'TOTAL_RHO_PLUS_P': (background.rho_plus_p + background.rho_plus_p_de) / aH2,
        'HORIZON': 3. * nu * background.rho_plus_p,
        'HORIZON_T': 3. * nu_transition * background.rho_plus_p}
    quasi_static = jnp.stack([mu + mu_transition, ones, length2, length2 * mu / (mu + mu_transition)])
    return coefficients, {'violation': jnp.maximum(decrease - 0.99, 0.), 'quasi_static': quasi_static}


def scalar_tensor(background, mu, mu_transition=0., length2=1.):
    """Strengths of gravity, see :func:`mu_nu`, of theories where light is deflected as in general relativity: Sigma = 1, hence nu = 2 - mu."""
    return mu_nu(background, mu, 2. - mu, mu_transition, -mu_transition, length2)


def mu_sigma(params, background):
    """mu = 1 + mu0 Omega_de(a) / Omega_de(1) and Sigma = 1 + Sigma0 Omega_de(a) / Omega_de(1), at all scales."""
    Omega_de = background.Omega_de
    evolution = Omega_de / Omega_de[-1]
    mu = 1. + params['mu0'] * evolution
    return mu_nu(background, mu, 2. * (1. + params['Sigma0'] * evolution) - mu)


def hu_sawicki(params, background):
    """f(R) gravity of Hu & Sawicki (2007) of exponent ``n_fR``, in the quasi-static limit. fR0 is the amplitude of the field today, as a positive number."""
    # contributions of dark energy and matter to H^2 at late times, in units of (100 km/s/Mpc)^2; the Ricci scalar is 3 (matter / a^3 + 4 dark)
    dark = params['h']**2 * background.Omega_de[-1]
    matter = params['h']**2 - dark
    ricci = matter * jnp.exp(-3. * LNA) + 4. * dark
    power = params['n_fR'] + 2.
    mass2 = constants.hubble**2 * ricci * (ricci / (matter + 4. * dark))**(power - 1.) / ((power - 1.) * params['fR0'])
    # a third of the force of gravity is added within the Compton wavelength
    return scalar_tensor(background, 4. / 3., -1. / 3., np.exp(-2. * LNA) / mass2)


def ndgp(params, background):
    """Normal branch of the model of Dvali, Gabadadze & Porrati, in the quasi-static limit, for the same expansion as without it. omega_rc is (c / (2 r_c H_0))^2 h^2."""
    hubble2 = background.aH**2 * np.exp(-2. * LNA) / constants.hubble**2
    dlnH = -(background.rho_plus_p + background.rho_plus_p_de) / background.aH**2  # derivative of ln(H)
    beta = 1. + jnp.sqrt(hubble2 / params['omega_rc']) * (1. + dlnH / 3.)
    return scalar_tensor(background, 1. + 1. / (3. * beta))


def bertschinger_zukin(params, background):
    """mu = (1 + beta_1 x) / (1 + x), with x = lambda_1^2 k^2 a^exp_s (Bertschinger & Zukin 2008), and Sigma = 1. The length lambda_1 is in Mpc."""
    return scalar_tensor(background, params['beta_1'], 1. - params['beta_1'], params['lambda_1']**2 * jnp.exp(params['exp_s'] * LNA))


def bertschinger_zukin_mass(params, background):
    """The same with the mass of a scalar field that depends on time (arXiv:2208.10508): x = (lambda_a lambda_dS k / (a D))^2, with D = lambda_dS / a^3 + lambda_a, and mu = mu_kinf for large x.

    The lengths lambda_a and lambda_dS are in Mpc. If they have opposite signs, the mass vanishes at some time, when mu = mu_kinf at all scales.
    """
    product2 = (params['lambda_a_BZmass'] * params['lambda_dS_BZmass'])**2
    denominator = (params['lambda_dS_BZmass'] * np.exp(-2. * LNA) + params['lambda_a_BZmass'] * np.exp(LNA))**2
    return scalar_tensor(background, params['mu_kinf_BZmass'], 1. - params['mu_kinf_BZmass'], product2 / jnp.maximum(denominator, 1e-10 * product2 + 1e-30))


def growth_index(params, background):
    """mu for which matter grows at the rate Omega_m(a)^gamma, with gamma = gamma_0 + gamma_a (1 - a), without radiation and at all scales or, if t_k is not 0, well below the scale
    aH / t_k: mu - 1 is then multiplied by k^2 / (k^2 + (t_k aH)^2). Sigma = 1.
    """
    scale_factor, densities = np.exp(LNA), background.densities
    matter = densities['cdm'] + densities['b'] + densities['ncdm']
    Omega_m = matter / (matter + densities['de'])
    dlnH = -1.5 * (matter + background.rho_plus_p_de) / (matter + densities['de'])  # derivative of ln(H)
    gamma = params['gamma_0'] + params['gamma_a'] * (1. - scale_factor)
    mu = 2. / 3. * Omega_m**(gamma - 1.) * (Omega_m**gamma + 2. + dlnH - gamma * (3. + 2. * dlnH) - params['gamma_a'] * scale_factor * jnp.log(Omega_m))
    return scalar_tensor(background, mu, 1. - mu, 1. / ((params['t_k']**2 + 1e-10) * background.aH**2))


def binned(params, background):
    """mu and Sigma constant in four bins of redshift, of the same width up to z_TGR, with transitions of width z_tw between them; general relativity before."""
    redshift = np.exp(-LNA) - 1.

    def function(name):
        values = [params[f'{name}{number}'] for number in range(1, 5)] + [1.]
        steps = [jnp.tanh((redshift - number * params['z_TGR'] / 4.) / params['z_tw']) for number in range(1, 5)]
        return 0.5 * (1. + values[0]) + 0.5 * sum((after - before) * step for before, after, step in zip(values[:-1], values[1:], steps))

    mu = function('mu')
    return mu_nu(background, mu, 2. * function('Sigma') - mu)
