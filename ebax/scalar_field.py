"""Early dark energy: scalar field phi of potential V = m^2 f^2 (1 - cos(phi / f))^n (Poulin et al. 2018; Smith, Poulin & Amin 2020)."""
import jax.numpy as jnp
import numpy as np

from . import solvers
from .grid import LNA, SPACING

STRIDE = solvers.cpu.SCALAR_FIELD_STRIDE  # points of LNA in each step
NSTEPS = int(-np.log(1e-6) / (STRIDE * SPACING))  # from a = 1e-6; before, the field moves slowly
FIRST = len(LNA) - 1 - NSTEPS * STRIDE


def interpolate_steps(values, slopes):
    """Cubic polynomials between the steps, on the grid of ln(a) from ``FIRST``, from the values and derivatives at each step."""
    t, step = (np.arange(STRIDE) / STRIDE)[:, None], STRIDE * SPACING
    inside = (1. + 2. * t) * (1. - t)**2 * values[:-1] + t**2 * (3. - 2. * t) * values[1:] + t * (1. - t) * step * ((1. - t) * slopes[:-1] - t * slopes[1:])
    return jnp.append(inside.T.ravel(), values[-1])


def compute(params, densities, rho_plus_p, rho_plus_p_de):
    """Add the scalar field to the expansion. The density of dark energy is decreased by that of the field today.

    Parameters
    ----------
    params : dict
        With the largest fraction ``f_ede`` of the energy that the field makes, reached at the redshift 10**``log10_z_c``, the initial angle ``theta_i`` = phi / f, and ``n_ede``.
    densities, rho_plus_p, rho_plus_p_de : dict, array
        Those without the field, see :class:`background.Background`.

    Returns
    -------
    densities, rho_plus_p, rho_plus_p_de, aH : dict, array
        Those with the field. It counts in ``rho_plus_p``.
    coefficients : dict
        Coefficients of the perturbations.
    diagnostics : dict
        Mass (1/Mpc) and scale f (reduced Planck mass) of the potential.
    """
    exponent, inverse_a2 = params['n_ede'], np.exp(-2. * LNA)
    density = sum(densities.values()) * inverse_a2  # 4 pi G rho of everything else
    field_params = jnp.stack([jnp.asarray(value, dtype='f8') for value in [params['f_ede'], -jnp.log1p(10.**params['log10_z_c']), params['theta_i'], exponent]])
    solution = solvers.scalar_field(field_params, jnp.stack([density, (rho_plus_p + rho_plus_p_de) * inverse_a2], axis=-1), NSTEPS)
    mass2, scale2 = jnp.exp(solution[0])

    def potential(angle):
        """V / f^2, and its first and second derivatives with respect to the angle."""
        height, cosine2 = 2. * jnp.sin(0.5 * angle)**2, jnp.cos(0.5 * angle)**2  # 1 - cos(angle), (1 + cos(angle)) / 2
        factor = mass2 * height**(exponent - 1.)
        return factor * height, exponent * factor * jnp.sin(angle), exponent * factor * (jnp.cos(angle) + 2. * (exponent - 1.) * cosine2)

    def hubble2(density, angle, rate):
        """Square of the Hubble rate, with the kinetic energy of the field: ``rate`` is the derivative of the angle with respect to ln(a)."""
        return 2. / 3. * (density + 0.5 * scale2 * potential(angle)[0]) / (1. - scale2 * rate**2 / 6.)

    # The angle and its derivative, at the steps, then on the whole grid
    angle, rate = solution[1:].T
    hubble2_steps = hubble2(density[FIRST::STRIDE], angle, rate)
    friction = 3. - ((rho_plus_p + rho_plus_p_de) * inverse_a2)[FIRST::STRIDE] / hubble2_steps - 0.5 * scale2 * rate**2
    acceleration = -friction * rate - potential(angle)[1] / hubble2_steps
    # the field and its derivative are proportional to a^4 at the beginning
    early_push = 1.5 * potential(params['theta_i'])[1] / density[:FIRST]
    angle = jnp.concatenate([params['theta_i'] - early_push / 20., interpolate_steps(angle, rate)])
    rate = jnp.concatenate([-early_push / 5., interpolate_steps(rate, acceleration)])

    height, slope, second_derivative = potential(angle)
    aH2 = hubble2(density, angle, rate) / inverse_a2
    density_scf = 0.25 * aH2 * scale2 * rate**2 + 0.5 * scale2 * height / inverse_a2
    decrease = 1. - density_scf[-1] / densities['de'][-1]
    densities = densities | {'de': decrease * densities['de'], 'scf': density_scf}
    aH2, rho_plus_p = 2. / 3. * sum(densities.values()), rho_plus_p + 0.5 * aH2 * scale2 * rate**2
    scale = jnp.sqrt(scale2)
    coefficients = {'FIELD_SPEED': 0.5 * scale * rate, 'FIELD_FORCE': 0.5 * scale * slope / (inverse_a2 * aH2), 'FIELD_FRICTION': 3. - (rho_plus_p + decrease * rho_plus_p_de) / aH2,
                    'FIELD_MASS': second_derivative / (inverse_a2 * aH2)}
    return densities, rho_plus_p, decrease * rho_plus_p_de, jnp.sqrt(aH2), coefficients, {'mass': jnp.sqrt(mass2), 'scale': scale}
