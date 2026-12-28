"""Early dark energy: scalar field phi of potential V = m^2 f^2 (1 - cos(phi / f))^n (Poulin et al. 2018; Smith, Poulin & Amin 2020)."""
import jax.numpy as jnp
import numpy as np

from . import library
from .grid import LNA, SPACING

STRIDE = library.cpu.SCALAR_FIELD_STRIDE
NSTEPS = int(-np.log(1e-6) / (STRIDE * SPACING))  # from a = 1e-6; before, the field moves slowly
FIRST = len(LNA) - 1 - NSTEPS * STRIDE


def _interpolate(values, slopes):
    """Cubic polynomials between the steps, on the grid of ln(a) from ``FIRST``, from the values and derivatives at each step."""
    t, step = (np.arange(STRIDE) / STRIDE)[:, None], STRIDE * SPACING
    inside = (1. + 2. * t) * (1. - t)**2 * values[:-1] + t**2 * (3. - 2. * t) * values[1:] + t * (1. - t) * step * ((1. - t) * slopes[:-1] - t * slopes[1:])
    return jnp.append(inside.T.ravel(), values[-1])


def compute(params, densities, inertia, inertia_dark):
    """Expansion with the scalar field: densities of all species, inertia of everything but dark energy, conformal Hubble rate, columns of include/ebax/columns.h for the
    perturbations, and mass (1/Mpc) and scale f (reduced Planck mass) of the potential. The density of dark energy is decreased by that of the scalar field today.

    params : with the largest fraction ``f_ede`` of the energy that the field makes, reached at the redshift 10**``log10_z_c``, the initial angle ``theta_i`` = phi / f, and ``n_ede``.
    densities, inertia, inertia_dark : those without it.
    """
    power, square = params['n_ede'], np.exp(-2. * LNA)
    density = sum(densities.values()) * square
    parameters = jnp.stack([jnp.asarray(value, dtype='f8') for value in [params['f_ede'], -jnp.log1p(10.**params['log10_z_c']), params['theta_i'], power]])
    solution = library.scalar_field(parameters, jnp.stack([density, (inertia + inertia_dark) * square], axis=-1), NSTEPS)
    mass2, scale2 = jnp.exp(solution[0])

    def forces(angle):
        """V / f^2, and its first and second derivatives with respect to the angle."""
        height, cosine2 = 2. * jnp.sin(0.5 * angle)**2, jnp.cos(0.5 * angle)**2
        slope = mass2 * height**(power - 1.)
        return slope * height, power * slope * jnp.sin(angle), power * slope * (jnp.cos(angle) + 2. * (power - 1.) * cosine2)

    def hubble2(density, angle, rate): return 2. / 3. * (density + 0.5 * scale2 * forces(angle)[0]) / (1. - scale2 * rate**2 / 6.)

    # at the steps, then everywhere
    angle, rate = solution[1:].T
    at_steps = hubble2(density[FIRST::STRIDE], angle, rate)
    friction = 3. - ((inertia + inertia_dark) * square)[FIRST::STRIDE] / at_steps - 0.5 * scale2 * rate**2
    acceleration = -friction * rate - forces(angle)[1] / at_steps
    # the field and its derivative are proportional to a^4 at the beginning
    push = 1.5 * forces(params['theta_i'])[1] / density[:FIRST]
    angle = jnp.concatenate([params['theta_i'] - push / 20., _interpolate(angle, rate)])
    rate = jnp.concatenate([-push / 5., _interpolate(rate, acceleration)])

    potential, force, curvature = forces(angle)
    aH2 = hubble2(density, angle, rate) / square
    field = 0.25 * aH2 * scale2 * rate**2 + 0.5 * scale2 * potential / square
    decrease = 1. - field[-1] / densities['dark_energy'][-1]
    densities = densities | {'dark_energy': decrease * densities['dark_energy'], 'scalar_field': field}
    aH2, inertia = 2. / 3. * sum(densities.values()), inertia + 0.5 * aH2 * scale2 * rate**2
    scale = jnp.sqrt(scale2)
    columns = {'FIELD_SPEED': 0.5 * scale * rate, 'FIELD_FORCE': 0.5 * scale * force / (square * aH2), 'FIELD_FRICTION': 3. - (inertia + decrease * inertia_dark) / aH2,
               'FIELD_MASS': curvature / (square * aH2)}
    return densities, inertia, decrease * inertia_dark, jnp.sqrt(aH2), columns, {'mass': jnp.sqrt(mass2), 'scale': scale}
