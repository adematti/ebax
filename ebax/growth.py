"""Growth of matter well inside the horizon, once baryons do not feel photons any more: cold dark matter and baryons are two fluids that only feel their gravity.

For each of them, delta' = -theta - g delta and theta' = -(2 + H' / H + d) theta - 3/2 mu (Omega_cdm delta_cdm + Omega_b delta_b), where derivatives are with respect to ln(a), and theta is the
divergence of the velocity divided by aH. mu is the strength of gravity. For cold dark matter only, g is the energy that it receives from dark energy, relative to its own, and d the drag.
"""
import jax
import jax.numpy as jnp
import numpy as np

from .grid import LNA, SPACING, derivative

STRIDE = 10  # points of the grid between two evaluations of the coefficients
NSTEPS = 400
STEP = 2 * STRIDE * SPACING
TIMES = np.arange(len(LNA) - 1 - 2 * STRIDE * NSTEPS, len(LNA), STRIDE)  # from z = 1000 to today: start and middle of each step
NODES = LNA[TIMES[::2]]


def strength_of_gravity(quasi_static, k=None):
    """Strength of gravity at the wavenumber ``k``, in 1/Mpc, from the four functions of time of :mod:`gravity`. Without ``k``, it is nan if it depends on it."""
    h_1, D_0, N_3, N_5 = quasi_static

    def strength(k):
        denominator = D_0 + N_3 * k**2
        same = denominator == 0.  # the scalar field of Horndeski gravity has no effect
        return h_1 * jnp.where(same, 1., (D_0 + N_5 * k**2) / jnp.where(same, 1., denominator))

    if k is not None: return strength(k)
    small_scale, large_scale = strength(10.), strength(1e-3)
    return jnp.where(jnp.max(jnp.abs(small_scale - large_scale)) < 1e-4, small_scale, jnp.nan)


def solve(background, k=None, mass='cb'):
    """Integrate the equations with the Runge-Kutta method of order 4: as they are linear, each step is a matrix.

    Returns
    -------
    log_growth, rate : array
        Logarithm of the density contrast of cold dark matter and baryons, and its derivative with respect to ln(a), at ``NODES``.
    """
    if mass not in ['cb', 'm']: raise ValueError(f"mass must be 'cb' or 'm'; here {mass!r}")
    cdm, b = background.densities['cdm'], background.densities['b']
    fraction_cdm = cdm / (cdm + b)
    clustered = cdm + b
    if mass == 'm' and background.massive_neutrinos is not None: clustered = clustered + background.massive_neutrinos.density - 3. * background.massive_neutrinos.pressure
    attraction = clustered / background.aH**2
    friction = 2. - (background.rho_plus_p + background.rho_plus_p_de - background.curvature) / background.aH**2
    zeros = jnp.zeros_like(LNA)
    drag, exchange = (background.coefficients.get(name, zeros) for name in ['DARK_DRAG', 'DARK_EXCHANGE'])
    functions = [attraction * fraction_cdm, attraction * (1. - fraction_cdm), friction, drag, exchange, fraction_cdm, derivative(fraction_cdm)]
    attraction_cdm, attraction_b, friction, drag, exchange, fraction_cdm, fraction_slope = (function[TIMES] for function in functions)
    if 'quasi_static' in background.diagnostics:
        strength = strength_of_gravity(background.diagnostics['quasi_static'][:, TIMES], k)
        attraction_cdm, attraction_b = strength * attraction_cdm, strength * attraction_b

    # The variables are delta_cdm, theta_cdm, delta_b, theta_b
    zeros, ones, identity = zeros[TIMES], jnp.ones_like(friction), np.eye(4)
    matrices = jnp.stack([jnp.stack(row, axis=-1) for row in [[-exchange, -ones, zeros, zeros], [-attraction_cdm, -friction - drag, -attraction_b, zeros],
                                                              [zeros, zeros, zeros, -ones], [-attraction_cdm, zeros, -attraction_b, -friction]]], axis=-2)
    first, middle = matrices[:-1:2], matrices[1::2]
    second = middle @ (identity + 0.5 * STEP * first)
    third = middle @ (identity + 0.5 * STEP * second)
    fourth = matrices[2::2] @ (identity + STEP * third)
    products = jax.lax.associative_scan(lambda before, after: after @ before, identity + STEP / 6. * (first + 2. * second + 2. * third + fourth))
    # initial rate of the growing mode, that radiation slows down
    ratio = 1.5 * (clustered / (background.densities['g'] + background.densities['ur']))[TIMES[0]]
    start = jnp.stack([1., -ratio / (1. + ratio)] * 2)
    states = jnp.concatenate([start[None], products @ start])

    slopes = jnp.einsum('tij,tj->ti', matrices[::2], states)
    fraction_cdm, fraction_slope = fraction_cdm[::2], fraction_slope[::2]
    delta = fraction_cdm * states[:, 0] + (1. - fraction_cdm) * states[:, 2]
    slope = fraction_cdm * slopes[:, 0] + (1. - fraction_cdm) * slopes[:, 2] + fraction_slope * (states[:, 0] - states[:, 2])
    return jnp.log(delta), slope / delta


def interpolate_cubic(x, values, slopes):
    """Interpolate a function at ``x`` from its values and derivatives at ``NODES``. The result is nan before the first one."""
    index = jnp.clip(jnp.floor((x - NODES[0]) / STEP).astype(int), 0, NSTEPS - 1)
    t = (x - NODES[0]) / STEP - index
    result = (1. + 2. * t) * (1. - t)**2 * values[index] + t**2 * (3. - 2. * t) * values[index + 1] + STEP * t * (1. - t) * ((1. - t) * slopes[index] - t * slopes[index + 1])
    return jnp.where(x < NODES[0], jnp.nan, result)


def compute(background, z, k=None, mass='cb'):
    """Logarithm of the growth factor, and growth rate: see :meth:`background.Background.growth_factor`."""
    lna = -jnp.log1p(jnp.asarray(z, dtype='f8'))

    def compute_at(k):
        log_growth, rate = solve(background, k, mass)
        return jax.jvp(lambda lna: interpolate_cubic(lna, log_growth, rate) - log_growth[-1], (lna,), (jnp.ones_like(lna),))

    if k is None: return compute_at(None)
    k = jnp.asarray(k, dtype='f8')
    return tuple(result.reshape(k.shape + lna.shape) for result in jax.vmap(compute_at)(k.ravel()))
