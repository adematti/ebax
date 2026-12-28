"""Grid of ln(a) on which the functions of time are tabulated, and operations on it."""
import jax.numpy as jnp
import numpy as np

#: Uniform grid of ln(a).
LNA = np.linspace(np.log(1e-9), 0., 24000)
SPACING = float(LNA[-1] - LNA[0]) / (len(LNA) - 1)


def cumulative_integral(values):
    """Integral of ``values`` over ln(a) from the start of the grid along the last axis, with the trapezoidal rule."""
    steps = 0.5 * (values[..., 1:] + values[..., :-1]) * SPACING
    return jnp.concatenate([jnp.zeros(values.shape[:-1] + (1,)), jnp.cumsum(steps, axis=-1)], axis=-1)


def derivative(values):
    """Derivative of ``values`` with respect to ln(a) along the first axis, from finite differences of the second order."""
    first, last = -1.5 * values[:1] + 2. * values[1:2] - 0.5 * values[2:3], 1.5 * values[-1:] - 2. * values[-2:-1] + 0.5 * values[-3:-2]
    return jnp.concatenate([first, 0.5 * (values[2:] - values[:-2]), last]) / SPACING


def interpolate(x, nodes, values):
    """Linear interpolation, like ``jnp.interp`` for increasing nodes, with a search that compiles to a single operation on a GPU."""
    nodes, values = jnp.asarray(nodes), jnp.asarray(values)  # NumPy arrays cannot be indexed by traced integers
    index = jnp.clip(jnp.searchsorted(nodes, x, side='right', method='scan_unrolled'), 1, len(nodes) - 1)
    fraction = jnp.clip((x - nodes[index - 1]) / (nodes[index] - nodes[index - 1]), 0., 1.)
    return values[index - 1] + fraction * (values[index] - values[index - 1])


def curved_radius(distance, curvature):
    """Radius of a sphere of area 4 pi radius^2 at this distance in a space of curvature K: sin(sqrt(K) distance) / sqrt(K), or sinh(sqrt(-K) distance) / sqrt(-K)."""
    square = curvature * distance**2
    closed, opened = jnp.sqrt(jnp.where(square > 1e-3, square, 1.)), jnp.sqrt(jnp.where(square < -1e-3, -square, 1.))
    ratio = 1. - square / 6. + square**2 / 120. - square**3 / 5040.
    return distance * jnp.where(square > 1e-3, jnp.sin(closed) / closed, jnp.where(square < -1e-3, jnp.sinh(opened) / opened, ratio))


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
