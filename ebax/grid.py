"""Grid of ln(a) on which the functions of time are tabulated, and operations on it."""
import jax.numpy as jnp
import numpy as np

#: Uniform grid of ln(a), until today
LNA = np.linspace(np.log(1e-9), 0., 24000)
SPACING = float(LNA[-1] - LNA[0]) / (len(LNA) - 1)


def cumulative_integral(values):
    """Integral of ``values`` over ln(a) from the start of the grid, along the last axis, with the trapezoidal rule."""
    steps = 0.5 * (values[..., 1:] + values[..., :-1]) * SPACING
    return jnp.concatenate([jnp.zeros(values.shape[:-1] + (1,)), jnp.cumsum(steps, axis=-1)], axis=-1)


def integral_until_today(values):
    """Integral of ``values`` over ln(a) from each point of the grid until today. It is more accurate at late times than a difference of :func:`cumulative_integral`."""
    return cumulative_integral(values[::-1])[::-1]


def derivative(values):
    """Derivative of ``values`` with respect to ln(a), along the first axis, from finite differences of the second order."""
    first = -1.5 * values[:1] + 2. * values[1:2] - 0.5 * values[2:3]
    last = 1.5 * values[-1:] - 2. * values[-2:-1] + 0.5 * values[-3:-2]
    return jnp.concatenate([first, 0.5 * (values[2:] - values[:-2]), last]) / SPACING
