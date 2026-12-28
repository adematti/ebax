"""Compiled solvers, called from JAX, with their gradients. Sources are in include/ebax, cpu and cuda.

The arguments that define the time axis (start, ends of the steps, phases) and the wavenumbers are constants for the gradients.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from ebaxlib import cpu

from .grid import LNA, SPACING

try:
    from ebaxlib import cuda
except ImportError:
    cuda = None

for _platform, _module in {'cpu': cpu, 'CUDA': cuda}.items():
    if _module is None: continue
    for _name, _handler in _module.handlers().items(): jax.ffi.register_ffi_target(f'ebax_{_name}', _handler, platform=_platform)

#: Columns, sizes of the arrays, and choice of the steps, for each solver of the perturbations, see the end of include/ebax/columns.h
CONTENTS = cpu.CONTENTS
RECOMBINATION_NOUTPUTS, RECOMBINATION_NINPUTS = 12, 13
#: Positions within a step, from 0 to 1, where the perturbations are given
STEP_NODES = np.array(cpu.STEP_NODES)
PRECISIONS = {'standard': jnp.float32, 'double': jnp.float64}


def _call(name, outputs, *args):
    """Call a solver on the device of the computation. Under :func:`jax.vmap`, the whole batch goes to the solver at once."""
    outputs = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in outputs]
    return jax.ffi.ffi_call(f'ebax_{name}', outputs, vmap_method='broadcast_all')(*args, start=np.float64(LNA[0]), spacing=np.float64(SPACING))


def _forward_mode(output, *tangents):
    """Tangent of a solver's output on the host: 0 if its inputs do not vary, the only case in which it is known."""
    if any(np.any(tangent) for tangent in tangents):
        raise NotImplementedError('the solvers of ebax only have reverse-mode derivatives: use jax.grad or jax.vjp, not jax.jvp or jax.jacfwd')
    return np.zeros_like(output)


def _output_tangent(adjoint, output, *tangents):
    """Tangent of ``output``, as a linear function of ``tangents``, of which only the transpose is known: ``adjoint``, from the gradient with respect to the
    output to those with respect to the inputs.

    It is given to JAX as the last part of the solution of a linear system, (tangents, output_tangent), as JAX can transpose and batch these in any order.
    A ``jax.custom_vjp`` cannot be batched inside a gradient, as in ``jax.grad(lambda x: jax.vmap(function)(x).sum())``.
    """
    # JAX needs each part of the right-hand side to depend on the tangents, even when some inputs do not vary: 0 times their sum is added
    total = sum(jnp.sum(tangent) for tangent in tangents)
    zeros = lambda array: 0. * jnp.broadcast_to(total, array.shape).astype(array.dtype)
    right_side = [tangent + zeros(tangent) for tangent in tangents], zeros(output)

    def solve(_, right_side):
        tangents, zero = right_side
        return tangents, jax.pure_callback(_forward_mode, zero, zero, *tangents, vmap_method='broadcast_all')

    def transpose_solve(_, right_side):
        tangents_bar, output_bar = right_side
        return [bar + contribution for bar, contribution in zip(tangents_bar, adjoint(output_bar))], output_bar

    return jax.lax.custom_linear_solve(lambda solution: solution, right_side, solve, transpose_solve)[1]


def _perturbations(solver, precision, k, values, slopes, start, initial, step_ends, phase_ends, record):
    nmodes, max_steps = step_ends.shape
    # a trajectory without rows is not recorded
    outputs = [((nmodes, max_steps, len(STEP_NODES), CONTENTS[solver].NOUTPUTS), PRECISIONS[precision]),
               ((nmodes, max_steps if record else 0, CONTENTS[solver].STATE_SIZE), jnp.float64)]
    return _call(f'perturbations_{solver}_{precision}', outputs, k, values, slopes, start, initial, step_ends, phase_ends)


@partial(jax.custom_jvp, nondiff_argnums=(0, 1))
def perturbations(solver, precision, k, values, slopes, start, initial, step_ends, phase_ends):
    """Integrate the perturbations of each wavenumber.

    Parameters
    ----------
    solver : one of ``CONTENTS``, see background.py.
    precision : 'standard' for single precision, except for tight coupling, or 'double'.
    k : wavenumbers.
    values, slopes : columns of include/ebax/columns.h on the grid of ln(a), and their derivatives, of the type of ``precision``.
    start, initial : ln(a) at the start, and state at that time, of shape (number of wavenumbers, STATE_SIZE).
    step_ends : end of each step, of shape (number of wavenumbers, number of steps).
    phase_ends : last step of each phase, of shape (number of wavenumbers, NPHASES).

    Returns
    -------
    Array of shape (number of wavenumbers, number of steps, len(STEP_NODES), NOUTPUTS), see :class:`perturbations.Perturbations`. There are zeros after the last
    step.
    """
    return _perturbations(solver, precision, k, values, slopes, start, initial, step_ends, phase_ends, record=False)[0]


@perturbations.defjvp
def _perturbations_jvp(solver, precision, args, tangents):
    output, trajectory = _perturbations(solver, precision, *args, record=True)
    values, initial = args[1], args[4]

    def adjoint(output_bar):
        outputs = [(values.shape, values.dtype), (values.shape, values.dtype), (initial.shape, initial.dtype), (trajectory.shape, trajectory.dtype)]
        return _call(f'perturbations_adjoint_{solver}_{precision}', outputs, *args, trajectory, output_bar)[:3]

    return output, _output_tangent(adjoint, output, tangents[1], tangents[2], tangents[4])


@jax.custom_jvp
def recombination(parameters, aH, steps):
    """Integrate the recombination history.

    Parameters
    ----------
    parameters : temperature of the CMB (K), density of hydrogen nuclei today (1/m^3), number of helium nuclei per hydrogen nucleus.
    aH : conformal Hubble rate on the grid of ln(a), in 1/Mpc.
    steps : ln(a) at the start of the first step, and at the end of each.

    Returns
    -------
    Array of shape (number of steps + 1, 12): x_H, x_He and the matter temperature relative to radiation, at the start of each step and at the end,
    then the coefficients of their interpolation, see include/ebax/rodas5p.h.
    """
    return _call('recombination', [((len(steps), RECOMBINATION_NOUTPUTS), jnp.float64)], parameters, aH, steps)[0]


@recombination.defjvp
def _recombination_jvp(args, tangents):
    parameters, aH, steps = args
    history = recombination(*args)

    def adjoint(history_bar):
        jacobians = (len(steps) - 1, RECOMBINATION_NOUTPUTS, RECOMBINATION_NINPUTS)  # work array
        outputs = [(parameters.shape, jnp.float64), (aH.shape, jnp.float64), (jacobians, jnp.float64)]
        return _call('recombination_adjoint', outputs, *args, history, history_bar)[:2]

    return history, _output_tangent(adjoint, history, *tangents[:2])


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def scalar_field(parameters, species, nsteps):
    """Find the mass and the scale of the potential of a scalar field, and integrate its motion until today.

    Parameters
    ----------
    parameters : largest fraction of the energy that the field makes, ln(a) at that time, initial value of the field and power of the potential, see include/ebax/scalar_field.h.
    species : 4 pi G rho and 4 pi G (rho + p) of everything else on the grid of ln(a), in 1/Mpc^2, of shape (number of points, 2).
    nsteps : number of steps, each of cpu.SCALAR_FIELD_STRIDE points of the grid.

    Returns
    -------
    Array of shape (number of steps + 2, 2): logarithms of the squares of the mass and of the scale, then the field and its derivative with respect to ln(a), at the start of each
    step and at the end.
    """
    return _call('scalar_field', [((nsteps + 2, 2), jnp.float64)], parameters, species)[0]


@scalar_field.defjvp
def _scalar_field_jvp(nsteps, args, tangents):
    output = scalar_field(*args, nsteps)

    def adjoint(output_bar):
        outputs = [(array.shape, jnp.float64) for array in args] + [((nsteps, 2, cpu.SCALAR_FIELD_NINPUTS), jnp.float64)]  # the last one is a work array
        return _call('scalar_field_adjoint', outputs, *args, output, output_bar)[:2]

    return output, _output_tangent(adjoint, output, *tangents)
