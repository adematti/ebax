"""Compiled solvers, called from JAX, with their first derivatives, in forward and reverse mode. Sources are in include/ebax, cpu and cuda.

The arguments that define the time axis (start, ends of the steps, phases) and the wavenumbers are constants for the derivatives.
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

#: What the solvers of the perturbations include, by name of the solver, see the end of include/ebax/content.h. Each has the names of its coefficients ``COEFFICIENTS``, the sizes of its arrays,
#: ``STATE_SIZE`` and ``NOUTPUTS``, the positions of its hierarchies of multipoles in the state, ``PHOTON`` and ``NEUTRINOS``, its momentum bins, and the function that chooses its steps.
CONTENTS = cpu.CONTENTS
#: Positions within a step, from 0 to 1, where the perturbations are given
STEP_NODES = np.array(cpu.STEP_NODES)
PRECISIONS = {'standard': jnp.float32, 'double': jnp.float64}
RECOMBINATION_NOUTPUTS, RECOMBINATION_NINPUTS = 12, 13  # see include/ebax/recombination.h


def _call(name, outputs, *args):
    """Call a solver on the device of the computation, given the shape and the type of each output. Under :func:`jax.vmap`, the whole batch goes to the solver at once."""
    outputs = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in outputs]
    return jax.ffi.ffi_call(f'ebax_{name}', outputs, vmap_method='broadcast_all')(*args, start=np.float64(LNA[0]), spacing=np.float64(SPACING))


def _output_tangent(tangent, adjoint, output, *inputs_dot):
    """Derivative of ``output`` in the direction ``inputs_dot`` of the inputs, given two functions: ``tangent``, from this direction to this derivative, and its transpose ``adjoint``,
    from the gradient with respect to the output to those with respect to the inputs. JAX calls the first one in forward mode, and the second one in reverse mode.

    They are given to JAX as the last part of the solution of a linear system, (inputs_dot, output_dot), as JAX can transpose and batch these in any order.
    A ``jax.custom_vjp`` cannot be batched inside a gradient, as in ``jax.grad(lambda x: jax.vmap(function)(x).sum())``, and has no forward mode.
    """
    # JAX needs each part of the right-hand side to depend on the direction, even when some inputs do not vary: 0 times their sum is added
    total = sum(jnp.sum(input_dot) for input_dot in inputs_dot)

    def zeros(array): return 0. * jnp.broadcast_to(total, array.shape).astype(array.dtype)

    right_side = [input_dot + zeros(input_dot) for input_dot in inputs_dot], zeros(output)

    def solve(_, right_side):
        return right_side[0], tangent(*right_side[0])

    def transpose_solve(_, right_side):
        inputs_bar, output_bar = right_side
        return [bar + contribution for bar, contribution in zip(inputs_bar, adjoint(output_bar))], output_bar

    return jax.lax.custom_linear_solve(lambda solution: solution, right_side, solve, transpose_solve)[1]


def _perturbations(solver, precision, k, values, slopes, start, initial, step_ends, phase_ends, record):
    """Outputs of the integration and, with ``record``, the state at the start of each step, that the adjoint needs."""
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
    solver : str
        One of :data:`CONTENTS`.
    precision : str
        'standard' for single precision, except for tight coupling, or 'double'.
    k : array
        Wavenumbers, in 1/Mpc.
    values, slopes : array
        Coefficients of the equations on the grid of ln(a), and their derivatives, of the type of ``precision``, see :func:`perturbations.coefficients`.
    start, initial : array
        ln(a) at the start, and state at that time, of shape (number of wavenumbers, STATE_SIZE).
    step_ends : array
        ln(a) at the end of each step, of shape (number of wavenumbers, number of steps).
    phase_ends : array
        Index of the first step after each phase, of shape (number of wavenumbers, NPHASES).

    Returns
    -------
    output : array
        Of shape (number of wavenumbers, number of steps, len(STEP_NODES), NOUTPUTS), see :class:`perturbations.Perturbations`. What comes after the last step of a wavenumber is arbitrary.
    """
    return _perturbations(solver, precision, k, values, slopes, start, initial, step_ends, phase_ends, record=False)[0]


@perturbations.defjvp
def _perturbations_jvp(solver, precision, args, tangents):
    output, trajectory = _perturbations(solver, precision, *args, record=True)
    values, initial = args[1], args[4]

    def tangent(*inputs_dot):
        return _call(f'perturbations_tangent_{solver}_{precision}', [(output.shape, output.dtype)], *args, *inputs_dot)[0]

    def adjoint(output_bar):
        # for the values, the slopes and the initial state; the last one is a work array
        outputs = [(values.shape, values.dtype), (values.shape, values.dtype), (initial.shape, initial.dtype), (trajectory.shape, trajectory.dtype)]
        return _call(f'perturbations_adjoint_{solver}_{precision}', outputs, *args, trajectory, output_bar)[:3]

    return output, _output_tangent(tangent, adjoint, output, tangents[1], tangents[2], tangents[4])


@jax.custom_jvp
def recombination(params, aH, steps):
    """Integrate the recombination history.

    Parameters
    ----------
    params : array
        Temperature of the CMB (K), density of hydrogen nuclei today (1/m^3), number of helium nuclei per hydrogen nucleus.
    aH : array
        Conformal Hubble rate on the grid of ln(a), in 1/Mpc.
    steps : array
        ln(a) at the start of the first step, and at the end of each.

    Returns
    -------
    history : array
        Of shape (number of steps + 1, 12): x_H, x_He and the matter temperature relative to radiation, at the start of each step and at the end,
        then the coefficients of their interpolation, see include/ebax/rodas5p.h.
    """
    return _call('recombination', [((len(steps), RECOMBINATION_NOUTPUTS), jnp.float64)], params, aH, steps)[0]


@recombination.defjvp
def _recombination_jvp(args, tangents):
    params, aH, steps = args
    history = recombination(*args)

    def tangent(*inputs_dot):
        return _call('recombination_tangent', [(history.shape, jnp.float64)], *args, *inputs_dot)[0]

    def adjoint(history_bar):
        jacobians = (len(steps) - 1, RECOMBINATION_NOUTPUTS, RECOMBINATION_NINPUTS)  # work array
        outputs = [(params.shape, jnp.float64), (aH.shape, jnp.float64), (jacobians, jnp.float64)]
        return _call('recombination_adjoint', outputs, *args, history, history_bar)[:2]

    return history, _output_tangent(tangent, adjoint, history, *tangents[:2])


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def scalar_field(params, species, nsteps):
    """Find the mass and the scale of the potential of a scalar field, and integrate its motion until today.

    Parameters
    ----------
    params : array
        Largest fraction of the energy that the field makes, ln(a) at that time, initial value of the field and power of the potential, see include/ebax/scalar_field.h.
    species : array
        4 pi G rho and 4 pi G (rho + p) of everything else on the grid of ln(a), in 1/Mpc^2, of shape (number of points, 2).
    nsteps : int
        Number of steps, each of cpu.SCALAR_FIELD_STRIDE points of the grid.

    Returns
    -------
    solution : array
        Of shape (number of steps + 2, 2): logarithms of the squares of the mass and of the scale, then the field and its derivative with respect to ln(a), at the start of each
        step and at the end.
    """
    return _call('scalar_field', [((nsteps + 2, 2), jnp.float64)], params, species)[0]


@scalar_field.defjvp
def _scalar_field_jvp(nsteps, args, tangents):
    solution = scalar_field(*args, nsteps)

    def tangent(*inputs_dot):
        return _call('scalar_field_tangent', [(solution.shape, jnp.float64)], *args, solution, *inputs_dot)[0]

    def adjoint(solution_bar):
        jacobians = (nsteps, 2, cpu.SCALAR_FIELD_NINPUTS)  # work array
        outputs = [(array.shape, jnp.float64) for array in args] + [(jacobians, jnp.float64)]
        return _call('scalar_field_adjoint', outputs, *args, solution, solution_bar)[:2]

    return solution, _output_tangent(tangent, adjoint, solution, *tangents)
