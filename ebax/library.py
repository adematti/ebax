"""Compiled solvers, called from JAX, with their gradients. Sources are in include/ebax, cpu and cuda.

The arguments that define the time axis (start, ends of the steps, phases) and the wavenumbers are constants for the gradients.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from ebaxlib import cpu

from .background import LNA, SPACING

try:
    from ebaxlib import cuda
except ImportError:
    cuda = None

for _platform, _module in {'cpu': cpu, 'CUDA': cuda}.items():
    if _module is None: continue
    for _name, _handler in _module.handlers().items(): jax.ffi.register_ffi_target(f'ebax_{_name}', _handler, platform=_platform)

#: Sizes of the arrays, and choice of the steps, for each content of the universe, see background.py
CONTENTS = {'minimal': cpu.minimal, 'extended': cpu.extended}
RECOMBINATION_NOUTPUTS, RECOMBINATION_NINPUTS = 12, 13
PRECISIONS = {'standard': jnp.float32, 'double': jnp.float64}


def _call(name, outputs, *args):
    """Call a solver on the device of the computation. Under :func:`jax.vmap`, the whole batch goes to the solver at once."""
    outputs = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in outputs]
    return jax.ffi.ffi_call(f'ebax_{name}', outputs, vmap_method='broadcast_all')(*args, start=np.float64(LNA[0]), spacing=np.float64(SPACING))


def _perturbations(content, precision, k, values, slopes, start, initial, step_ends, phase_ends, record):
    nmodes, max_steps = step_ends.shape
    # a trajectory without rows is not recorded
    outputs = [((nmodes, max_steps + 1, CONTENTS[content].NOUTPUTS), PRECISIONS[precision]),
               ((nmodes, max_steps + 1 if record else 0, CONTENTS[content].STATE_SIZE), jnp.float64)]
    return _call(f'perturbations_{content}_{precision}', outputs, k, values, slopes, start, initial, step_ends, phase_ends)


@partial(jax.custom_vjp, nondiff_argnums=(0, 1))
def perturbations(content, precision, k, values, slopes, start, initial, step_ends, phase_ends):
    """Integrate the perturbations of each wavenumber.

    Parameters
    ----------
    content : 'minimal' or 'extended', see background.py.
    precision : 'standard' for single precision, except for tight coupling, or 'double'.
    k : wavenumbers.
    values, slopes : columns of include/ebax/columns.h on the grid of ln(a), and their derivatives, of the type of ``precision``.
    start, initial : ln(a) at the start, and state at that time, of shape (number of wavenumbers, STATE_SIZE).
    step_ends : end of each step, of shape (number of wavenumbers, number of steps).
    phase_ends : last step of each phase, of shape (number of wavenumbers, NPHASES).

    Returns
    -------
    Array of shape (number of wavenumbers, number of steps + 1, NOUTPUTS): density contrasts of cdm, baryons and massive neutrinos, if any, and their
    derivatives with respect to ln(a). That of massive neutrinos is relative to the density that they would have without mass.
    """
    return _perturbations(content, precision, k, values, slopes, start, initial, step_ends, phase_ends, record=False)[0]


def _perturbations_forward(content, precision, *args):
    output, trajectory = _perturbations(content, precision, *args, record=True)
    return output, (args, trajectory)


def _perturbations_backward(content, precision, residuals, output_bar):
    args, trajectory = residuals
    values, initial = args[1], args[4]
    outputs = [(values.shape, values.dtype), (values.shape, values.dtype), (initial.shape, initial.dtype), (trajectory.shape, trajectory.dtype)]
    values_bar, slopes_bar, initial_bar, _ = _call(f'perturbations_adjoint_{content}_{precision}', outputs, *args, trajectory, output_bar)
    return None, values_bar, slopes_bar, None, initial_bar, None, None


perturbations.defvjp(_perturbations_forward, _perturbations_backward)


@jax.custom_vjp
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


def _recombination_forward(*args):
    history = recombination(*args)
    return history, (args, history)


def _recombination_backward(residuals, history_bar):
    (parameters, aH, steps), history = residuals
    jacobians = (len(steps) - 1, RECOMBINATION_NOUTPUTS, RECOMBINATION_NINPUTS)  # work array
    outputs = [(parameters.shape, jnp.float64), (aH.shape, jnp.float64), (jacobians, jnp.float64)]
    parameters_bar, aH_bar, _ = _call('recombination_adjoint', outputs, parameters, aH, steps, history, history_bar)
    return parameters_bar, aH_bar, None


recombination.defvjp(_recombination_forward, _recombination_backward)
