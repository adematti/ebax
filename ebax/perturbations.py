"""Scalar perturbations: coefficients of their equations, initial conditions, and integration.

The equations are in include/ebax/synchronous.h, and the integration in include/ebax/integrate.h. The steps are chosen in :mod:`steps`. Lengths are in Mpc.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import solvers
from .grid import LNA, derivative
from .interpolation import interpolate
from .thermodynamics import BEFORE_REIONIZATION

# First variables of the solvers, see include/ebax/synchronous.h; THETA_B is theta_b / k
ETA, DELTA_CDM, DELTA_B, THETA_B = range(4)


def coefficients(thermodynamics):
    """Coefficients of the equations, declared in include/ebax/content.h, for the solver of this cosmology.

    Returns
    -------
    values, slopes : array
        The coefficients, without the powers of k, and their derivatives with respect to ln(a), of shape (len(LNA), number of coefficients).
    """
    background, opacity = thermodynamics.background, thermodynamics.opacity
    solver, densities, aH, curvature = solvers.CONTENTS[background.solver], background.densities, background.aH, background.curvature
    drag = 4. * densities['g'] / (3. * densities['b']) * opacity
    # those of the solver are selected at the end
    coefficients = {'INVERSE_AH': 1. / aH, 'INVERSE_AH2': 1. / aH**2, 'SCATTERING': opacity / aH, 'INVERSE_TAU': 1. / (aH * background.tau),
                    'SOUND_SPEED2': thermodynamics.cs2_b / aH, 'DRAG': drag / aH, 'DRAG_CONFORMAL': drag, 'RADIATION': densities['g'] + densities['ur']}
    coefficients |= {f'DENSITY_{name.upper()}': densities[name] / aH**2 for name in ['cdm', 'b', 'g', 'ur']}
    coefficients |= {f'FLUX_{name.upper()}': densities[name] / aH for name in ['b', 'g', 'ur']}
    # dark energy as a fluid
    coefficients |= {'RHO_PLUS_P': background.rho_plus_p - curvature, 'RHO_PLUS_P_DE': background.rho_plus_p_de, 'RHO_PLUS_P_RATIO': background.rho_plus_p_de / background.rho_plus_p}
    coefficients |= {'CURVATURE_SQUARE': curvature * jnp.ones_like(aH), 'CURVATURE_DENSITY': curvature / aH**2, 'CURVATURE_STREAMING': curvature / aH}
    if background.massive_neutrinos is not None:
        massive_neutrinos = background.massive_neutrinos
        coefficients |= {'DENSITY_NCDM': massive_neutrinos.density_massless / aH**2, 'FLUX_NCDM': massive_neutrinos.density_massless / aH}
        for index, node in enumerate(solver.MOMENTUM_NODES, start=1):
            velocity, survival = node / jnp.sqrt(node**2 + massive_neutrinos.mass**2), background.coefficients.get(f'SURVIVAL_{index}', 1.)
            coefficients |= {f'STREAMING_SPEED_{index}': velocity / aH, f'SPEED_{index}': survival * velocity, f'INVERSE_SPEED_{index}': survival / velocity,
                             f'CURVATURE_STREAMING_{index}': curvature * velocity / aH}
    coefficients |= background.coefficients
    values = jnp.stack([coefficients[name] for name in solver.COEFFICIENTS], axis=1)
    return values, derivative(values)


def initial_conditions(k, thermodynamics):
    """Adiabatic initial conditions (Ma & Bertschinger 1995, with the terms of curvature), for a unit curvature perturbation.

    Returns
    -------
    start : array
        ln(a) at the start of the integration, for each wavenumber: well before it enters the horizon, and while photons and baryons are tightly coupled.
    initial : array
        State at that time, of shape (len(k), number of variables).
    """
    background = thermodynamics.background
    solver, densities, early = solvers.CONTENTS[background.solver], background.densities, slice(BEFORE_REIONIZATION)
    start = jnp.minimum(interpolate(0.05 / k, background.tau, LNA), interpolate(0.0015, background.aH[early] / thermodynamics.opacity[early], LNA[early]))
    start = jax.lax.stop_gradient(start)
    # fraction of neutrinos in radiation; massive ones are relativistic at that time
    neutrinos = densities['ur'][0]
    if background.massive_neutrinos is not None: neutrinos = neutrinos + densities['ncdm'][0]
    fraction = neutrinos / (densities['g'][0] + neutrinos)
    ktau = k * interpolate(start, LNA, background.tau)
    flatness = 1. - 3. * background.curvature / k**2
    delta_g, velocity = -flatness * ktau**2 / 3., -flatness * ktau**3 / 36.  # velocity is theta / k, the same for baryons and photons
    state = {ETA: 1. - ktau**2 * (15. * flatness - 10. + 4. * flatness * fraction) / (12. * (15. + 4. * fraction)),
             DELTA_CDM: 0.75 * delta_g, DELTA_B: 0.75 * delta_g, THETA_B: velocity,
             solver.PHOTON: delta_g, solver.PHOTON + 1: 4. / 3. * velocity}
    for first in solver.NEUTRINOS:  # massless ones, and each momentum of massive ones
        state |= {first: delta_g, first + 1: 4. / 3. * velocity * (23. + 4. * fraction) / (15. + 4. * fraction), first + 2: 4. * flatness * ktau**2 / (45. + 12. * fraction)}
    return start, jnp.stack([state.get(index, jnp.zeros_like(k)) for index in range(solver.STATE_SIZE)], axis=-1)


@jax.tree_util.register_dataclass
@dataclass
class Perturbations:
    """Perturbations, for a unit curvature perturbation, at a few positions in each step, ``solvers.STEP_NODES``.

    The quantities are, in the order of ``NAMES`` and of ``Observable`` in include/ebax/content.h:

    - 'delta_cdm', 'delta_b' : density contrasts in the synchronous gauge.
    - 'theta_cdm' : divergence theta of the velocity of cold dark matter in the Newtonian gauge, divided by aH.
    - 'velocity_b' : theta / k for baryons, in the Newtonian gauge.
    - 'monopole' : Theta_0 + psi for photons in the Newtonian gauge, 0 once radiation is dropped.
    - 'polarization' : F_2 + G_0 + G_2, eight times the source of polarization, 0 once radiation is dropped.
    - 'weyl' : Weyl potential (phi + psi) / 2.
    - 'delta_rho_ncdm' : perturbation of the density of massive neutrinos, if any, relative to the density that they would have without mass.
    """
    NAMES = ['delta_cdm', 'delta_b', 'theta_cdm', 'velocity_b', 'monopole', 'polarization', 'weyl', 'delta_rho_ncdm']

    lna: jax.Array  # start of each step and end of the last one, of shape (number of wavenumbers, number of steps + 1)
    values: jax.Array  # of shape (number of wavenumbers, number of steps, len(solvers.STEP_NODES), 7 or 8)

    @classmethod
    def compute(cls, thermodynamics, grid, precision='standard', clip=False):
        """Integrate the equations.

        Parameters
        ----------
        thermodynamics : Thermodynamics
            Thermal history, with the expansion.
        grid : steps.StepGrid
            Wavenumbers, and time steps.
        precision : str, optional
            'standard' for single precision, except for tight coupling, or 'double'.
        clip : bool, optional
            Outside the domain of validity of the theory (``background.diagnostics['violation']`` > 0), give the perturbations of another theory, inside, instead of nan.
        """
        background = thermodynamics.background
        values, slopes = (array.astype(solvers.PRECISIONS[precision]) for array in coefficients(thermodynamics))
        k = jnp.asarray(grid.wavenumbers(background))
        start, initial = initial_conditions(k, thermodynamics)
        step_ends = grid.step_ends(start, thermodynamics)
        output = solvers.perturbations(background.solver, precision, k, values, slopes, start, initial, step_ends, jnp.asarray(grid.phase_ends, dtype=jnp.int32))
        if not clip and 'violation' in background.diagnostics: output = jnp.where(background.diagnostics['violation'] > 0., jnp.nan, output)
        return cls(lna=jnp.concatenate([start[:, None], step_ends], axis=1), values=output)

    def at(self, lna, names=None):
        """Interpolate perturbations at the given ln(a). They are 0 before the start of the integration.

        Parameters
        ----------
        lna : array
            ln(a), of any size.
        names : list of str, optional
            Quantities among ``NAMES``; all by default. It is faster for a few that follow each other in this list.

        Returns
        -------
        perturbations : dict
            Arrays of shape (len(lna), number of wavenumbers).
        """
        names = names or self.NAMES[:self.values.shape[-1]]
        indices = [self.NAMES.index(name) for name in names]
        selection = slice(min(indices), max(indices) + 1)
        nodes = solvers.STEP_NODES
        scales = np.array([np.prod(node - np.delete(nodes, index)) for index, node in enumerate(nodes)])

        def in_step(target, ends, values):
            """Polynomial through the nodes of the step that contains ``target``, like the continuous extension of the integrator."""
            step = jnp.clip(jnp.searchsorted(ends, target, side='left', method='scan_unrolled') - 1, 0, len(values) - 1)
            t = jnp.clip((target - ends[step]) / (ends[step + 1] - ends[step]), 0., 1.)
            weights = jnp.stack([jnp.prod(jnp.delete(t - nodes, node, assume_unique_indices=True)) for node in range(len(nodes))]) / scales
            return jnp.where(target < ends[0], 0., weights @ values[step])

        values = jax.vmap(jax.vmap(in_step, in_axes=(None, 0, 0)), in_axes=(0, None, None))(jnp.atleast_1d(lna), self.lna, self.values[..., selection])
        perturbations = dict(zip(self.NAMES[selection], jnp.moveaxis(values, -1, 0)))
        return {name: perturbations[name] for name in names}
