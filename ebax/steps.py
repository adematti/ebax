"""Phases of the integration of the perturbations, i.e. approximations, and choice of the time steps.

The steps are chosen once, with control of the error, for a fiducial cosmology and possibly others around it. They are then stretched, for any cosmology, with the times at which phases end.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import solvers
from .grid import LNA, SPACING, cumulative_integral
from .interpolation import interpolate
from .perturbations import coefficients, initial_conditions
from .thermodynamics import BEFORE_REIONIZATION

# Phases by order in time, see include/ebax/integrate.h: tight coupling, with relativistic massive neutrinos, without, and well inside the horizon, with fewer multipoles of neutrinos;
# all multipoles of photons, and the same well inside the horizon; without radiation, and the same with fewer multipoles of massive neutrinos.
NPHASES = solvers.cpu.NPHASES
TIGHT_RELATIVISTIC, TIGHT, TIGHT_INSIDE_HORIZON, FULL, FULL_INSIDE_HORIZON, WITHOUT_RADIATION, WITHOUT_RADIATION_SHORT = range(NPHASES)


@dataclass(frozen=True)
class PhaseSwitches:
    """Conditions at which the set of variables changes.

    Attributes
    ----------
    z_relativistic : float
        Redshift until which massive neutrinos follow massless ones.
    tight_k, tight_aH : float
        Tight coupling ends when k / kappa' or aH / kappa' exceeds these values.
    inside_ktau : float
        Fewer multipoles of neutrinos are followed when k tau exceeds this value...
    inside_z : float
        ... if this happens before this redshift, when massive neutrinos are fast.
    short_k : float
        They are followed until today for wavenumbers above this value (1/Mpc), and otherwise only until radiation is dropped.
    streaming_ktau, streaming_scattering : float
        Radiation is dropped when k tau exceeds the first value and kappa' tau is below the second one...
    streaming_damping : float
        ... or when k tau exceeds the first value and k / k_D exceeds this one, k_D being the damping wavenumber of the photons.
    """
    z_relativistic: float = 5e4
    tight_k: float = 0.02
    tight_aH: float = 0.01
    inside_ktau: float = 30.
    inside_z: float = 2000.
    short_k: float = 3.
    streaming_ktau: float = 120.
    streaming_scattering: float = 0.2
    streaming_damping: float = 16.

    def times(self, k, thermodynamics):
        """Times of the switches for each wavenumber, 0 if never.

        Returns
        -------
        tight_end, inside, radiation_end : array
            ln(a) at which tight coupling ends, fewer multipoles of neutrinos are needed, and radiation is dropped.
        """
        background = thermodynamics.background
        # Damping wavenumber k_D, with the usual ratio of baryons and photons
        ratio = 0.75 * background.densities['b'] / background.densities['g']
        inverse_kd2 = cumulative_integral((ratio**2 / (1. + ratio) + 16. / 15.) / (6. * (1. + ratio) * thermodynamics.opacity * background.aH))
        early = slice(BEFORE_REIONIZATION)  # where the mean free path of photons increases
        lna, opacity = LNA[early], thermodynamics.opacity[early]
        tight_end = jnp.minimum(interpolate(self.tight_k / k, 1. / opacity, lna), interpolate(self.tight_aH, background.aH[early] / opacity, lna))
        inside = interpolate(self.inside_ktau / k, background.tau, LNA)
        damped = interpolate((self.streaming_damping / k)**2, inverse_kd2, LNA)
        decoupled = interpolate(1. / self.streaming_scattering, 1. / (opacity * background.tau[early]), lna)
        radiation_end = jnp.maximum(interpolate(self.streaming_ktau / k, background.tau, LNA), jnp.minimum(damped, decoupled))
        return tight_end, inside, radiation_end


def merge_steps(edges):
    """Edges of steps from 0 to 1 that are, at any time, as short as the shortest ones in ``edges``, a list of such edges."""
    if len(edges) == 1: return edges[0]
    points = np.unique(np.concatenate(edges))
    middles = (points[1:] + points[:-1]) / 2.
    density = np.max([1. / np.diff(item)[np.searchsorted(item, middles) - 1] for item in edges], axis=0)
    count = np.concatenate([[0.], np.cumsum(density * np.diff(points))])
    return np.interp(np.linspace(0., count[-1], int(np.ceil(count[-1] - 1e-6)) + 1), count, points)


class StepGrid:
    """Time steps of each wavenumber.

    They are stored as fractions of the phase they belong to. The sequence of phases of each wavenumber is the one of the fiducial cosmology:
    when a switch moves past another one in a different cosmology, the phase between them is kept with a length ``MIN_LENGTH`` in ln(a).

    Parameters
    ----------
    k : array
        Wavenumbers (1/Mpc), or nodes of an interpolation, see :meth:`Background.nodes_to_k`.
    thermodynamics : Thermodynamics
        That of the fiducial cosmology.
    variations : list of Thermodynamics, optional
        Those of other cosmologies: steps are short enough for them too.
    tolerance : float, array, optional
        Relative tolerance on the perturbations, for each wavenumber.
    switches : PhaseSwitches, optional
        Conditions at which phases end.
    interpolated : bool, optional
        Whether ``k`` are the nodes of an interpolation.
    max_step : tuple, optional
        A redshift, and the largest step in ln(a) after it, for coefficients that change too fast to be noticed by the control of errors.

    Attributes
    ----------
    phase_ends : array
        Index of the first step after each phase, of shape (number of wavenumbers, NPHASES). The last one is the number of steps.
    phase : array
        Phase of each step, of shape (number of wavenumbers, number of steps), NPHASES after the last one.
    fractions : array
        End of each step, relative to its phase: 0 is the start of the phase and 1 its end.
    """
    MIN_LENGTH = 0.02
    SKIPPED_LENGTH = 0.3  # phases shorter than this in ln(a) are skipped: their few steps would not be enough for cosmologies where they are longer
    MAX_STEP = 0.4  # in ln(a), after tight coupling, for the interpolation between steps
    MARGIN = 0.4  # in ln(a), for the redshift of max_step: steps move with the ends of phases, which depend on the cosmology

    def __init__(self, k, thermodynamics, variations=(), tolerance=1e-3, switches=PhaseSwitches(), interpolated=False, max_step=(0., np.inf)):
        self.nodes, self.interpolated, self.switches = np.asarray(k, dtype='f8'), interpolated, switches

        # Whether each phase is used, by wavenumber
        background = thermodynamics.background
        k = np.asarray(self.wavenumbers(background))
        tight_end, inside, radiation_end = (np.asarray(time) for time in switches.times(k, thermodynamics))
        start = np.asarray(initial_conditions(k, thermodynamics)[0])
        relativistic_end, massive = -np.log1p(switches.z_relativistic), background.massive_neutrinos is not None
        radiation_end = np.where(radiation_end < -self.SKIPPED_LENGTH, radiation_end, 0.)
        tight_end = np.minimum(tight_end, radiation_end)
        self.shortened = inside < np.minimum(radiation_end, -np.log1p(switches.inside_z))  # wavenumbers for which fewer multipoles of neutrinos are followed
        tight_inside = self.shortened & (inside < tight_end - self.SKIPPED_LENGTH)
        # with some margin for the start, which depends on the cosmology
        relativistic = start < relativistic_end - 1. if massive else np.ones(len(k), dtype=bool)
        without_radiation, small_scale = radiation_end < 0., massive & (k > switches.short_k)
        active = {TIGHT_RELATIVISTIC: relativistic,
                  TIGHT: ~relativistic | (relativistic_end < np.where(tight_inside, inside, tight_end) - self.SKIPPED_LENGTH) if massive else ~relativistic,
                  TIGHT_INSIDE_HORIZON: tight_inside,
                  FULL: ~self.shortened | (tight_end < inside - self.SKIPPED_LENGTH),
                  FULL_INSIDE_HORIZON: self.shortened & (np.maximum(tight_end, inside) < radiation_end),
                  WITHOUT_RADIATION: without_radiation & ~small_scale,
                  WITHOUT_RADIATION_SHORT: without_radiation & small_scale}
        self.active = np.stack([active[phase] for phase in range(NPHASES)], axis=1)

        # Steps of each cosmology, from 0 to 1 in each phase: edges[row][phase] is the list of those of all cosmologies
        edges = [[[] for phase in range(NPHASES)] for wavenumber in k]
        tolerance = np.broadcast_to(np.asarray(tolerance, dtype='f8'), k.shape)
        for cosmology in [thermodynamics, *variations]:
            wavenumbers = self.wavenumbers(cosmology.background)
            start, initial = (np.asarray(array) for array in initial_conditions(wavenumbers, cosmology))
            ends = np.asarray(self.phase_bounds(start, cosmology))
            begins = np.column_stack([start, ends])
            if cosmology is thermodynamics: fiducial_begins, fiducial_ends = begins, ends
            values, slopes = (np.asarray(array) for array in coefficients(cosmology))
            step_ends, phase_ends = solvers.CONTENTS[background.solver].adapt_perturbations(np.asarray(wavenumbers), values, slopes, LNA[0], SPACING, start, initial, ends, tolerance, self.MAX_STEP)
            first_steps = np.column_stack([np.zeros(len(k), dtype=int), phase_ends])
            for row, phase in np.argwhere(self.active):
                begin, steps = begins[row, phase], step_ends[row, first_steps[row, phase]:first_steps[row, phase + 1]]
                edges[row][phase].append(np.concatenate([[0.], (steps - begin) / (ends[row, phase] - begin)]))

        # Uniform steps after the redshift of max_step, in any cosmology
        resolved, max_step = -np.log1p(max_step[0]) - self.MARGIN, max_step[1]
        for row, phase in np.argwhere(self.active & (fiducial_ends > resolved) & np.isfinite(max_step)):
            begin, end = fiducial_begins[row, phase], fiducial_ends[row, phase]
            first = max(begin, resolved)
            uniform = np.linspace(first, end, int(np.ceil((end - first) / max_step)) + 1)
            edges[row][phase].append(np.unique(np.append(0., (uniform - begin) / (end - begin))))

        # At any time, the shortest steps
        edges = [[merge_steps(items) if items else np.zeros(1) for items in row] for row in edges]
        self.phase_ends = np.cumsum([[len(items) - 1 for items in row] for row in edges], axis=1)
        self.fractions = np.ones((len(k), self.phase_ends.max()))
        for fractions, row, nsteps in zip(self.fractions, edges, self.phase_ends[:, -1]): fractions[:nsteps] = np.concatenate([items[1:] for items in row])
        self.phase = np.sum(np.arange(self.fractions.shape[1])[None, :, None] >= self.phase_ends[:, None, :], axis=-1)

    def wavenumbers(self, background):
        """Wavenumbers, in 1/Mpc."""
        return background.nodes_to_k(self.nodes) if self.interpolated else self.nodes

    def phase_bounds(self, start, thermodynamics):
        """ln(a) at the end of each phase, of shape (number of wavenumbers, NPHASES). Phases that are not used end where the previous one does."""
        tight_end, inside, radiation_end = self.switches.times(self.wavenumbers(thermodynamics.background), thermodynamics)
        today = jnp.zeros(len(self.nodes))
        long_tight_end = jnp.where(self.active[:, TIGHT_INSIDE_HORIZON], inside, tight_end)
        ends = {TIGHT_RELATIVISTIC: jnp.where(self.active[:, TIGHT], -np.log1p(self.switches.z_relativistic), long_tight_end),
                TIGHT: long_tight_end,
                TIGHT_INSIDE_HORIZON: tight_end,
                FULL: jnp.where(self.shortened, inside, radiation_end),
                FULL_INSIDE_HORIZON: radiation_end,
                WITHOUT_RADIATION: today,
                WITHOUT_RADIATION_SHORT: today}
        # From the last phase, which ends today, to the first one: each ends before the next one does
        last, limit = NPHASES - 1 - np.argmax(self.active[:, ::-1], axis=1), today
        for phase in range(NPHASES - 1, -1, -1):
            ends[phase] = jnp.where(phase >= last, 0., jnp.minimum(ends[phase], limit - self.MIN_LENGTH))
            limit = jnp.where(self.active[:, phase], ends[phase], limit)
        for phase in range(NPHASES): ends[phase] = jnp.where(self.active[:, phase], ends[phase], ends[phase - 1] if phase > 0 else start)
        return jnp.stack([ends[phase] for phase in range(NPHASES)], axis=1)

    def step_ends(self, start, thermodynamics):
        """ln(a) at the end of each step, 0 after the last one. They are constant for the gradients."""
        bounds = jax.lax.stop_gradient(self.phase_bounds(start, thermodynamics))
        edges = jnp.concatenate([start[:, None], bounds, jnp.zeros((len(self.nodes), 1))], axis=1)
        rows = np.arange(len(self.nodes))[:, None]
        begin, end = edges[rows, self.phase], edges[rows, self.phase + 1]
        return begin + self.fractions * (end - begin)
