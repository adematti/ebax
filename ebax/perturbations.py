"""Scalar perturbations: coefficients of the linear system, phases of the integration, initial conditions and steps.

The equations are in include/ebax/synchronous.h, and the integration in include/ebax/integrate.h. Lengths are in Mpc.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import library
from .grid import LNA, SPACING, cumulative_integral, derivative, interpolate

NPHASES = library.cpu.NPHASES
BEFORE_REIONIZATION = np.searchsorted(LNA, -np.log1p(50.))


def coefficients(background, thermodynamics):
    """Columns listed in include/ebax/columns.h, on the grid of ln(a), and their derivatives."""
    aH, opacity, densities = background.aH, thermodynamics.opacity, background.densities
    solver, curvature = library.CONTENTS[background.solver], background.curvature
    drag = 4. * densities['photon'] / (3. * densities['baryon']) * opacity
    columns = {'INVERSE_RATE': 1. / aH, 'INVERSE_RATE2': 1. / aH**2, 'SCATTERING': opacity / aH, 'INVERSE_TAU': 1. / (aH * background.tau),
               'SOUND_SPEED2': thermodynamics.sound_speed2 / aH, 'DRAG': drag / aH, 'DRAG_CONFORMAL': drag, 'RADIATION': densities['photon'] + densities['neutrino']}
    columns |= {f'DENSITY_{name.upper()}': densities[name] / aH**2 for name in ['cdm', 'baryon', 'photon', 'neutrino']}
    columns |= {f'FLUX_{name.upper()}': densities[name] / aH for name in ['baryon', 'photon', 'neutrino']}
    columns |= {'INERTIA': background.inertia - curvature, 'INERTIA_DARK': background.inertia_dark, 'INERTIA_RATIO': background.inertia_dark / background.inertia}
    columns |= {'CURVATURE_SQUARE': curvature * jnp.ones_like(aH), 'CURVATURE_DENSITY': curvature / aH**2, 'CURVATURE_STREAMING': curvature / aH}
    if background.massive_neutrinos is not None:
        massive = background.massive_neutrinos
        columns |= {'DENSITY_MASSIVE': massive.density_massless / aH**2, 'FLUX_MASSIVE': massive.density_massless / aH}
        for index, (suffix, node) in enumerate(zip(['', '_2', '_3'], solver.MOMENTUM_NODES)):
            velocity, survival = node / jnp.sqrt(node**2 + massive.mass**2), background.columns.get(f'SURVIVAL{suffix}', 1.)
            columns |= {f'STREAMING_SPEED{suffix}': velocity / aH, f'SPEED{suffix}': survival * velocity, f'INVERSE_SPEED{suffix}': survival / velocity,
                        f'CURVATURE_STREAMING_{index + 1}': curvature * velocity / aH}
    columns |= background.columns
    values = jnp.stack([columns[name] for name in solver.COLUMNS], axis=1)
    return values, derivative(values)


@dataclass(frozen=True)
class PhaseSwitches:
    """Conditions at which the set of variables changes.

    relativistic : redshift until which massive neutrinos follow massless ones.
    tight_k, tight_h : tight coupling ends when k / kappa' or aH / kappa' exceeds these values.
    short : fewer multipoles of neutrinos are followed when k tau exceeds this value...
    short_redshift : ... if this happens before this redshift, when massive neutrinos are fast.
    small_scale : until today for wavenumbers above this value (1/Mpc), otherwise only until radiation is dropped.
    streaming : radiation is dropped when k tau exceeds this value and kappa' tau is below ``decoupling``...
    damping : ... or when k tau exceeds ``streaming`` and k / k_D exceeds this value, k_D being the damping wavenumber of the photons.
    """
    relativistic: float = 5e4
    tight_k: float = 0.02
    tight_h: float = 0.01
    short: float = 30.
    short_redshift: float = 2000.
    small_scale: float = 3.
    streaming: float = 120.
    decoupling: float = 0.2
    damping: float = 16.

    def times(self, k, background, thermodynamics):
        """ln(a) at which tight coupling ends, fewer multipoles of neutrinos are needed and radiation is dropped, for each wavenumber. 0 if never."""
        ratio = 0.75 * background.densities['baryon'] / background.densities['photon']
        inverse_kd2 = cumulative_integral((ratio**2 / (1. + ratio) + 16. / 15.) / (6. * (1. + ratio) * thermodynamics.opacity * background.aH))
        early = slice(BEFORE_REIONIZATION)  # where the mean free path of photons increases
        lna, opacity = LNA[early], thermodynamics.opacity[early]
        loose = jnp.minimum(interpolate(self.tight_k / k, 1. / opacity, lna), interpolate(self.tight_h, background.aH[early] / opacity, lna))
        short = interpolate(self.short / k, background.tau, LNA)
        damped = interpolate((self.damping / k)**2, inverse_kd2, LNA)
        decoupling = interpolate(1. / self.decoupling, 1. / (opacity * background.tau[early]), lna)
        streaming = jnp.maximum(interpolate(self.streaming / k, background.tau, LNA), jnp.minimum(damped, decoupling))
        return loose, short, streaming


def initial_conditions(k, background, thermodynamics):
    """Start of the integration and adiabatic initial state (Ma & Bertschinger 1995, with the terms of curvature), for a unit curvature perturbation."""
    # well before the modes enter the horizon and while photons and baryons are tightly coupled
    early = slice(BEFORE_REIONIZATION)
    lna = jnp.minimum(interpolate(0.05 / k, background.tau, LNA), interpolate(0.0015, background.aH[early] / thermodynamics.opacity[early], LNA[early]))
    lna = jax.lax.stop_gradient(lna)
    solver = library.CONTENTS[background.solver]
    photon, neutrino = background.densities['photon'][0], background.densities['neutrino'][0]
    if background.massive_neutrinos is not None: neutrino = neutrino + background.densities['massive_neutrino'][0]
    fraction = neutrino / (photon + neutrino)
    ktau = k * interpolate(lna, LNA, background.tau)
    flatness = 1. - 3. * background.curvature / k**2
    density, velocity = -flatness * ktau**2 / 3., -flatness * ktau**3 / 36.
    state = {0: 1. - ktau**2 * (15. * flatness - 10. + 4. * flatness * fraction) / (12. * (15. + 4. * fraction)), 1: 0.75 * density, 2: 0.75 * density, 3: velocity,
             solver.PHOTON: density, solver.PHOTON + 1: 4. / 3. * velocity}
    for first in solver.NEUTRINOS:  # massless ones, and each momentum of massive ones, which are relativistic at that time
        state |= {first: density, first + 1: 4. / 3. * velocity * (23. + 4. * fraction) / (15. + 4. * fraction), first + 2: 4. * flatness * ktau**2 / (45. + 12. * fraction)}
    return lna, jnp.stack([state.get(index, jnp.zeros_like(k)) for index in range(solver.STATE_SIZE)], axis=-1)


def merge_steps(edges):
    """Edges of steps from 0 to 1 that are, at any time, as short as the shortest ones in ``edges``, a list of such edges."""
    if len(edges) == 1: return edges[0]
    points = np.unique(np.concatenate(edges))
    middles = (points[1:] + points[:-1]) / 2.
    density = np.max([1. / np.diff(item)[np.searchsorted(item, middles) - 1] for item in edges], axis=0)
    count = np.concatenate([[0.], np.cumsum(density * np.diff(points))])
    return np.interp(np.linspace(0., count[-1], int(np.ceil(count[-1] - 1e-6)) + 1), count, points)


class StepGrid:
    """Steps of each wavenumber, chosen with error control for a fiducial cosmology, and possibly variations around it, and used for others.

    They are stored as fractions of the phase they belong to. The sequence of phases of each wavenumber is the one of the fiducial cosmology:
    when a switch moves past another one in a different cosmology, the phase between them is kept with a length ``MIN_LENGTH`` in ln(a).

    variations : pairs of background and thermodynamics of other cosmologies: steps are short enough for them too.
    interpolated : whether wavenumbers are the nodes of an interpolation, see :meth:`Background.from_grid`.
    resolution : redshift, and largest step in ln(a) after it, for coefficients that change too fast to be noticed by the control of errors.
    """
    MIN_LENGTH = 0.02
    SKIPPED_LENGTH = 0.3  # phases shorter than this in ln(a) are skipped: their few steps would not be enough for cosmologies where they are longer
    MAX_STEP = 0.4  # in ln(a), after tight coupling, for the interpolation between steps

    def __init__(self, k, background, thermodynamics, variations=(), tolerance=1e-3, switches=PhaseSwitches(), interpolated=False, resolution=(0., np.inf)):
        self.nodes, self.interpolated, self.switches = np.asarray(k, dtype='f8'), interpolated, switches
        k = np.asarray(self.wavenumbers(background))
        loose, short, streaming = (np.asarray(time) for time in switches.times(k, background, thermodynamics))
        start = initial_conditions(k, background, thermodynamics)[0]
        massive = background.massive_neutrinos is not None
        streaming = np.where(streaming < -self.SKIPPED_LENGTH, streaming, 0.)
        loose = np.minimum(loose, streaming)
        self.shortened = short < np.minimum(streaming, -np.log1p(switches.short_redshift))
        relativistic, small_scale = -np.log1p(switches.relativistic), k > switches.small_scale
        tight_early = self.shortened & (short < loose - self.SKIPPED_LENGTH)
        tight_end = np.where(tight_early, short, loose)
        # Whether each phase of include/ebax/integrate.h is used. There is some margin for the start, which depends on the cosmology.
        first = np.asarray(start) < relativistic - 1. if massive else np.ones(len(k), dtype=bool)
        second = ~first | (relativistic < tight_end - self.SKIPPED_LENGTH) if massive else ~first
        self.active = np.stack([first, second, tight_early, ~self.shortened | (loose < short - self.SKIPPED_LENGTH), self.shortened & (np.maximum(loose, short) < streaming),
                                (streaming < 0.) & ~(massive & small_scale), (streaming < 0.) & massive & small_scale], axis=1)
        edges = [[[] for phase in range(NPHASES)] for wavenumber in k]  # for each wavenumber and phase, those of each cosmology
        for cosmology in [(background, thermodynamics), *variations]:
            wavenumbers = self.wavenumbers(cosmology[0])
            start, initial = (np.asarray(array) for array in initial_conditions(wavenumbers, *cosmology))
            bounds = np.asarray(self.phase_bounds(start, *cosmology))
            if cosmology[0] is background: start_fiducial, bounds_fiducial = start, bounds
            step_ends, phase_ends = library.CONTENTS[background.solver].adapt_perturbations(np.asarray(wavenumbers), *(np.asarray(array) for array in coefficients(*cosmology)),
                                                                                             LNA[0], SPACING, start, initial, bounds,
                                                                                             np.broadcast_to(np.asarray(tolerance, dtype='f8'), k.shape), self.MAX_STEP)
            begins, first_steps = np.column_stack([start, bounds]), np.column_stack([np.zeros(len(k), dtype=int), phase_ends])
            for row, phase in np.argwhere(self.active):
                begin, steps = begins[row, phase], step_ends[row, first_steps[row, phase]:first_steps[row, phase + 1]]
                edges[row][phase].append(np.concatenate([[0.], (steps - begin) / (bounds[row, phase] - begin)]))
        begins, bounds = np.column_stack([start_fiducial, bounds_fiducial]), bounds_fiducial
        resolved, step = -np.log1p(resolution[0]), resolution[1]
        for row, phase in np.argwhere(self.active & (bounds > resolved)):
            begin, end = begins[row, phase], bounds[row, phase]
            first = max(begin, resolved)
            edges[row][phase].append(np.unique(np.append(0., (np.linspace(first, end, int(np.ceil((end - first) / step)) + 1) - begin) / (end - begin))))
        edges = [[merge_steps(items) if items else np.zeros(1) for items in row] for row in edges]
        self.phase_ends = np.cumsum([[len(items) - 1 for items in row] for row in edges], axis=1)
        self.fractions = np.ones((len(k), self.phase_ends.max()))
        for fractions, row in zip(self.fractions, edges): fractions[:sum(len(items) - 1 for items in row)] = np.concatenate([items[1:] for items in row])
        self.phase = np.sum(np.arange(self.fractions.shape[1])[None, :, None] >= self.phase_ends[:, None, :], axis=-1)  # of each step, NPHASES after the last one

    def wavenumbers(self, background): return background.from_grid(self.nodes) if self.interpolated else self.nodes

    @property
    def nsteps(self):
        """Number of steps of each wavenumber."""
        return self.phase_ends[:, -1]

    def phase_bounds(self, start, background, thermodynamics):
        """ln(a) at the end of each phase, of shape (number of wavenumbers, NPHASES). Inactive phases end where the previous one does."""
        loose, short, streaming = self.switches.times(self.wavenumbers(background), background, thermodynamics)
        tight_end = jnp.where(self.active[:, 2], short, loose)
        ends = [jnp.where(self.active[:, 1], -np.log1p(self.switches.relativistic), tight_end), tight_end, loose, jnp.where(self.shortened, short, streaming), streaming,
                jnp.zeros(len(self.nodes)), jnp.zeros(len(self.nodes))]
        last = NPHASES - 1 - np.argmax(self.active[:, ::-1], axis=1)
        limit = jnp.zeros(len(self.nodes))
        for phase in range(NPHASES - 1, -1, -1):
            ends[phase] = jnp.where(phase >= last, 0., jnp.minimum(ends[phase], limit - self.MIN_LENGTH))
            limit = jnp.where(self.active[:, phase], ends[phase], limit)
        for phase in range(NPHASES): ends[phase] = jnp.where(self.active[:, phase], ends[phase], ends[phase - 1] if phase > 0 else start)
        return jnp.stack(ends, axis=1)

    def step_ends(self, start, background, thermodynamics):
        """ln(a) at the end of each step, 0 after the last one. They are constant for the gradients."""
        bounds = jax.lax.stop_gradient(self.phase_bounds(start, background, thermodynamics))
        edges = jnp.concatenate([start[:, None], bounds, jnp.zeros((len(self.nodes), 1))], axis=1)
        rows = np.arange(len(self.nodes))[:, None]
        begin, end = edges[rows, self.phase], edges[rows, self.phase + 1]
        return begin + self.fractions * (end - begin)


@jax.tree_util.register_dataclass
@dataclass
class Perturbations:
    """Perturbations, for a unit curvature perturbation, at a few positions in each step, ``library.STEP_NODES``.

    NAMES gives the quantity of each column, see ``Observable`` in include/ebax/columns.h: density contrasts of cdm and baryons in the synchronous gauge; theta / aH for
    cdm and theta / k for baryons, theta being the divergence of the velocity in the Newtonian gauge; Theta_0 + psi for photons in the Newtonian gauge and the source
    of polarization F_2 + G_0 + G_2, which are 0 once radiation is dropped; the Weyl potential (phi + psi) / 2; for massive neutrinos, if any, the density contrast
    relative to their density without mass.
    """
    NAMES = ['delta_cdm', 'delta_b', 'velocity_cdm', 'velocity_b', 'monopole', 'polarization', 'weyl', 'delta_ncdm']

    lna: jax.Array  # start of each step and end of the last one, of shape (number of wavenumbers, number of steps + 1)
    values: jax.Array  # of shape (number of wavenumbers, number of steps, len(library.STEP_NODES), 7 or 8)

    @classmethod
    def compute(cls, background, thermodynamics, grid, precision='standard', clip=False):
        """precision : 'standard' for single precision, except for tight coupling, or 'double'.

        clip : outside the domain of validity of the theory (``background.diagnostics['violation']`` > 0), give the perturbations of another theory, inside, instead of nan.
        """
        values, slopes = (array.astype(library.PRECISIONS[precision]) for array in coefficients(background, thermodynamics))
        k = jnp.asarray(grid.wavenumbers(background))
        start, initial = initial_conditions(k, background, thermodynamics)
        step_ends = grid.step_ends(start, background, thermodynamics)
        output = library.perturbations(background.solver, precision, k, values, slopes, start, initial, step_ends, jnp.asarray(grid.phase_ends, dtype=jnp.int32))
        if not clip and 'violation' in background.diagnostics: output = jnp.where(background.diagnostics['violation'] > 0., jnp.nan, output)
        return cls(lna=jnp.concatenate([start[:, None], step_ends], axis=1), values=output)

    def at(self, lna, first=NAMES[0], last=NAMES[-1]):
        """Perturbations at the given ln(a), a dictionary of arrays of shape (len(lna), number of wavenumbers). They are 0 before the start of the integration.

        first, last : only those between these two in ``NAMES``, to be faster.
        """
        nodes, columns = library.STEP_NODES, slice(self.NAMES.index(first), self.NAMES.index(last) + 1)
        scales = np.array([np.prod(node - np.delete(nodes, index)) for index, node in enumerate(nodes)])

        def in_step(target, ends, values):
            index = jnp.clip(jnp.searchsorted(ends, target, side='left', method='scan_unrolled') - 1, 0, len(values) - 1)
            t = jnp.clip((target - ends[index]) / (ends[index + 1] - ends[index]), 0., 1.)
            # polynomial through the nodes, like the continuous extension of the integrator
            weights = jnp.stack([jnp.prod(jnp.delete(t - nodes, node, assume_unique_indices=True)) for node in range(len(nodes))]) / scales
            return jnp.where(target < ends[0], 0., weights @ values[index])

        values = jax.vmap(jax.vmap(in_step, in_axes=(None, 0, 0)), in_axes=(0, None, None))(jnp.atleast_1d(lna), self.lna, self.values[..., columns])
        return dict(zip(self.NAMES[columns], jnp.moveaxis(values, -1, 0)))
