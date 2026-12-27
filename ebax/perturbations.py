"""Scalar perturbations: coefficients of the linear system, phases of the integration, initial conditions and steps.

The equations are in include/ebax/synchronous.h, and the integration in include/ebax/integrate.h. Lengths are in Mpc.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import library
from .background import LNA, SPACING, cumulative_integral, interpolate

NPHASES = library.cpu.NPHASES
BEFORE_REIONIZATION = np.searchsorted(LNA, -np.log1p(50.))


def coefficients(background, thermodynamics):
    """Columns listed in include/ebax/columns.h, on the grid of ln(a), and their derivatives."""
    aH, opacity = background.aH, thermodynamics.opacity
    cdm, baryon, photon, neutrino = (background.densities[name] for name in ['cdm', 'baryon', 'photon', 'neutrino'])
    drag = 4. * photon / (3. * baryon) * opacity
    columns = [1. / aH, 1. / aH**2, opacity / aH, 1. / (aH * background.tau), thermodynamics.sound_speed2 / aH,
               cdm / aH**2, baryon / aH**2, photon / aH**2, neutrino / aH**2, baryon / aH, photon / aH, neutrino / aH, drag / aH, photon + neutrino, drag]
    if background.content == 'extended':
        massive = background.massive_neutrinos
        enthalpy = massive.density + massive.pressure
        inertia = cdm + baryon + 4. / 3. * (photon + neutrino) + massive.density_massless * enthalpy
        inertia_dark = background.densities['dark_energy'] * (1. + background.equation_of_state)
        columns += [massive.density_massless / aH**2, massive.density_massless / aH, enthalpy / 2., inertia, inertia_dark, inertia_dark / inertia]
        velocities = [node / jnp.sqrt(node**2 + massive.mass**2) for node in library.CONTENTS['extended'].MOMENTUM_NODES]
        columns += [velocity / aH for velocity in velocities] + velocities + [1. / velocity for velocity in velocities]
    values = jnp.stack(columns, axis=1)
    slopes = jnp.concatenate([values[1:2] - values[0:1], 0.5 * (values[2:] - values[:-2]), values[-1:] - values[-2:-1]]) / SPACING
    return values, slopes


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
    """Start of the integration and adiabatic initial state (Ma & Bertschinger 1995), for a unit curvature perturbation."""
    # well before the modes enter the horizon and while photons and baryons are tightly coupled
    early = slice(BEFORE_REIONIZATION)
    lna = jnp.minimum(interpolate(0.05 / k, background.tau, LNA), interpolate(0.0015, background.aH[early] / thermodynamics.opacity[early], LNA[early]))
    lna = jax.lax.stop_gradient(lna)
    content = library.CONTENTS[background.content]
    photon, neutrino = background.densities['photon'][0], background.densities['neutrino'][0]
    if background.massive_neutrinos is not None: neutrino = neutrino + background.densities['massive_neutrino'][0]
    fraction = neutrino / (photon + neutrino)
    ktau = k * interpolate(lna, LNA, background.tau)
    density, velocity = -ktau**2 / 3., -ktau**3 / 36.
    state = {0: 1. - ktau**2 * (5. + 4. * fraction) / (12. * (15. + 4. * fraction)), 1: 0.75 * density, 2: 0.75 * density, 3: velocity,
             content.PHOTON: density, content.PHOTON + 1: 4. / 3. * velocity}
    for first in content.NEUTRINOS:  # massless ones, and each momentum of massive ones, which are relativistic at that time
        state |= {first: density, first + 1: 4. / 3. * velocity * (23. + 4. * fraction) / (15. + 4. * fraction), first + 2: 4. * ktau**2 / (45. + 12. * fraction)}
    return lna, jnp.stack([state.get(index, jnp.zeros_like(k)) for index in range(content.STATE_SIZE)], axis=-1)


class StepGrid:
    """Steps of each wavenumber, chosen with error control for a fiducial cosmology and used for others.

    They are stored as fractions of the phase they belong to. The sequence of phases of each wavenumber is the one of the fiducial cosmology:
    when a switch moves past another one in a different cosmology, the phase between them is kept with a length ``MIN_LENGTH`` in ln(a).
    """
    MIN_LENGTH = 0.02
    SKIPPED_LENGTH = 0.3  # phases shorter than this in ln(a) are skipped: their few steps would not be enough for cosmologies where they are longer
    MAX_STEP = 0.4  # in ln(a), after tight coupling, for the interpolation between steps

    def __init__(self, k, background, thermodynamics, tolerance=1e-3, switches=PhaseSwitches()):
        self.k, self.switches = np.asarray(k, dtype='f8'), switches
        loose, short, streaming = (np.asarray(time) for time in switches.times(self.k, background, thermodynamics))
        start, initial = initial_conditions(self.k, background, thermodynamics)
        massive = background.massive_neutrinos is not None
        streaming = np.where(streaming < -self.SKIPPED_LENGTH, streaming, 0.)
        loose = np.minimum(loose, streaming)
        self.shortened = short < np.minimum(streaming, -np.log1p(switches.short_redshift))
        relativistic, small_scale = -np.log1p(switches.relativistic), self.k > switches.small_scale
        tight_early = self.shortened & (short < loose - self.SKIPPED_LENGTH)
        tight_end = np.where(tight_early, short, loose)
        # Whether each phase of include/ebax/integrate.h is used. There is some margin for the start, which depends on the cosmology.
        first = np.asarray(start) < relativistic - 1. if massive else np.ones(len(self.k), dtype=bool)
        second = ~first | (relativistic < tight_end - self.SKIPPED_LENGTH) if massive else ~first
        self.active = np.stack([first, second, tight_early, ~self.shortened | (loose < short - self.SKIPPED_LENGTH), self.shortened & (np.maximum(loose, short) < streaming),
                                (streaming < 0.) & ~(massive & small_scale), (streaming < 0.) & massive & small_scale], axis=1)
        bounds = np.asarray(self.phase_bounds(start, background, thermodynamics))
        step_ends, self.phase_ends = library.CONTENTS[background.content].adapt_perturbations(self.k, *(np.asarray(array) for array in coefficients(background, thermodynamics)),
                                                                                                  LNA[0], SPACING, np.asarray(start), np.asarray(initial), bounds,
                                                                                                  np.broadcast_to(np.asarray(tolerance, dtype='f8'), self.k.shape),
                                                                                                  self.MAX_STEP)
        steps = np.arange(step_ends.shape[1])
        self.phase = np.sum(steps[None, :, None] >= self.phase_ends[:, None, :], axis=-1)  # of each step, NPHASES after the last one
        begins = np.concatenate([np.asarray(start)[:, None], bounds], axis=1)
        inside = self.phase < NPHASES
        rows, phase = np.nonzero(inside)[0], self.phase[inside]
        self.fractions = np.ones(step_ends.shape)
        self.fractions[inside] = (step_ends[inside] - begins[rows, phase]) / (bounds[rows, phase] - begins[rows, phase])

    @property
    def nsteps(self):
        """Number of steps of each wavenumber."""
        return self.phase_ends[:, -1]

    def phase_bounds(self, start, background, thermodynamics):
        """ln(a) at the end of each phase, of shape (number of wavenumbers, NPHASES). Inactive phases end where the previous one does."""
        loose, short, streaming = self.switches.times(self.k, background, thermodynamics)
        tight_end = jnp.where(self.active[:, 2], short, loose)
        ends = [jnp.where(self.active[:, 1], -np.log1p(self.switches.relativistic), tight_end), tight_end, loose, jnp.where(self.shortened, short, streaming), streaming,
                jnp.zeros(len(self.k)), jnp.zeros(len(self.k))]
        last = NPHASES - 1 - np.argmax(self.active[:, ::-1], axis=1)
        limit = jnp.zeros(len(self.k))
        for phase in range(NPHASES - 1, -1, -1):
            ends[phase] = jnp.where(phase >= last, 0., jnp.minimum(ends[phase], limit - self.MIN_LENGTH))
            limit = jnp.where(self.active[:, phase], ends[phase], limit)
        for phase in range(NPHASES): ends[phase] = jnp.where(self.active[:, phase], ends[phase], ends[phase - 1] if phase > 0 else start)
        return jnp.stack(ends, axis=1)

    def step_ends(self, start, background, thermodynamics):
        """ln(a) at the end of each step, 0 after the last one. They are constant for the gradients."""
        bounds = jax.lax.stop_gradient(self.phase_bounds(start, background, thermodynamics))
        edges = jnp.concatenate([start[:, None], bounds, jnp.zeros((len(self.k), 1))], axis=1)
        rows = np.arange(len(self.k))[:, None]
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
    def compute(cls, background, thermodynamics, grid, precision='standard'):
        """precision : 'standard' for single precision, except for tight coupling, or 'double'."""
        values, slopes = (array.astype(library.PRECISIONS[precision]) for array in coefficients(background, thermodynamics))
        start, initial = initial_conditions(grid.k, background, thermodynamics)
        step_ends = grid.step_ends(start, background, thermodynamics)
        output = library.perturbations(background.content, precision, jnp.asarray(grid.k), values, slopes, start, initial, step_ends, jnp.asarray(grid.phase_ends, dtype=jnp.int32))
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
