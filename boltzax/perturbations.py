"""Scalar perturbations: columns of the linear system, phases of the integration, initial conditions and steps.

The equations are in include/boltzax/synchronous.h. This module prepares their input for a set of wavenumbers::

    table = Table.from_background(lna, aH=aH, tau=tau, opacity=opacity, sound_speed2=sound_speed2, densities=densities)
    grid = StepGrid.adapt(k, fiducial_table)   # once per model
    result = integrate(k, table, grid)         # for each cosmology

Lengths are in Mpc.
"""
from dataclasses import dataclass

import numpy as np

# Largest multipoles of the photon temperature, polarization and neutrino hierarchies of the full state, see include/boltzax/integrate.h.
FULL_LMAX = (12, 10, 17)


@dataclass
class PhaseSwitches:
    """Conditions at which the set of variables changes.

    tight_k, tight_h : tight coupling ends when k / kappa' or aH / kappa' exceeds these values.
    fluid : neutrinos become a fluid when k tau exceeds this value.
    streaming : radiation is dropped when k tau exceeds this value after decoupling...
    damping : ... or when k / k_D exceeds this value, k_D being the damping wavenumber of the photons.
    """
    tight_k: float = 0.05
    tight_h: float = 0.02
    fluid: float = 30.
    streaming: float = 45.
    damping: float = 2.5


@dataclass
class Table:
    """Background and thermodynamics on a uniform grid of ln(a), as the columns listed in include/boltzax/common.h."""
    start: float
    spacing: float
    values: np.ndarray
    slopes: np.ndarray
    aH: np.ndarray
    tau: np.ndarray
    opacity: np.ndarray
    densities: dict

    @classmethod
    def from_background(cls, lna, aH, tau, opacity, sound_speed2, densities):
        """densities: 4 pi G a^2 rho in 1/Mpc^2, for 'cdm', 'baryon', 'photon' and 'neutrino'."""
        cdm, baryon, photon, neutrino = (densities[name] for name in ['cdm', 'baryon', 'photon', 'neutrino'])
        drag = 4. * photon / (3. * baryon) * opacity
        values = np.stack([1. / aH, 1. / aH**2, opacity / aH, 1. / (aH * tau), sound_speed2 / aH,
                           cdm / aH**2, baryon / aH**2, photon / aH**2, neutrino / aH**2,
                           baryon / aH, photon / aH, neutrino / aH, drag / aH, photon + neutrino, drag], axis=1)
        spacing = (lna[-1] - lna[0]) / (len(lna) - 1)
        return cls(start=lna[0], spacing=spacing, values=values, slopes=np.gradient(values, spacing, axis=0, edge_order=2),
                   aH=aH, tau=tau, opacity=opacity, densities=densities)

    @property
    def lna(self):
        return self.start + self.spacing * np.arange(len(self.values))

    def switch_times(self, k, switches):
        """ln(a) at which tight coupling ends, neutrinos become a fluid and radiation is dropped, of shape (3, len(k)). 0 if never."""
        lna = self.lna
        ratio = 0.75 * self.densities['baryon'] / self.densities['photon']
        integrand = (ratio**2 / (1. + ratio) + 16. / 15.) / (6. * (1. + ratio) * self.opacity * self.aH)
        inverse_kd2 = np.concatenate([[0.], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * self.spacing)])

        def first(condition):
            return lna[np.argmax(condition)] if condition.any() else 0.

        times = np.empty((3, len(k)))
        for imode, wavenumber in enumerate(k):
            ktau = wavenumber * self.tau
            times[0, imode] = first((wavenumber / self.opacity > switches.tight_k) | (self.aH / self.opacity > switches.tight_h))
            times[1, imode] = first(ktau > switches.fluid)
            times[2, imode] = first((ktau > switches.streaming) & ((self.opacity * self.tau < 0.2) | (wavenumber**2 * inverse_kd2 > switches.damping**2)))
        return times

    def initial_conditions(self, k):
        """Start of the integration and adiabatic initial state, for a unit curvature perturbation."""
        lna = self.lna
        fraction = self.densities['neutrino'][0] / (self.densities['photon'][0] + self.densities['neutrino'][0])
        photon, polarization = 4, 4 + FULL_LMAX[0] + 1
        neutrino = polarization + FULL_LMAX[1] + 1
        initial = np.zeros((len(k), neutrino + FULL_LMAX[2] + 1))
        start = np.array([max(np.argmax((wavenumber * self.tau > 0.05) | (self.aH / self.opacity > 0.0015)), 1) for wavenumber in k])
        ktau = k * self.tau[start]
        density, velocity = -ktau**2 / 3., -ktau**3 / 36.
        initial[:, 0] = 1. - ktau**2 * (5. + 4. * fraction) / (12. * (15. + 4. * fraction))
        initial[:, 1] = initial[:, 2] = 0.75 * density
        initial[:, 3] = velocity
        initial[:, photon], initial[:, photon + 1] = density, 4. / 3. * velocity
        initial[:, neutrino], initial[:, neutrino + 1] = density, 4. / 3. * velocity * (23. + 4. * fraction) / (15. + 4. * fraction)
        initial[:, neutrino + 2] = 4. * ktau**2 / (45. + 12. * fraction)
        return lna[start], initial


@dataclass
class StepGrid:
    """Steps of each wavenumber, as fractions of the phase they belong to, so that they apply to any cosmology close to the fiducial one.

    The sequence of phases of each wavenumber is the one of the fiducial cosmology. When a switch moves past another one in a different
    cosmology, the phase between them is kept with a length ``MIN_LENGTH`` in ln(a).
    """
    fractions: np.ndarray  # end of each step within its phase, of shape (number of wavenumbers, largest number of steps)
    phase_ends: np.ndarray  # index of the first step after each phase, of shape (number of wavenumbers, 5)
    active: np.ndarray  # phases of each wavenumber, of shape (number of wavenumbers, 5)
    switches: PhaseSwitches

    MIN_LENGTH = 0.02

    @classmethod
    def adapt(cls, k, table, tolerance=1e-4, switches=PhaseSwitches()):
        """Choose the steps with error control, for the background of ``table``."""
        from boltzaxlib import cpu
        k = np.asarray(k, dtype='f8')
        start, initial = table.initial_conditions(k)
        loose, fluid, streaming = table.switch_times(k, switches)
        loose, fluid = np.minimum(loose, streaming), np.minimum(fluid, streaming)
        # Phases: tight coupling, the same with a neutrino fluid, full hierarchies, the same with a neutrino fluid, streaming.
        active = np.stack([np.ones(len(k), dtype=bool), fluid < loose, loose < fluid, np.maximum(loose, fluid) < streaming, streaming < 0.], axis=1)
        grid = cls(None, None, active, switches)
        bounds = grid.phase_bounds(k, table)
        step_ends, grid.phase_ends = cpu.adapt(k, table.values, table.slopes, table.start, table.spacing, start, initial, bounds, tolerance)
        grid.fractions = np.zeros_like(step_ends)
        for begin, end, first, last, row, out in grid._phases(start, bounds, step_ends, grid.fractions):
            out[first:last] = (row[first:last] - begin) / (end - begin)
        return grid

    def phase_bounds(self, k, table):
        """ln(a) at the end of each phase, of shape (len(k), 5). Inactive phases end where the previous one does."""
        loose, fluid, streaming = table.switch_times(k, self.switches)
        fluid_first = self.active[:, 1]
        bounds = np.stack([np.where(fluid_first, fluid, loose), loose, fluid, streaming, np.zeros(len(k))], axis=1)
        for imode, active in enumerate(self.active):
            phases = np.flatnonzero(active)
            ends = bounds[imode, phases]
            ends[-1] = 0.
            for index in range(len(ends) - 2, -1, -1): ends[index] = min(ends[index], ends[index + 1] - self.MIN_LENGTH)
            bounds[imode, phases] = ends
            for phase in range(1, 5):
                if not active[phase]: bounds[imode, phase] = bounds[imode, phase - 1]
        return bounds

    def _phases(self, start, bounds, *arrays):
        for imode, (active, ends) in enumerate(zip(self.active, self.phase_ends)):
            begin, first = start[imode], 0
            for phase in np.flatnonzero(active):
                yield begin, bounds[imode, phase], first, ends[phase], *(array[imode] for array in arrays)
                begin, first = bounds[imode, phase], ends[phase]

    def step_ends(self, k, table, start):
        """ln(a) at the end of each step, for the background of ``table``."""
        step_ends = np.zeros_like(self.fractions)
        for begin, end, first, last, row, out in self._phases(start, self.phase_bounds(k, table), self.fractions, step_ends):
            out[first:last] = begin + row[first:last] * (end - begin)
        return step_ends


@dataclass
class Perturbations:
    """Matter perturbations at the start of each step (and at the end of the last one)."""
    k: np.ndarray
    lna: np.ndarray  # of shape (number of wavenumbers, largest number of steps + 1)
    nsteps: np.ndarray
    delta_cdm: np.ndarray
    delta_baryon: np.ndarray
    slope_cdm: np.ndarray
    slope_baryon: np.ndarray
    timings: list = None


def integrate(k, table, grid, backend='cuda', precision='float', threads_per_block=1, nrepeats=1):
    """Integrate the perturbations of each wavenumber on the steps of ``grid``."""
    import importlib
    library = importlib.import_module(f'boltzaxlib.{backend}')
    k = np.asarray(k, dtype='f8')
    dtype = {'float': 'f4', 'double': 'f8'}[precision]
    start, initial = table.initial_conditions(k)
    step_ends = grid.step_ends(k, table, start)
    args = (k, table.values.astype(dtype), table.slopes.astype(dtype), table.start, table.spacing, start, initial,
            step_ends, grid.phase_ends)
    function, timings = getattr(library, f'integrate_{precision}'), None
    if backend == 'cuda': output, timings = function(*args, threads_per_block, nrepeats)
    else: output = function(*args)
    return Perturbations(k, np.concatenate([start[:, None], step_ends], axis=1), grid.phase_ends[:, -1], *np.moveaxis(output, -1, 0), timings=timings)
