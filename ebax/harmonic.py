"""Angular power spectra of the CMB: integrals over the line of sight, without curvature.

The transfer function of temperature or polarization is Theta_l(k) = int dchi S(k, chi) j_l(k chi), with chi the distance and S the source. Distances and wavenumbers
are on fixed grids, for a fiducial cosmology, with Bessel functions calculated once. For another cosmology, where the CMB is ``scale`` times further, they
stand for distances ``scale`` times larger and wavenumbers ``scale`` times smaller: k chi is the same.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import library
from .background import LNA, cumulative_integral, interpolate, primordial_spectrum
from .interpolation import MultipoleGrid, PiecewiseChebyshev
from .lensing import limber_potential


@dataclass(frozen=True)
class Sampling:
    """Precision of the integrals over the line of sight and the wavenumber.

    k_edges, k_sizes : intervals of wavenumber (1/Mpc), and number of wavenumbers in each, where perturbations are integrated.
    k_lensing, k_lensing_size : largest wavenumber for lensing (1/Mpc), and number of those beyond the previous ones; the gravitational potential is extrapolated.
    tolerance, tolerance_lensing : relative tolerance on the perturbations at these wavenumbers.
    exact_potential : below this multipole, the power spectrum of the lensing potential does not use the Limber approximation.
    k_step : step of the integral over k (1/Mpc), smaller than pi over the distance to the CMB, for k larger than ``k_turn``. Smaller k have uniform steps in ln(k).
    step : between distances around recombination (Mpc), up to ``width`` from it.
    step_growth : then, increase of the step with the distance from recombination, until it reaches ``step_late``.
    step_near : step relative to the distance from the observer, close to it.
    resolution : two values of k times the step between which contributions are suppressed, since the Bessel functions are no longer sampled.
    k_band : wavenumbers of each multipole l extend to (l + k_band * sqrt(l / (l + 50))) / distance to the CMB.
    late_multipole : above this multipole, only the times around recombination count...
    late_distance : ... up to this distance from it (Mpc).
    ell_spacing : between multipoles where the spectra are calculated.
    ell_margin : multipoles beyond the largest one of the lensed spectra: these receive power from the lensing potential at much larger ones.
    block_size : number of multipoles that share a table of Bessel functions.
    """
    k_edges: tuple = (5e-6, 0.02, 0.9)
    k_sizes: tuple = (70, 110)
    k_lensing: float = 2.
    k_lensing_size: int = 12
    tolerance: float = 1e-3
    tolerance_lensing: float = 1e-2
    exact_potential: int = 15
    k_step: float = 1.9e-4
    k_turn: float = 2.5e-3
    step: float = 2.
    width: float = 100.
    step_growth: float = 0.05
    step_late: float = 40.
    step_near: float = 0.1
    resolution: tuple = (1.5, 3.)
    k_band: float = 2500.
    late_multipole: int = 400
    late_distance: float = 800.
    ell_spacing: float = 40.
    ell_margin: int = 4000
    block_size: int = 16


def differentiation_matrix(size, width=9):
    """Matrix of the derivative of functions sampled with a unit step: finite differences between ``width`` points."""
    matrix = np.zeros((size, size))
    for row in range(size):
        first = min(max(row - width // 2, 0), size - width)
        offsets = np.arange(first, first + width) - row
        powers = offsets[None, :].astype('f8')**np.arange(width)[:, None]
        matrix[row, first:first + width] = np.linalg.solve(powers, np.eye(width)[1])
    return matrix


@jax.tree_util.register_dataclass
@dataclass
class Visibility:
    """Last scattering, on the grid :data:`background.LNA`."""
    transmission: jax.Array  # exp(-kappa), kappa being the optical depth from today
    rate: jax.Array  # visibility kappa' exp(-kappa), in 1/Mpc
    distance: jax.Array  # to the maximum of the visibility, in Mpc

    @classmethod
    def compute(cls, background, thermodynamics):
        depth = cumulative_integral((thermodynamics.opacity / background.aH)[::-1])[::-1]
        transmission = jnp.exp(-depth)
        rate = thermodynamics.opacity * transmission
        # maximum of the parabola through the three points around the largest value
        peak = jax.lax.stop_gradient(jnp.argmax(rate))
        below, largest, above = rate[peak - 1], rate[peak], rate[peak + 1]
        offset = 0.5 * (below - above) / (below - 2. * largest + above)
        tau = background.tau[peak] + offset * 0.5 * (background.tau[peak + 1] - background.tau[peak - 1])
        return cls(transmission=transmission, rate=rate, distance=background.tau[-1] - tau)


class LineOfSight:
    """Function of a :class:`Solution` that returns the angular power spectra of the CMB before lensing.

    Parameters
    ----------
    ell_max : largest multipole.
    background, thermodynamics : of the fiducial cosmology.
    """
    def __init__(self, ell_max, background, thermodynamics, sampling=Sampling()):
        self.sampling = sampling
        self.wavenumbers = PiecewiseChebyshev([*sampling.k_edges, sampling.k_lensing], [*sampling.k_sizes, sampling.k_lensing_size + 1], [False] * len(sampling.k_sizes) + [True])
        self.multipoles = MultipoleGrid(ell_max, sampling.ell_spacing)
        visibility = Visibility.compute(background, thermodynamics)
        self.fiducial_distance = float(visibility.distance)
        self._set_distances(background, visibility)
        self._set_wavenumbers()
        self._set_blocks()

    def _set_distances(self, background, visibility):
        """Distances, from the farthest one, the variable of the integral being the index: its derivative with respect to it is minus ``steps``."""
        sampling = self.sampling
        start = np.asarray(background.tau)[np.searchsorted(np.asarray(visibility.transmission), 1e-14)]
        farthest = float(background.tau[-1]) - start
        fine = np.linspace(0., farthest, 400000)
        away = np.maximum(np.abs(fine - self.fiducial_distance) - sampling.width, 0.)
        growing = sampling.step + sampling.step_growth * away**2 / (away + sampling.width)
        step = 1. / np.sqrt(1. / growing**2 + 1. / sampling.step_late**2 + 1. / (sampling.step + sampling.step_near * fine)**2)
        index = np.concatenate([[0.], np.cumsum(0.5 * (1. / step[1:] + 1. / step[:-1]) * np.diff(fine))])
        size = int(np.ceil(index[-1])) + 1
        nodes = np.linspace(0., index[-1], size)[::-1]
        self.distances = np.interp(nodes, index, fine)
        self.steps = np.interp(self.distances, fine, step) * index[-1] / (size - 1)
        self.derivative = -differentiation_matrix(size) / self.steps[:, None]  # with respect to the distance
        self.weights = self.steps.copy()
        self.weights[[0, -1]] *= 0.5

    def _set_wavenumbers(self):
        """Wavenumbers of the integral, the variable of which is the index, and their weights for an integral over ln(k)."""
        sampling = self.sampling
        low, high = sampling.k_edges[0] * 1.1, sampling.k_edges[-1] / 1.1  # margin for other cosmologies
        fine = np.geomspace(low, high, 400000)
        index = (fine + sampling.k_turn * np.log(fine / low)) / sampling.k_step
        self.k = np.interp(np.arange(np.ceil(index[0]), index[-1]), index, fine)
        self.k_weights = sampling.k_step / (self.k + sampling.k_turn)

    def _set_blocks(self):
        """Tables of Bessel functions, with the taper and the weights of the integral, for groups of multipoles that use the same distances and wavenumbers."""
        sampling, nodes = self.sampling, self.multipoles.nodes
        groups = [part for group in [nodes[nodes < sampling.late_multipole], nodes[nodes >= sampling.late_multipole]] if len(group)
                  for part in np.array_split(group, int(np.ceil(len(group) / sampling.block_size)))]
        phase = self.k[:, None] * self.steps
        low, high = sampling.resolution
        taper = np.cos(0.5 * np.pi * np.clip((phase - low) / (high - low), 0., 1.))**2
        self.blocks = []
        for ell in groups:
            nearest = 0. if ell[-1] < sampling.late_multipole else self.fiducial_distance - sampling.late_distance
            times = slice(0, int(np.sum(self.distances >= nearest)))
            largest = (ell[-1] + sampling.k_band * np.sqrt(ell[-1] / (ell[-1] + 50.))) / self.fiducial_distance
            smallest = max(ell[0] - 4. * ell[0]**(1. / 3.) - 1., 0.) / self.distances[0]
            wavenumbers = slice(int(np.searchsorted(self.k, smallest)), int(np.searchsorted(self.k, largest)))
            arguments = self.k[wavenumbers, None] * self.distances[times]
            table = library.cpu.spherical_bessel(ell, arguments) * (taper[wavenumbers, times] * self.weights[times]).astype('f4')
            self.blocks.append((ell, wavenumbers, times, jnp.asarray(np.moveaxis(table, 0, 1))))

    @property
    def table_size(self):
        """Memory of the tables, in bytes."""
        return sum(table.nbytes for *_, table in self.blocks)

    def sources(self, background, visibility, perturbations, k, scale):
        """Sources of temperature, polarization and lensing, at the distances of the grid times ``scale``: each of shape (number of distances, number of wavenumbers k)."""
        distances = scale * self.distances
        lna = interpolate(background.tau[-1] - distances, background.tau, LNA)
        derivative = -self.derivative / scale  # with respect to time
        rate, transmission = (interpolate(lna, LNA, values)[:, None] for values in [visibility.rate, visibility.transmission])
        values = perturbations.at(lna)
        polarization = rate * values['polarization']
        # gravity, and motions along the line of sight, with integrals by parts
        flux = rate * values['velocity_b'] / k + 3. / 16. * (derivative @ polarization) / k**2
        temperature = rate * (values['monopole'] + values['polarization'] / 16.) + 2. * transmission * (derivative @ values['weyl']) + derivative @ flux
        distances = scale * np.maximum(self.distances, 1.)[:, None]  # the last one is 0, where Bessel functions are 0
        lensing = 2. * values['weyl'] * jnp.maximum(1. / distances - 1. / visibility.distance, 0.)
        return temperature, 3. / 16. * polarization / (k * distances)**2, lensing

    def __call__(self, params, background, thermodynamics, perturbations, boost=None):
        """Power spectra C_l of temperature and polarization 'tt', 'ee', 'te' and of the lensing potential 'pp', without units, for multipoles from 2 to ell_max.

        Parameters
        ----------
        perturbations : for the wavenumbers ``self.wavenumbers.nodes``.
        boost : function of the wavenumber (1/Mpc) and the redshift, ratio of the non-linear matter power spectrum to the linear one, for lensing.
        """
        visibility = Visibility.compute(background, thermodynamics)
        # The spectra do not depend on it, but it matters for gradients: with fixed distances, a change of the distance to the CMB would shift the phases of
        # the transfer functions, by large amounts that almost cancel out in the spectra.
        scale = visibility.distance / self.fiducial_distance
        sources = self.sources(background, visibility, perturbations, self.wavenumbers.nodes, scale)
        k = self.k / scale
        interpolation = self.wavenumbers.matrix(k)
        # wavenumber first, then distance, and temperature, polarization or lensing
        sources = jnp.stack([interpolation @ source.T for source in sources], axis=-1)
        primordial = 4. * np.pi * primordial_spectrum(params, k) * self.k_weights * scale**2
        spectra = {name: [] for name in ['tt', 'ee', 'te', 'pp']}
        for ell, wavenumbers, times, table in self.blocks:
            exact = ell[0] < self.sampling.exact_potential
            # wavenumber, multipole, temperature, polarization or lensing; sums in single precision would add noise to the polarization, 0.6% beyond l = 7000 on a GPU
            transfer = jnp.matmul(table.astype('f8'), sources[wavenumbers, times, :3 if exact else 2])
            temperature, polarization = transfer[..., 0], transfer[..., 1] * np.sqrt((ell + 2.) * (ell + 1.) * ell * (ell - 1.))
            products = {'tt': temperature**2, 'ee': polarization**2, 'te': temperature * polarization} | ({'pp': transfer[..., 2]**2} if exact else {})
            for name, product in products.items(): spectra[name].append(primordial[wavenumbers] @ product)
        spectra = {name: jnp.concatenate(spectrum) for name, spectrum in spectra.items() if spectrum}
        ell = self.multipoles.nodes

        def limber(ell, boost=None): return limber_potential(params, background, perturbations, self.wavenumbers, visibility.distance, ell, boost=boost)

        potential, exact = limber(ell, boost), ell < self.sampling.exact_potential
        if exact.any():
            # non-linear corrections, that are small on these scales, remain in the Limber approximation
            linear = limber(ell[exact]) if boost is not None else potential[exact]
            potential = potential.at[exact].add(spectra['pp'][:exact.sum()] - linear)
        spectra['pp'] = potential
        return {name: self.multipoles(spectrum, power=2 if name == 'pp' else 1) for name, spectrum in spectra.items()}
