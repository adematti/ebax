"""Angular power spectra of the CMB: integrals over the line of sight.

The transfer function of temperature or polarization is Theta_l(k) = int dchi S(k, chi) j_l(k chi), with chi the distance and S the source. Distances and wavenumbers
are on fixed grids, for a fiducial cosmology, with Bessel functions calculated once. For another cosmology, where the CMB is ``scale`` times further, they
stand for distances ``scale`` times larger and wavenumbers ``scale`` times smaller: k chi is the same.

In a universe of curvature K, spherical Bessel functions become hyperspherical ones, of generalized wavenumber nu = sqrt(k^2 + K) (Lesgourgues & Tram 2014, arXiv:1312.2697).
With r(chi) the radius of the sphere at the distance chi, r times this function is a solution u of u'' + (nu^2 - l (l + 1) / r^2) u = 0. The spherical Bessel function times chi
obeys the same equation with 1 / chi^2 instead of 1 / r^2. The difference between the two, B, varies little with chi. Its value at the distance of the CMB gives
Phi_l(nu, chi) = chi / r sqrt(p / nu) j_l(p chi), with p^2 = nu^2 - l (l + 1) B. The integral over k is then done at fixed p.
"""
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import library
from .background import primordial_spectrum
from .grid import LNA, cumulative_integral, interpolate
from .interpolation import MultipoleGrid, PiecewiseChebyshev, matmul
from .lensing import limber_potential


@dataclass(frozen=True)
class MultipoleRange:
    """Distances and wavenumbers of the integrals for a range of multipoles.

    first : smallest multipole; the largest one is before the first one of the next range.
    turns : step of the integral over k, relative to pi over the distance to the CMB, the shortest period of the square of a transfer function. It can be larger than 1
        at large multipoles, if only distances around recombination count: j_l(k chi) oscillates in k chi with the frequency sqrt(1 - (l / k chi)^2), and contributions of large k are small.
    from_cmb : only distances up to this one from the CMB (Mpc) count.
    stride : one distance out of ``stride`` is used.
    exact_potential : whether to calculate the power spectrum of the lensing potential without the Limber approximation.
    """
    first: int
    turns: float
    from_cmb: float = np.inf
    stride: int = 1
    exact_potential: bool = False


@dataclass(frozen=True)
class Sampling:
    """Precision of the integrals over the line of sight and the wavenumber.

    k_edges, k_sizes : intervals of wavenumber (1/Mpc), and number of wavenumbers in each, where perturbations are integrated.
    k_damping : scale (1/Mpc) of :meth:`damping`.
    k_lensing : largest wavenumber for lensing (1/Mpc); the gravitational potential is extrapolated.
    k_sizes_lensing : numbers of wavenumbers beyond the last one of ``k_edges``, and per unit of ln(k).
    tolerance_lensing : relative tolerance on the perturbations there, if they are only for lensing.
    ranges : of multipoles, with the distances and wavenumbers of their integrals.
    k_turn : steps of the integral over k are uniform in k above this wavenumber (1/Mpc), and in ln(k) below it.
    step : between distances around recombination (Mpc), up to ``width`` from it.
    step_growth : then, increase of the step with the distance from recombination, until it reaches ``step_late``.
    step_near : step relative to the distance from the observer, close to it.
    resolution : two values of k times the step between which contributions are suppressed, since the Bessel functions are no longer sampled.
    k_band : wavenumbers of each multipole l extend to (l + k_band * sqrt(l / (l + 50))) / distance to the CMB.
    ell_spacing, ell_spacing_potential : between multipoles where the spectra are calculated, and that of the lensing potential.
    ell_margin : multipoles beyond the largest one of the lensed spectra: these receive power from the lensing potential at much larger ones.
    block_size : number of multipoles that share a table of Bessel functions.
    """
    k_edges: tuple = (5e-6, 0.012, 0.9)
    k_sizes: tuple = (50, 85)
    k_damping: float = 0.14
    k_lensing: float = 2.
    k_sizes_lensing: tuple = (10, 3.)
    tolerance_lensing: float = 1e-2
    ranges: tuple = (MultipoleRange(2, 0.84, exact_potential=True), MultipoleRange(15, 0.84), MultipoleRange(400, 0.94, from_cmb=800.),
                     MultipoleRange(3000, 1.1, from_cmb=800.), MultipoleRange(6000, 1.3, from_cmb=800.))
    k_turn: float = 2.5e-3
    step: float = 2.
    width: float = 100.
    step_growth: float = 0.05
    step_late: float = 40.
    step_near: float = 0.1
    resolution: tuple = (1.5, 3.)
    k_band: float = 2500.
    ell_spacing: float = 60.
    ell_spacing_potential: float = 400.
    ell_margin: int = 4000
    block_size: int = 16

    def damping(self, k):
        """Approximate damping of the sources by diffusion: divided by this function, they are interpolated in k with the same accuracy everywhere."""
        return jnp.exp(-jnp.minimum(k, self.k_edges[-1]) / self.k_damping)


class Differentiation:
    """Function that returns the derivative along the first axis of an array sampled with a unit step, divided by ``steps``: finite differences between ``width`` points."""
    def __init__(self, steps, width=9):
        size = len(steps)
        self.points = np.clip(np.arange(size) - width // 2, 0, size - width)[:, None] + np.arange(width)
        offsets = self.points - np.arange(size)[:, None]
        powers = offsets[:, None, :].astype('f8')**np.arange(width)[:, None]
        self.weights = np.linalg.solve(powers, np.broadcast_to(np.eye(width)[:, 1:2], (size, width, 1)))[..., 0] / steps[:, None]

    def __call__(self, values): return jnp.einsum('ij,ijk->ik', self.weights, values[self.points])


class Integral:
    """Wavenumbers, distances and Bessel functions of the integrals for a range of multipoles.

    Parameters
    ----------
    ell : multipoles.
    line_of_sight : LineOfSight.
    options : MultipoleRange.
    """
    def __init__(self, ell, line_of_sight, options):
        sampling, distance = line_of_sight.sampling, line_of_sight.fiducial_distance
        self.exact_potential, self.damping = options.exact_potential, sampling.damping
        # From the farthest distance. The variable of the integral over the distance is the index.
        self.distances = slice(0, int(np.sum(line_of_sight.distances >= distance - options.from_cmb)), options.stride)
        distances, steps = line_of_sight.distances[self.distances], options.stride * line_of_sight.steps[self.distances]
        weights = steps * np.where(np.isin(np.arange(len(steps)), [0, len(steps) - 1]), 0.5, 1.)

        def smallest(ell): return max(ell - 4. * ell**(1. / 3.) - 1., 0.) / distances[0]
        def largest(ell): return (ell + sampling.k_band * np.sqrt(ell / (ell + 50.))) / distance

        # Wavenumbers of the integral, the variable of which is the index, and their weights for an integral over ln(k), with some margin for other cosmologies
        step = options.turns * np.pi / distance
        fine = np.geomspace(max(sampling.k_edges[0] * 1.1, smallest(ell[0])), min(sampling.k_edges[-1] / 1.1, largest(ell[-1])), 400000)
        turn = sampling.k_turn * (fine[0] < sampling.k_turn)
        index = (fine + turn * np.log(fine / fine[0])) / step
        self.k = np.interp(np.arange(np.ceil(index[0]), index[-1]), index, fine)
        self.k_weights = step / (self.k + turn)
        phase, (low, high) = self.k[:, None] * steps, sampling.resolution
        weights = weights * np.cos(0.5 * np.pi * np.clip((phase - low) / (high - low), 0., 1.))**2
        self.blocks = []  # groups of multipoles that use the same wavenumbers, and their Bessel functions, multiplied by the weights
        for ell in np.array_split(ell, int(np.ceil(len(ell) / sampling.block_size))):
            rows = slice(*(int(np.searchsorted(self.k, limit)) for limit in [smallest(ell[0]), largest(ell[-1])]))
            table = library.cpu.spherical_bessel(ell, self.k[rows, None] * distances) * weights[rows].astype('f4')
            self.blocks.append((ell, rows, jnp.asarray(np.moveaxis(table, 0, 1), dtype=line_of_sight.dtype)))

    def __call__(self, wavenumbers, sources, scale, primordial, curvature=None):
        """Power spectra 'tt', 'ee', 'te', and 'pp' with ``exact_potential``, at the multipoles of the range.

        Parameters
        ----------
        wavenumbers : PiecewiseChebyshev, the nodes of which are those of the sources.
        sources : of temperature, polarization and lensing, divided by :meth:`Sampling.damping`.
        scale : distance to the CMB relative to the fiducial one.
        primordial : function of the wavenumber, primordial power spectrum.
        curvature : for a curved universe, K and B, see the top of this file, and :meth:`Background.to_grid`.
        """
        k = self.k / scale
        sources = [source[self.distances].T.astype(self.blocks[0][-1].dtype) for source in sources[:3 if self.exact_potential else 2]]

        def interpolate_sources(k, expected=None):
            """Wavenumber first, then distance, and temperature, polarization or lensing."""
            interpolation = wavenumbers.matrices(k, expected=expected)
            return jnp.stack([wavenumbers.product(interpolation, source) for source in sources], axis=-1)

        def weights(k): return 4. * np.pi * primordial(k) * self.damping(k)**2 * scale**2

        if curvature is None: sources_flat, weights_flat = interpolate_sources(k, expected=self.k), weights(k) * self.k_weights
        spectra = []
        for ell, rows, table in self.blocks:
            # transfer functions: wavenumber, multipole, temperature, polarization or lensing
            if curvature is None: transfer, weight = matmul(table, sources_flat[rows]).astype('f8'), weights_flat[rows]
            else: transfer, weight = self._curved(ell, table, k[rows], curvature, interpolate_sources, weights)
            temperature, polarization = transfer[..., 0], transfer[..., 1] * np.sqrt((ell + 2.) * (ell + 1.) * ell * (ell - 1.))
            products = {'tt': temperature**2, 'ee': polarization**2, 'te': temperature * polarization} | ({'pp': transfer[..., 2]**2} if self.exact_potential else {})
            if curvature is None: spectra.append({name: weight @ product for name, product in products.items()})
            else: spectra.append({name: self.k_weights[rows] @ (weight * product) for name, product in products.items()})
        return {name: jnp.concatenate([block[name] for block in spectra]) for name in spectra[0]}

    @staticmethod
    def _curved(ell, table, p, curvature, interpolate_sources, weights, size=3):
        """Transfer functions, and weights of their squares in the integral over ln(p), both functions of p and of the multipole, in a curved universe.

        The wavenumber k of the sources depends on both: they are interpolated in l (l + 1) between ``size`` values.
        """
        curvature, difference, to_grid = curvature
        square = ell * (ell + 1.)
        nodes = np.linspace(square[0], square[-1], min(size, len(ell)))
        interpolation = np.array([np.prod([(square - other) / (node - other) for other in nodes if other != node], axis=0) * np.ones(len(ell)) for node in nodes])

        def wavenumber2(square): return p[:, None]**2 + square * difference - curvature

        def positive(square): return jnp.maximum(wavenumber2(square), 1e-12)

        k_nodes = to_grid(jnp.sqrt(positive(nodes)))
        transfer = sum(matmul(table, interpolate_sources(k_nodes[:, node])).astype('f8') * interpolation[node][:, None] for node in range(len(nodes)))
        k2 = positive(square)
        inside = k2 >= jnp.maximum(8. * curvature, -curvature)
        k2 = jnp.where(inside, k2, 1.)
        return transfer, jnp.where(inside, weights(jnp.sqrt(k2)) * p[:, None]**3 / (k2 * jnp.sqrt(k2 + curvature)), 0.)


@jax.tree_util.register_dataclass
@dataclass
class Visibility:
    """Last scattering, on the grid :data:`grid.LNA`."""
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
    k_max : largest wavenumber where perturbations are integrated (1/Mpc), if it is larger than ``sampling.k_lensing``.
    precision : of the matrix products, 'standard' for single precision, or 'double'.
    """
    def __init__(self, ell_max, background, thermodynamics, sampling=Sampling(), k_max=0., precision='standard'):
        self.dtype = library.PRECISIONS[precision]
        self.sampling, k_max, size = sampling, max(k_max, sampling.k_lensing), sampling.k_sizes_lensing
        size = int(size[0] + size[1] * np.log(k_max / sampling.k_edges[-1]))
        self.wavenumbers = PiecewiseChebyshev([*sampling.k_edges, k_max], [*sampling.k_sizes, size + 1], [False] * len(sampling.k_sizes) + [True])
        self.multipoles = MultipoleGrid(ell_max, sampling.ell_spacing)
        self.multipoles_potential = MultipoleGrid(ell_max, sampling.ell_spacing_potential, among=self.multipoles.nodes)
        visibility = Visibility.compute(background, thermodynamics)
        self.fiducial_distance = float(visibility.distance)
        self._set_distances(background, visibility)
        nodes, bounds = self.multipoles.nodes, [options.first for options in sampling.ranges] + [np.inf]
        self.integrals = [Integral(ell, self, options) for options, first, last in zip(sampling.ranges, bounds[:-1], bounds[1:])
                          if len(ell := nodes[(nodes >= first) & (nodes < last)])]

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
        self.derivative = Differentiation(-self.steps)  # with respect to the distance

    @property
    def table_size(self):
        """Memory of the tables, in bytes."""
        return sum(table.nbytes for integral in self.integrals for *_, table in integral.blocks)

    def sources(self, background, visibility, perturbations, k, scale):
        """Sources of temperature, polarization and lensing, at the distances of the grid times ``scale``: each of shape (number of distances, number of wavenumbers k)."""
        distances = scale * self.distances
        lna = interpolate(background.tau[-1] - distances, background.tau, LNA)
        def derivative(values): return -self.derivative(values) / scale  # with respect to time

        rate, transmission = (interpolate(lna, LNA, values)[:, None] for values in [visibility.rate, visibility.transmission])
        values = perturbations.at(lna, 'velocity_b', 'weyl')
        # in a curved universe, distances become radii, and the source of polarization is divided by the square of s_2, which multiplies its multipoles
        if background.curved: values['polarization'] = values['polarization'] / (1. - 3. * background.curvature / k**2)
        polarization = rate * values['polarization']
        # gravity, and motions along the line of sight, with integrals by parts
        flux = rate * values['velocity_b'] / k + 3. / 16. * derivative(polarization) / k**2
        temperature = rate * (values['monopole'] + values['polarization'] / 16.) + 2. * transmission * derivative(values['weyl']) + derivative(flux)
        distances = scale * np.maximum(self.distances, 1.)  # the last one is 0, where Bessel functions are 0
        radii = background.radius(distances)
        lensing = 2. * values['weyl'] * jnp.maximum(background.radius(visibility.distance - distances) / (background.radius(visibility.distance) * radii), 0.)[:, None]
        sources = temperature, 3. / 16. * polarization / (k * radii[:, None])**2, lensing
        return tuple(source * (distances / radii)[:, None] for source in sources) if background.curved else sources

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
        nodes = background.from_grid(self.wavenumbers.nodes)
        sources = [source / self.sampling.damping(nodes) for source in self.sources(background, visibility, perturbations, nodes, scale)]
        curvature = (background.curvature, 1. / background.radius(visibility.distance)**2 - 1. / visibility.distance**2, background.to_grid) if background.curved else None
        spectra = [integral(self.wavenumbers, sources, scale, partial(primordial_spectrum, params), curvature=curvature) for integral in self.integrals]
        spectra, exact = {name: jnp.concatenate([spectrum[name] for spectrum in spectra]) for name in ['tt', 'ee', 'te']}, [spectrum['pp'] for spectrum in spectra if 'pp' in spectrum]
        ell = self.multipoles_potential.nodes

        def limber(ell, boost=None): return limber_potential(params, background, perturbations, self.wavenumbers, visibility.distance, ell, boost=boost)

        potential = limber(ell, boost)
        if exact:
            exact = jnp.concatenate(exact)
            size = int(np.sum(ell <= self.multipoles.nodes[len(exact) - 1]))
            # non-linear corrections, that are small on these scales, remain in the Limber approximation
            linear = limber(ell[:size]) if boost is not None else potential[:size]
            potential = potential.at[:size].add(exact[np.searchsorted(self.multipoles.nodes, ell[:size])] - linear)
        return {name: self.multipoles(spectrum) for name, spectrum in spectra.items()} | {'pp': self.multipoles_potential(potential, power=2)}
