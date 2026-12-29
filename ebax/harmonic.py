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

import jax
import jax.numpy as jnp
import numpy as np

from . import solvers
from .grid import LNA
from .interpolation import MultipoleGrid, PiecewiseChebyshev, extrapolate, interpolate, matmul
from .thermodynamics import Visibility


@jax.tree_util.register_dataclass
@dataclass
class Harmonic:
    """Power spectra C_l of the CMB, without units: dictionaries of arrays that start at l = 0, where they are 0, as at l = 1, and stop at the largest multipole of the engine."""
    ell: jax.Array  # multipoles
    unlensed_cl: dict  # 'tt', 'ee', 'te'
    lens_potential_cl: dict  # 'pp'
    lensed_cl: dict = None  # 'tt', 'ee', 'te', 'bb'; None without lensing


@dataclass(frozen=True)
class MultipoleRange:
    """Distances and wavenumbers of the integrals for a range of multipoles.

    Attributes
    ----------
    first : int
        Smallest multipole; the largest one is before the first one of the next range.
    turns : float
        Step of the integral over k, relative to pi over the distance to the CMB, the shortest period of the square of a transfer function. It can be larger than 1
        at large multipoles, if only distances around recombination count: j_l(k chi) oscillates in k chi with the frequency sqrt(1 - (l / k chi)^2), and contributions of large k are small.
    from_cmb : float
        Only distances up to this one from the CMB (Mpc) count.
    stride : int
        One distance out of ``stride`` is used.
    exact_potential : bool
        Whether to calculate the power spectrum of the lensing potential without the Limber approximation.
    """
    first: int
    turns: float
    from_cmb: float = np.inf
    stride: int = 1
    exact_potential: bool = False


@dataclass(frozen=True)
class Sampling:
    """Precision of the integrals over the line of sight and the wavenumber.

    Attributes
    ----------
    k_edges, k_sizes : tuple
        Intervals of wavenumber (1/Mpc), and number of wavenumbers in each, where perturbations are integrated.
    k_damping : float
        Scale (1/Mpc) of :meth:`damping`.
    k_lensing : float
        Largest wavenumber for lensing (1/Mpc); the gravitational potential is extrapolated.
    k_sizes_lensing : tuple
        Numbers of wavenumbers beyond the last one of ``k_edges``, and per unit of ln(k).
    tolerance_lensing : float
        Relative tolerance on the perturbations there, if they are only for lensing.
    ranges : tuple
        Ranges of multipoles, with the distances and wavenumbers of their integrals.
    k_turn : float
        Steps of the integral over k are uniform in k above this wavenumber (1/Mpc), and in ln(k) below it.
    step, width : float
        Step between distances around recombination, up to ``width`` from it, both in Mpc.
    step_growth, step_late : float
        Then, increase of the step with the distance from recombination, until it reaches ``step_late`` (Mpc).
    step_near : float
        Step relative to the distance from the observer, close to it.
    resolution : tuple
        Two values of k times the step between which contributions are suppressed, since the Bessel functions are no longer sampled.
    k_band : float
        Wavenumbers of each multipole l extend to (l + k_band * sqrt(l / (l + 50))) / distance to the CMB.
    ell_spacing, ell_spacing_potential : float
        Spacing between multipoles where the spectra are calculated, and that of the lensing potential.
    ell_margin : int
        Multipoles beyond the largest one of the lensed spectra, which receive power from the lensing potential at much larger ones.
    block_size : int
        Number of multipoles that share a table of Bessel functions.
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


class Projection:
    """Function that projects the sources on the sky for a range of multipoles, with tables of Bessel functions.

    Parameters
    ----------
    ell : array
        Multipoles.
    line_of_sight : LineOfSight
        With the distances, for the fiducial cosmology.
    options : MultipoleRange
        Distances and wavenumbers to use.
    """
    def __init__(self, ell, line_of_sight, options):
        sampling, distance = line_of_sight.sampling, line_of_sight.fiducial_distance
        self.exact_potential, self.damping = options.exact_potential, sampling.damping
        # From the farthest distance. The variable of the integral over the distance is the index.
        self.selection = slice(0, int(np.sum(line_of_sight.distances >= distance - options.from_cmb)), options.stride)
        distances, steps = line_of_sight.distances[self.selection], options.stride * line_of_sight.steps[self.selection]

        def smallest_k(ell): return max(ell - 4. * ell**(1. / 3.) - 1., 0.) / distances[0]
        def largest_k(ell): return (ell + sampling.k_band * np.sqrt(ell / (ell + 50.))) / distance

        # Wavenumbers of the integral, the variable of which is the index, and their weights for an integral over ln(k), with some margin for other cosmologies
        step = options.turns * np.pi / distance
        fine = np.geomspace(max(sampling.k_edges[0] * 1.1, smallest_k(ell[0])), min(sampling.k_edges[-1] / 1.1, largest_k(ell[-1])), 400000)
        turn = sampling.k_turn * (fine[0] < sampling.k_turn)
        index = (fine + turn * np.log(fine / fine[0])) / step
        self.k = np.interp(np.arange(np.ceil(index[0]), index[-1]), index, fine)
        self.k_weights = step / (self.k + turn)

        # Trapezoidal rule over the distance, without the contributions where the Bessel functions are not sampled
        low, high = sampling.resolution
        weights = steps * np.where(np.isin(np.arange(len(steps)), [0, len(steps) - 1]), 0.5, 1.)
        weights = weights * np.cos(0.5 * np.pi * np.clip((self.k[:, None] * steps - low) / (high - low), 0., 1.))**2
        self.blocks = []  # groups of multipoles that use the same wavenumbers, with their rows in self.k, and their Bessel functions, multiplied by the weights
        for ell in np.array_split(ell, int(np.ceil(len(ell) / sampling.block_size))):
            rows = slice(int(np.searchsorted(self.k, smallest_k(ell[0]))), int(np.searchsorted(self.k, largest_k(ell[-1]))))
            bessel = solvers.cpu.spherical_bessel(ell, self.k[rows, None] * distances) * weights[rows].astype('f4')
            self.blocks.append((ell, rows, jnp.asarray(np.moveaxis(bessel, 0, 1), dtype=line_of_sight.dtype)))

    def __call__(self, interpolator, sources, scale, background, primordial, shift=None):
        """Power spectra at the multipoles of the range.

        Parameters
        ----------
        interpolator : PiecewiseChebyshev
            Interpolation in wavenumber, the nodes of which are those of the sources.
        sources : list
            Sources of temperature, polarization and lensing, divided by :meth:`Sampling.damping`.
        scale : array
            Distance to the CMB relative to the fiducial one.
        background : Background
            For the curvature.
        primordial : Primordial
            Primordial power spectrum.
        shift : array, optional
            For a curved universe, B, see the top of this file.

        Returns
        -------
        spectra : dict
            'tt', 'ee', 'te', and 'pp' with ``exact_potential``.
        """
        p = self.k / scale  # this is k in a flat universe
        sources = [source[self.selection].T.astype(self.blocks[0][-1].dtype) for source in sources[:3 if self.exact_potential else 2]]

        def interpolate_sources(k, expected=None):
            """Wavenumber first, then distance, and temperature, polarization or lensing."""
            matrices = interpolator.matrices(k, expected=expected)
            return jnp.stack([interpolator.product(matrices, source) for source in sources], axis=-1)

        def weights(k): return 4. * np.pi * primordial.pk_k(k) * self.damping(k)**2 * scale**2

        if shift is None: sources_p, weights_p = interpolate_sources(p, expected=self.k), weights(p) * self.k_weights
        spectra = []
        for ell, rows, bessel in self.blocks:
            # Transfer functions of temperature, polarization and lensing, by wavenumber and multipole, and weights of their squares in the integral over p
            if shift is None:
                transfer, weight = matmul(bessel, sources_p[rows]).astype('f8'), weights_p[rows]
            else:
                # The wavenumber k of the sources depends on p and on the multipole: they are interpolated in l (l + 1) between 3 values
                p_block, curvature, angular = p[rows], background.curvature, ell * (ell + 1.)

                def get_k2(angular): return p_block[:, None]**2 + angular * shift - curvature

                nodes = np.linspace(angular[0], angular[-1], min(3, len(ell)))
                k_nodes = background.k_to_nodes(jnp.sqrt(jnp.maximum(get_k2(nodes), 1e-12)))
                transfer = 0
                for index, node in enumerate(nodes):
                    lagrange = np.prod([(angular - other) / (node - other) for other in nodes if other != node], axis=0) * np.ones(len(ell))
                    transfer += matmul(bessel, interpolate_sources(k_nodes[:, index])).astype('f8') * lagrange[:, None]
                # only wavenumbers that exist in this universe count
                k2 = jnp.maximum(get_k2(angular), 1e-12)
                exists = k2 >= jnp.maximum(8. * curvature, -curvature)
                k2 = jnp.where(exists, k2, 1.)
                weight = jnp.where(exists, weights(jnp.sqrt(k2)) * p_block[:, None]**3 / (k2 * jnp.sqrt(k2 + curvature)), 0.)
            temperature, polarization = transfer[..., 0], transfer[..., 1] * np.sqrt((ell + 2.) * (ell + 1.) * ell * (ell - 1.))
            products = {'tt': temperature**2, 'ee': polarization**2, 'te': temperature * polarization}
            if self.exact_potential: products['pp'] = transfer[..., 2]**2
            if shift is None: spectra.append({name: weight @ product for name, product in products.items()})
            else: spectra.append({name: self.k_weights[rows] @ (weight * product) for name, product in products.items()})
        return {name: jnp.concatenate([block[name] for block in spectra]) for name in spectra[0]}


def limber_potential(ell, background, primordial, perturbations, interpolator, distance, size=80, boost=None):
    """Power spectrum of the lensing potential C_L in the Limber approximation.

    Beyond the largest wavenumber of the perturbations, the gravitational potential times k^2 is a linear function of ln(k), like the growth of cold dark matter
    during radiation domination.

    Parameters
    ----------
    ell : array
        Multipoles.
    background, primordial, perturbations : Background, Primordial, Perturbations
        Sections of the solution.
    interpolator : PiecewiseChebyshev
        Interpolation in wavenumber, the nodes of which are those of the perturbations.
    distance : array
        Distance to the CMB, in Mpc.
    size : int, optional
        Number of distances in the integral.
    boost : callable, optional
        Function of the wavenumber (1/Mpc) and the redshift, ratio of the non-linear matter power spectrum to the linear one.
    """
    nodes, weights = np.polynomial.legendre.leggauss(size)
    fraction, weights = 0.5 * (1. + nodes), 0.5 * weights
    distances = fraction * distance
    lna = interpolate(background.tau[-1] - distances, background.tau, LNA)
    radii, radii_to_cmb = background.radius(distances), background.radius(distance - distances)
    generalized_k = (ell[:, None] + 0.5) / radii  # sqrt(k^2 + K)
    k = jnp.sqrt(generalized_k**2 - background.curvature)
    weyl = perturbations.at(lna, ['weyl'])['weyl']
    inside = interpolator(background.k_to_nodes(k), weyl)
    beyond = extrapolate(k.T, interpolator.nodes, weyl * interpolator.nodes**2).T / k**2
    potential = jnp.where(k > interpolator.nodes[-1], beyond, inside)
    integrand = radii * (generalized_k / k)**2 * primordial.pk_k(k) * (potential * radii_to_cmb / (background.radius(distance) * radii))**2
    if boost is not None: integrand = integrand * boost(k, jnp.exp(-lna) - 1.)
    return 8. * np.pi**2 / (ell + 0.5)**3 * distance * (integrand @ weights)


class LineOfSight:
    """Function that returns the angular power spectra of the CMB before lensing, and that of the lensing potential.

    Parameters
    ----------
    ellmax : int
        Largest multipole.
    thermodynamics : Thermodynamics
        That of the fiducial cosmology.
    sampling : Sampling, optional
        Precision of the integrals.
    k_max : float, optional
        Largest wavenumber where perturbations are integrated (1/Mpc), if it is larger than ``sampling.k_lensing``.
    precision : str, optional
        Precision of the matrix products: 'standard' for single precision, or 'double'.
    """
    def __init__(self, ellmax, thermodynamics, sampling=Sampling(), k_max=0., precision='standard'):
        self.sampling, self.dtype = sampling, solvers.PRECISIONS[precision]

        # Wavenumbers of the perturbations, and multipoles of the spectra
        k_max, (size, density) = max(k_max, sampling.k_lensing), sampling.k_sizes_lensing
        size_lensing = int(size + density * np.log(k_max / sampling.k_edges[-1])) + 1
        self.interpolator = PiecewiseChebyshev([*sampling.k_edges, k_max], [*sampling.k_sizes, size_lensing], [False] * len(sampling.k_sizes) + [True])
        self.multipoles = MultipoleGrid(ellmax, sampling.ell_spacing)
        self.multipoles_potential = MultipoleGrid(ellmax, sampling.ell_spacing_potential, among=self.multipoles.nodes)

        # Distances, from the farthest one, the variable of the integral being the index: its derivative with respect to it is minus ``steps``
        background, visibility = thermodynamics.background, Visibility.compute(thermodynamics)
        self.fiducial_distance = float(visibility.distance)
        start = np.asarray(background.tau)[np.searchsorted(np.asarray(visibility.transmission), 1e-14)]
        farthest = float(background.tau[-1]) - start
        fine = np.linspace(0., farthest, 400000)
        from_recombination = np.maximum(np.abs(fine - self.fiducial_distance) - sampling.width, 0.)
        growing = sampling.step + sampling.step_growth * from_recombination**2 / (from_recombination + sampling.width)
        step = 1. / np.sqrt(1. / growing**2 + 1. / sampling.step_late**2 + 1. / (sampling.step + sampling.step_near * fine)**2)
        index = np.concatenate([[0.], np.cumsum(0.5 * (1. / step[1:] + 1. / step[:-1]) * np.diff(fine))])
        size = int(np.ceil(index[-1])) + 1
        self.distances = np.interp(np.linspace(0., index[-1], size)[::-1], index, fine)
        self.steps = np.interp(self.distances, fine, step) * index[-1] / (size - 1)
        self.derivative = Differentiation(-self.steps)  # with respect to the distance

        # Bessel functions
        nodes, bounds = self.multipoles.nodes, [options.first for options in sampling.ranges] + [np.inf]
        self.projections = [Projection(ell, self, options) for options, first, last in zip(sampling.ranges, bounds[:-1], bounds[1:])
                            if len(ell := nodes[(nodes >= first) & (nodes < last)])]

    def sources(self, background, visibility, perturbations, k, scale):
        """Sources of temperature, polarization and lensing, at the distances of the grid times ``scale``: each of shape (number of distances, number of wavenumbers k)."""
        distances = scale * self.distances
        lna = interpolate(background.tau[-1] - distances, background.tau, LNA)

        def derivative(values): return -self.derivative(values) / scale  # with respect to time

        rate, transmission = (interpolate(lna, LNA, values)[:, None] for values in [visibility.rate, visibility.transmission])
        velocity_b, monopole, polarization, weyl = perturbations.at(lna, ['velocity_b', 'monopole', 'polarization', 'weyl']).values()
        # in a curved universe, distances become radii, and the source of polarization is divided by the square of s_2, which multiplies its multipoles
        if background.curved: polarization = polarization / (1. - 3. * background.curvature / k**2)
        scattered = rate * polarization
        # gravity, and motions along the line of sight, with integrals by parts
        flux = rate * velocity_b / k + 3. / 16. * derivative(scattered) / k**2
        temperature = rate * (monopole + polarization / 16.) + 2. * transmission * derivative(weyl) + derivative(flux)
        distances = scale * np.maximum(self.distances, 1.)  # the last one is 0, where Bessel functions are 0
        radii = background.radius(distances)
        efficiency = jnp.maximum(background.radius(visibility.distance - distances) / (background.radius(visibility.distance) * radii), 0.)
        sources = temperature, 3. / 16. * scattered / (k * radii[:, None])**2, 2. * weyl * efficiency[:, None]
        return tuple(source * (distances / radii)[:, None] for source in sources) if background.curved else sources

    def __call__(self, thermodynamics, primordial, perturbations, boost=None):
        """Power spectra C_l, without units, for multipoles from 2 to ellmax.

        Parameters
        ----------
        thermodynamics, primordial, perturbations : Thermodynamics, Primordial, Perturbations
            Sections of the solution. Perturbations are those of the wavenumbers ``self.interpolator.nodes``.
        boost : callable, optional
            Function of the wavenumber (1/Mpc) and the redshift, ratio of the non-linear matter power spectrum to the linear one, for lensing.

        Returns
        -------
        unlensed : dict
            Spectra of temperature and polarization 'tt', 'ee' and 'te'.
        potential : dict
            That of the lensing potential 'pp'.
        """
        background, visibility = thermodynamics.background, Visibility.compute(thermodynamics)
        # The spectra do not depend on it, but it matters for gradients: with fixed distances, a change of the distance to the CMB would shift the phases of
        # the transfer functions, by large amounts that almost cancel out in the spectra.
        scale = visibility.distance / self.fiducial_distance
        k = background.nodes_to_k(self.interpolator.nodes)
        sources = [source / self.sampling.damping(k) for source in self.sources(background, visibility, perturbations, k, scale)]
        shift = 1. / background.radius(visibility.distance)**2 - 1. / visibility.distance**2 if background.curved else None
        blocks = [projection(self.interpolator, sources, scale, background, primordial, shift=shift) for projection in self.projections]
        unlensed = {name: self.multipoles(jnp.concatenate([block[name] for block in blocks])) for name in ['tt', 'ee', 'te']}

        ell = self.multipoles_potential.nodes

        def limber(ell, boost=None): return limber_potential(ell, background, primordial, perturbations, self.interpolator, visibility.distance, boost=boost)

        potential = limber(ell, boost)
        exact = [block['pp'] for block in blocks if 'pp' in block]
        if exact:
            exact = jnp.concatenate(exact)
            size = int(np.sum(ell <= self.multipoles.nodes[len(exact) - 1]))
            # non-linear corrections, that are small on these scales, remain in the Limber approximation
            linear = limber(ell[:size]) if boost is not None else potential[:size]
            potential = potential.at[:size].add(exact[np.searchsorted(self.multipoles.nodes, ell[:size])] - linear)
        return unlensed, {'pp': self.multipoles_potential(potential, power=2)}
