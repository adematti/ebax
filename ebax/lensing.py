"""Gravitational lensing of the CMB: power spectrum of the lensing potential in the Limber approximation, and lensed spectra."""
import jax.numpy as jnp
import numpy as np

from .background import primordial_spectrum
from .grid import LNA, interpolate
from .interpolation import extrapolate


def gauss_legendre(size, count):
    """Angles beta and weights of the ``count`` nodes with the smallest angles, for the Gauss quadrature with ``size`` nodes of functions of cos(beta) on the sphere."""
    beta = np.pi * (np.arange(count) + 0.75) / (size + 0.5)
    for _ in range(4):  # Newton's method
        x = np.cos(beta)
        below, value = np.ones(count), x
        for ell in range(1, size): below, value = value, ((2. * ell + 1.) * x * value - ell * below) / (ell + 1.)
        derivative = -size * (below - x * value) / np.sin(beta)  # with respect to beta
        beta = beta - value / derivative
    return beta, 2. / derivative**2


def wigner_d(first, second, beta, ell_max):
    """Wigner functions d^ell_{first, second}(beta) for multipoles from 0 to ell_max, of shape (ell_max + 1, len(beta)), for first >= |second|."""
    values = np.zeros((ell_max + 1, len(beta)))
    # for ell = first: sqrt(binomial(2 first, first + second)) cos(beta / 2)^(first + second) (-sin(beta / 2))^(first - second)
    binomial = np.prod([(first + second + index) / index for index in range(1, first - second + 1)])
    values[first] = np.sqrt(binomial) * np.cos(0.5 * beta)**(first + second) * (-np.sin(0.5 * beta))**(first - second)
    below, x, start = np.zeros(len(beta)), np.cos(beta), first
    if first == 0: values[1], below, start = x, values[0], 1
    for ell in range(start, ell_max):
        previous = (ell + 1.) * np.sqrt((ell**2 - first**2) * (ell**2 - second**2)) * below
        below = values[ell]
        values[ell + 1] = ((2. * ell + 1.) * (ell * (ell + 1.) * x - first * second) * below - previous) / (ell * np.sqrt(((ell + 1.)**2 - first**2) * ((ell + 1.)**2 - second**2)))
    return values


def limber_potential(params, background, perturbations, wavenumbers, distance, ell, size=80, boost=None):
    """Power spectrum of the lensing potential C_L in the Limber approximation.

    Beyond the largest wavenumber of the perturbations, the gravitational potential times k^2 is a linear function of ln(k), like the growth of cold dark matter
    during radiation domination.

    Parameters
    ----------
    perturbations : for the wavenumbers ``wavenumbers.nodes``.
    distance : to the CMB, in Mpc.
    ell : multipoles.
    size : number of distances in the integral.
    boost : function of the wavenumber (1/Mpc) and the redshift, ratio of the non-linear matter power spectrum to the linear one.
    """
    nodes, weights = np.polynomial.legendre.leggauss(size)
    fraction, weights = 0.5 * (1. + nodes), 0.5 * weights
    distances = fraction * distance
    lna = interpolate(background.tau[-1] - distances, background.tau, LNA)
    radii, lens = background.radius(distances), background.radius(distance - distances)
    generalized = (ell[:, None] + 0.5) / radii
    k = jnp.sqrt(generalized**2 - background.curvature)
    values = perturbations.at(lna, 'weyl', 'weyl')['weyl']
    potential = wavenumbers(background.to_grid(k), values)
    potential = jnp.where(k > wavenumbers.nodes[-1], extrapolate(k.T, wavenumbers.nodes, values * wavenumbers.nodes**2).T / k**2, potential)
    integrand = radii * (generalized / k)**2 * primordial_spectrum(params, k) * (potential * lens / (background.radius(distance) * radii))**2
    if boost is not None: integrand = integrand * boost(k, jnp.exp(-lna) - 1.)
    return 8. * np.pi**2 / (ell + 0.5)**3 * distance * (integrand @ weights)


class LensedSpectra:
    """Function that returns the lensed spectra of the CMB, from their correlation functions on the sphere (Challinor & Lewis 2005).

    They are calculated at second order in the anisotropic part of the correlation of deflections. Only the difference with the spectra before lensing goes
    through correlation functions, for angles smaller than ``largest_angle``. Double precision is needed: at multipoles of 7000, rounding errors of single precision
    on the correlation functions, dominated by large scales, are 1% of the lensed spectra.

    In sums over multipoles, everything but the Wigner functions varies slowly: it is a spline through its values at a few multipoles, and the sums of the
    Wigner functions multiplied by this spline are calculated once.

    Parameters
    ----------
    ell_max : largest multipole of the lensed spectra.
    multipoles : MultipoleGrid of the spectra before lensing.
    largest_angle : the lensed spectrum of B modes is only accurate for multipoles much larger than pi / largest_angle.
    size : number of nodes of the quadrature over the sphere, of which only those at small angles are used.
    """
    PAIRS = [(0, 0), (1, 1), (1, -1), (2, 2), (2, -2), (2, 0), (3, 1), (3, -1), (3, -3), (4, 0), (4, -2), (4, -4)]

    def __init__(self, ell_max, multipoles, largest_angle=np.pi / 32., size=None):
        self.ell_max, self.nodes, ell = ell_max, multipoles.nodes, multipoles.ell
        size = size or (ell_max + ell[-1]) // 2 + 1500
        beta, weights = gauss_legendre(size, int(size * largest_angle / np.pi))
        self.weights = 2. * np.pi * weights * np.cos(0.5 * np.pi * np.clip(5. * (beta / largest_angle - 0.8), 0., 1.))**2
        # the spline goes through ell (ell + 1) C_ell, multiplied by functions of ell
        spline = multipoles.matrix.T * (2. * ell + 1.) / (4. * np.pi * ell * (ell + 1.))
        self.total, self.sums, self.functions = spline.sum(axis=-1), {}, {}
        for pair in self.PAIRS:
            function = wigner_d(*pair, beta, ell[-1])[2:]
            self.sums[pair] = jnp.asarray(spline @ function)
            if pair in [(0, 0), (2, 0), (2, 2), (2, -2)]: self.functions[pair] = jnp.asarray(function[:ell_max - 1])

    def __call__(self, spectra):
        """spectra : dictionary of C_l before lensing, 'tt', 'ee', 'te', and that of the lensing potential 'pp', for multipoles from 2. Returns 'tt', 'ee', 'te', 'bb'."""
        d, half = self.sums, 0.5 * self.nodes * (self.nodes + 1.)
        density = {name: 2. * half * spectra[name][self.nodes - 2] for name in ['tt', 'ee', 'te', 'pp']}
        deflection = 2. * half * density['pp']
        # variance of the difference of deflections between two directions, and its anisotropic part
        isotropic, anisotropic = self.total @ deflection - deflection @ d[1, 1], deflection @ d[1, -1]
        change = jnp.expm1(-half[:, None] * isotropic)

        def correlation(name, *orders):
            """Lensed correlation function minus the one before lensing. Each order is a dictionary of the coefficients of the Wigner functions."""
            return sum(anisotropic**order * ((density[name] * half**order) @ ((change if order == 0 else 1. + change) * sum(coefficient * d[pair] for pair, coefficient in coefficients.items())))
                       for order, coefficients in enumerate(orders))

        def multipoles(correlation, pair): return self.functions[pair] @ (self.weights * correlation)

        temperature = correlation('tt', {(0, 0): 1.}, {(1, -1): 1.}, {(0, 0): 0.25, (2, -2): 0.25})
        cross = correlation('te', {(2, 0): 1.}, {(1, 1): 0.5, (3, -1): 0.5}, {(2, 0): 0.375, (4, -2): 0.125})
        plus = correlation('ee', {(2, 2): 1.}, {(3, 1): 1.}, {(2, 2): 0.25, (4, 0): 0.25})
        minus = correlation('ee', {(2, -2): 1.}, {(1, -1): 0.5, (3, -3): 0.5}, {(2, -2): 0.25, (0, 0): 0.125, (4, -4): 0.125})
        plus, minus = multipoles(plus, (2, 2)), multipoles(minus, (2, -2))
        lensed = {name: spectra[name][:self.ell_max - 1] for name in ['tt', 'ee', 'te']}
        return {'tt': lensed['tt'] + multipoles(temperature, (0, 0)), 'ee': lensed['ee'] + 0.5 * (plus + minus), 'te': lensed['te'] + multipoles(cross, (2, 0)),
                'bb': 0.5 * (plus - minus)}
