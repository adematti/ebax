"""Lensed spectra of the CMB, from those before lensing and that of the lensing potential."""
import jax.numpy as jnp
import numpy as np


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


def wigner_d(first, second, beta, ellmax):
    """Wigner functions d^ell_{first, second}(beta) for multipoles from 0 to ellmax, of shape (ellmax + 1, len(beta)), for first >= |second|."""
    values = np.zeros((ellmax + 1, len(beta)))
    # for ell = first: sqrt(binomial(2 first, first + second)) cos(beta / 2)^(first + second) (-sin(beta / 2))^(first - second)
    binomial = np.prod([(first + second + index) / index for index in range(1, first - second + 1)])
    values[first] = np.sqrt(binomial) * np.cos(0.5 * beta)**(first + second) * (-np.sin(0.5 * beta))**(first - second)
    below, x, start = np.zeros(len(beta)), np.cos(beta), first
    if first == 0: values[1], below, start = x, values[0], 1
    for ell in range(start, ellmax):
        previous = (ell + 1.) * np.sqrt((ell**2 - first**2) * (ell**2 - second**2)) * below
        below = values[ell]
        values[ell + 1] = ((2. * ell + 1.) * (ell * (ell + 1.) * x - first * second) * below - previous) / (ell * np.sqrt(((ell + 1.)**2 - first**2) * ((ell + 1.)**2 - second**2)))
    return values


class LensedSpectra:
    """Function that returns the lensed spectra of the CMB, from their correlation functions on the sphere (Challinor & Lewis 2005).

    They are calculated at second order in the anisotropic part of the correlation of deflections. Only the difference with the spectra before lensing goes
    through correlation functions, for angles smaller than ``largest_angle``. Double precision is needed: at multipoles of 7000, rounding errors of single precision
    on the correlation functions, dominated by large scales, are 1% of the lensed spectra.

    In sums over multipoles, everything but the Wigner functions varies slowly: it is a spline through its values at a few multipoles, and the sums of the
    Wigner functions multiplied by this spline are calculated once.

    Parameters
    ----------
    ellmax : int
        Largest multipole of the lensed spectra.
    multipoles : MultipoleGrid
        Multipoles of the spectra before lensing.
    largest_angle : float, optional
        The lensed spectrum of B modes is only accurate for multipoles much larger than pi / largest_angle.
    size : int, optional
        Number of nodes of the quadrature over the sphere, of which only those at small angles are used.
    """
    # Orders of the Wigner functions d_{first, second} in the correlation functions
    PAIRS = [(0, 0), (1, 1), (1, -1), (2, 2), (2, -2), (2, 0), (3, 1), (3, -1), (3, -3), (4, 0), (4, -2), (4, -4)]

    def __init__(self, ellmax, multipoles, largest_angle=np.pi / 32., size=None):
        self.ellmax, self.nodes, ell = ellmax, multipoles.nodes, multipoles.ell
        size = size or (ellmax + ell[-1]) // 2 + 1500
        beta, weights = gauss_legendre(size, int(size * largest_angle / np.pi))
        # with a smooth cut at the largest angle
        self.weights = 2. * np.pi * weights * np.cos(0.5 * np.pi * np.clip(5. * (beta / largest_angle - 0.8), 0., 1.))**2
        # the spline goes through ell (ell + 1) C_ell, multiplied by functions of ell
        spline = multipoles.matrix.T * (2. * ell + 1.) / (4. * np.pi * ell * (ell + 1.))
        self.total = spline.sum(axis=-1)
        self.sums, self.wigner = {}, {}  # by pair of orders: sums over multipoles, from the nodes of the spline to angles, and functions, for the way back from angles to multipoles
        for pair in self.PAIRS:
            wigner = wigner_d(*pair, beta, ell[-1])[2:]
            self.sums[pair] = jnp.asarray(spline @ wigner)
            if pair in [(0, 0), (2, 0), (2, 2), (2, -2)]: self.wigner[pair] = jnp.asarray(wigner[:ellmax - 1])

    def __call__(self, unlensed, potential):
        """Lensed spectra 'tt', 'ee', 'te' and 'bb' for multipoles from 2 to ellmax, given the spectra before lensing 'tt', 'ee', 'te', and that of the lensing potential 'pp', from 2 too."""
        sums, half = self.sums, 0.5 * self.nodes * (self.nodes + 1.)
        density = {name: 2. * half * cl[self.nodes - 2] for name, cl in (unlensed | potential).items()}
        # variance of the difference of deflections between two directions, and its anisotropic part
        deflection = 2. * half * density['pp']
        isotropic, anisotropic = self.total @ deflection - deflection @ sums[1, 1], deflection @ sums[1, -1]
        change = jnp.expm1(-half[:, None] * isotropic)

        def correlation(name, *orders):
            """Lensed correlation function minus the one before lensing. Each order in the anisotropic part is a dictionary of the coefficients of the Wigner functions."""
            result = 0
            for order, coefficients in enumerate(orders):
                wigner = sum(coefficient * sums[pair] for pair, coefficient in coefficients.items())
                damping = change if order == 0 else 1. + change
                result += anisotropic**order * ((density[name] * half**order) @ (damping * wigner))
            return result

        def multipoles(correlation, pair): return self.wigner[pair] @ (self.weights * correlation)

        temperature = multipoles(correlation('tt', {(0, 0): 1.}, {(1, -1): 1.}, {(0, 0): 0.25, (2, -2): 0.25}), (0, 0))
        cross = multipoles(correlation('te', {(2, 0): 1.}, {(1, 1): 0.5, (3, -1): 0.5}, {(2, 0): 0.375, (4, -2): 0.125}), (2, 0))
        # sum and difference of E and B modes
        plus = multipoles(correlation('ee', {(2, 2): 1.}, {(3, 1): 1.}, {(2, 2): 0.25, (4, 0): 0.25}), (2, 2))
        minus = multipoles(correlation('ee', {(2, -2): 1.}, {(1, -1): 0.5, (3, -3): 0.5}, {(2, -2): 0.25, (0, 0): 0.125, (4, -4): 0.125}), (2, -2))
        changes = {'tt': temperature, 'ee': 0.5 * (plus + minus), 'te': cross}
        return {name: unlensed[name][:self.ellmax - 1] + values for name, values in changes.items()} | {'bb': 0.5 * (plus - minus)}
