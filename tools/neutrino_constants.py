"""Compute the constants of massive neutrinos that are written in include/ebax/columns.h: momentum bins, and damping of the last multipoles.

python tools/neutrino_constants.py [number of bins] [largest multipole]
"""
import sys

import numpy as np
from scipy.optimize import least_squares


def momentum_bins(size):
    """Gauss quadrature with the weight q^3 (-df0 / dq), f0 = 1 / (exp(q) + 1), and weights of each node in the density without mass."""
    fine, weights = np.polynomial.legendre.leggauss(1000)
    fine, weights = 40. * (fine + 1.), 40. * weights
    measure = weights * fine**3 * np.exp(-fine) / (1. + np.exp(-fine))**2
    polynomials, diagonal, beside = [np.zeros_like(fine), np.ones_like(fine) / np.sqrt(measure.sum())], [], [0.]
    for _ in range(size):
        diagonal.append(np.sum(measure * fine * polynomials[-1]**2))
        following = (fine - diagonal[-1]) * polynomials[-1] - beside[-1] * polynomials[-2]
        beside.append(np.sqrt(np.sum(measure * following**2)))
        polynomials.append(following / beside[-1])
    nodes, vectors = np.linalg.eigh(np.diag(diagonal) + np.diag(beside[1:-1], 1) + np.diag(beside[1:-1], -1))
    weights = vectors[0]**2 * nodes
    return nodes, weights / weights.sum()


def response(damping, omega):
    """Multipoles 0 and 1 of free-streaming particles, for sources of the multipoles 0 and 2 that oscillate at a frequency omega relative to k v."""
    l = np.arange(len(damping))
    matrix = np.diag((l / (2. * l + 1.))[1:], -1) - np.diag(((l + 1.) / (2. * l + 1.))[:-1], 1) - np.diag(damping)
    sources = np.zeros((len(l), 2))
    sources[0, 0] = sources[2, 1] = 1.
    return np.array([np.linalg.solve(-1j * frequency * np.eye(len(l)) - matrix, sources)[:2] for frequency in omega])


def absorbing_damping(lmax):
    """Damping of each multipole for which the response is the closest to that of an infinite hierarchy."""
    omega = np.concatenate([np.linspace(0., 0.9, 46), np.linspace(0.92, 1.4, 25)]) + 1e-3j
    weight = 1. / (1. + (omega.real / 0.5)**4)  # potentials that vary slowly matter most
    l = np.arange(601)
    infinite = response(np.where(l > 200, 0.3 * ((l - 200.) / 400.)**2, 0.), omega)
    full = lambda roots: np.concatenate([np.zeros(3), roots**2])  # the first multipoles, which gravity sees or sources, are not damped

    def residual(roots):
        error = (response(full(roots), omega) - infinite) * weight[:, None, None]
        return np.concatenate([error.real.ravel(), error.imag.ravel()])

    rng, l = np.random.default_rng(0), np.arange(3, lmax + 1)
    starts = [np.sqrt(rng.uniform(0.2, 1.5) * (l / lmax)**rng.uniform(1., 5.)) + 1e-2 for _ in range(6)]
    return full(min((least_squares(residual, start, max_nfev=80) for start in starts), key=lambda fit: fit.cost).x)


if __name__ == '__main__':
    nbins, lmax = (int(argument) for argument in (sys.argv[1:] + ['3', '12'][len(sys.argv) - 1:]))
    nodes, weights = momentum_bins(nbins)
    print('nodes', [float(node) for node in nodes])
    print('weights', [float(weight) for weight in weights])
    print('damping', [round(float(value), 4) for value in absorbing_damping(lmax)])
