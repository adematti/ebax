"""Compute the constants of photons that are written in include/ebax/content.h: damping of the multipoles, and coupling of the last one to the previous one.

python tools/photon_cut.py [largest multipole] [first damped multipole]

A hierarchy that ends abruptly reflects what flows to its last multipoles, and this comes back to the first ones after a delay of about twice the largest multipole,
in units of 1 / k. It is a few percent of the polarization of the CMB before lensing at multipoles of 6000. Constants are such that the response of the multipoles 0
to 2 to impulses in these multipoles is the closest to that of an infinite hierarchy, mostly at the delays that matter during decoupling.
"""
import sys

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

STEP, COUNT, DELAY = 0.5, 160, 5.


def streaming(lmax):
    """Matrix of the free streaming of the multipoles 0 to lmax."""
    l = np.arange(lmax + 1)
    return np.diag((l / (2. * l + 1.))[1:], -1) - np.diag(((l + 1.) / (2. * l + 1.))[:-1], 1)


def response(matrix):
    """Multipoles 0 to 2 as functions of time, for impulses in each of them."""
    propagator, state, values = expm(STEP * matrix), np.eye(len(matrix), 3), []
    for _ in range(COUNT):
        state = propagator @ state
        values.append(state[:3])
    return np.array(values)


def photon_cut(lmax, first):
    """Damping of the multipoles from ``first`` to ``lmax``, and coupling of the last one."""
    infinite, weight = response(streaming(140)), np.exp(-0.5 * STEP * np.arange(1, COUNT + 1) / DELAY)[:, None, None]
    l = np.arange(first, lmax + 1)

    def residual(parameters):
        matrix = streaming(lmax)
        matrix[l, l] -= parameters[:-1]**2
        matrix[-1, -2] = parameters[-1]
        return ((response(matrix) - infinite) * weight).ravel()

    starts = [np.append(np.sqrt(scale) * (l - first + 1.) / len(l), coupling) for scale in [0.3, 1.] for coupling in [lmax / (2. * lmax + 1.), 0.9]]
    best = min((least_squares(residual, start, max_nfev=60) for start in starts), key=lambda fit: fit.cost).x
    return best[:-1]**2, best[-1]


if __name__ == '__main__':
    lmax, first = (int(argument) for argument in (sys.argv[1:] + ['12', '7'][len(sys.argv) - 1:]))
    damping, coupling = photon_cut(lmax, first)
    print('damping', [0.] * first + [round(float(value), 5) for value in damping], 'coupling', round(float(coupling), 5))
