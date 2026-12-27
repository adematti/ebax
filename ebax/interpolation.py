"""Interpolation in wavenumber and multipole, as matrices."""
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import make_interp_spline


def extrapolate(x, nodes, values):
    """Continue functions beyond the last node, linearly in ln(x). The last axis of ``values`` is that of the nodes, and x has the other axes."""
    other = np.searchsorted(nodes, nodes[-1] / 1.5)
    slope = (values[..., -1] - values[..., other]) / np.log(nodes[-1] / nodes[other])
    return values[..., -1] + slope * jnp.log(x / nodes[-1])


class PiecewiseChebyshev:
    """Interpolation by one polynomial in each interval, through its Chebyshev nodes, that include both ends.

    Parameters
    ----------
    edges : ends of the intervals, in increasing order.
    sizes : number of nodes in each interval.
    logarithmic : for each interval, whether polynomials are functions of the logarithm of the variable.
    """
    def __init__(self, edges, sizes, logarithmic):
        self.edges, self.sizes, self.logarithmic = np.asarray(edges, dtype='f8'), tuple(sizes), tuple(logarithmic)
        nodes = []
        for low, high, size, logarithm in zip(self.edges[:-1], self.edges[1:], self.sizes, self.logarithmic):
            position = 0.5 * (1. - np.cos(np.pi * np.arange(size) / (size - 1)))
            interval = low * (high / low)**position if logarithm else low + (high - low) * position
            interval[0], interval[-1] = low, high
            nodes.append(interval if not nodes else interval[1:])  # intervals share their ends
        self.nodes = np.concatenate(nodes)

    def _terms(self, x):
        """For each interval: whether it contains x, its nodes as a slice, and the terms of the barycentric formula, of shape (*shape of x, number of nodes).

        The interpolated function is the sum of its values at the nodes multiplied by these terms, divided by the sum of the terms.
        """
        start = 0
        for interval, (size, logarithm) in enumerate(zip(self.sizes, self.logarithmic)):
            selection = slice(start, start + size)
            nodes = self.nodes[selection]
            inside = x <= self.edges[interval + 1] if interval == 0 else (x > self.edges[interval]) & (x <= self.edges[interval + 1])
            closest = jnp.clip(x, nodes[0], nodes[-1])[..., None]  # far from the nodes, the sum of the terms could be 0
            distance = jnp.log(closest / nodes) if logarithm else (closest - nodes) / nodes[-1]
            signs = np.where(np.arange(size) % 2 == 0, 1., -1.)
            signs[[0, -1]] *= 0.5
            yield inside, selection, signs / jnp.where(jnp.abs(distance) < 1e-15, 1e-15, distance)
            start += size - 1

    def __call__(self, x, values):
        """Interpolate functions at x, from their values at the nodes, the last axis of ``values``; the other axes are broadcast with those of x.

        Beyond the ends, x is replaced with the closest one.
        """
        x = jnp.clip(x, self.edges[0], self.edges[-1])
        return sum(jnp.where(inside, jnp.sum(terms * values[..., selection], axis=-1) / jnp.sum(terms, axis=-1), 0.) for inside, selection, terms in self._terms(x))

    def matrix(self, x):
        """Weights of the nodes, of shape (*shape of x, number of nodes), to interpolate many functions at the same x."""
        x = jnp.clip(x, self.edges[0], self.edges[-1])
        result = jnp.zeros((*x.shape, len(self.nodes)))
        for inside, selection, terms in self._terms(x):
            result = result.at[..., selection].add(jnp.where(inside[..., None], terms / jnp.sum(terms, axis=-1, keepdims=True), 0.))
        return result


class MultipoleGrid:
    """Multipoles where spectra are calculated, and their interpolation to all multipoles from 2 to ``last``: a spline of degree 7.

    Parameters
    ----------
    spacing : between nodes, at large multipoles.
    growth : at small multipoles, spacing relative to the multipole.
    """
    def __init__(self, last, spacing=40., growth=0.1):
        def index(ell): return ell / spacing + np.log(ell) / growth  # its derivative is the inverse of the spacing

        fine = np.linspace(2., last, 200000)
        count = int(np.ceil(index(last) - index(2.)))
        targets = np.linspace(index(2.), index(last), count + 1)
        self.nodes = np.unique(np.rint(np.interp(targets, index(fine), fine)).astype('i4'))
        self.ell = np.arange(2, last + 1)
        self.matrix = make_interp_spline(index(self.nodes), np.eye(len(self.nodes)), k=7)(index(self.ell))

    def __call__(self, spectrum, power=1):
        """Spectrum at all multipoles, from its values at the nodes. The interpolated function is (ell (ell + 1))^power times the spectrum."""
        # sums of positive and negative weights: in double precision
        return self.matrix @ (spectrum * (self.nodes * (self.nodes + 1.))**power) / (self.ell * (self.ell + 1.))**power
