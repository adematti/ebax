"""Interpolation in time, wavenumber and multipole."""
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import make_interp_spline


def interpolate(x, nodes, values):
    """Linear interpolation, like ``jnp.interp`` for increasing nodes, with a search that compiles to a single operation on a GPU."""
    nodes, values = jnp.asarray(nodes), jnp.asarray(values)  # NumPy arrays cannot be indexed by traced integers
    index = jnp.clip(jnp.searchsorted(nodes, x, side='right', method='scan_unrolled'), 1, len(nodes) - 1)
    fraction = jnp.clip((x - nodes[index - 1]) / (nodes[index] - nodes[index - 1]), 0., 1.)
    return values[index - 1] + fraction * (values[index] - values[index - 1])


def extrapolate(x, nodes, values):
    """Continue functions beyond the last node, linearly in ln(x). The last axis of ``values`` is that of the nodes, and that of x in the result; other axes are broadcast."""
    other = np.searchsorted(nodes, nodes[-1] / 1.5)  # the slope is that between this node and the last one
    slope = (values[..., -1:] - values[..., other:other + 1]) / np.log(nodes[-1] / nodes[other])
    return values[..., -1:] + slope * jnp.log(x / nodes[-1])


def matmul(first, second):
    """Matrix product in the precision of its terms: by default, those in single precision only have 10 bits of precision on some GPUs (TF32)."""
    return jnp.matmul(first, second, precision='float32' if first.dtype == jnp.float32 else None)


class PiecewiseChebyshev:
    """Interpolation by one polynomial in each interval, through its Chebyshev nodes, that include both ends.

    Parameters
    ----------
    edges : array
        Ends of the intervals, in increasing order.
    sizes : list of int
        Number of nodes in each interval.
    logarithmic : list of bool
        For each interval, whether polynomials are functions of the logarithm of the variable.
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

    def _barycentric_terms(self, x, interval):
        """Whether an interval contains x, its nodes as a slice, and the terms of the barycentric formula, of shape (*shape of x, number of nodes).

        The interpolated function is the sum of its values at the nodes multiplied by these terms, divided by the sum of the terms.
        """
        start, size = sum(self.sizes[:interval]) - interval, self.sizes[interval]
        selection = slice(start, start + size)
        nodes = self.nodes[selection]
        inside = x <= self.edges[interval + 1] if interval == 0 else (x > self.edges[interval]) & (x <= self.edges[interval + 1])
        closest = jnp.clip(x, nodes[0], nodes[-1])[..., None]  # far from the nodes, the sum of the terms could be 0
        distance = jnp.log(closest / nodes) if self.logarithmic[interval] else (closest - nodes) / nodes[-1]
        signs = np.where(np.arange(size) % 2 == 0, 1., -1.)
        signs[[0, -1]] *= 0.5
        return inside, selection, signs / jnp.where(jnp.abs(distance) < 1e-15, 1e-15, distance)

    def __call__(self, x, values):
        """Interpolate functions at x, from their values at the nodes, the last axis of ``values``; the other axes are broadcast with those of x.

        Beyond the ends, x is replaced with the closest one.
        """
        x = jnp.clip(x, self.edges[0], self.edges[-1])
        intervals = [self._barycentric_terms(x, interval) for interval in range(len(self.sizes))]
        return sum(jnp.where(inside, jnp.sum(terms * values[..., selection], axis=-1) / jnp.sum(terms, axis=-1), 0.) for inside, selection, terms in intervals)

    def matrices(self, x, expected=None, reach=1.4):
        """Matrices to interpolate many functions at the same x, for :meth:`product`.

        Parameters
        ----------
        x : array
            Where to interpolate.
        expected : array, optional
            Approximate values of x, in increasing order, for smaller matrices.
        reach : float, optional
            Largest ratio between x and ``expected``, or its inverse, beyond which interpolated functions are not a number.

        Returns
        -------
        matrices : list
            For each interval, a tuple (rows, nodes, weights): the matrix ``weights`` gives the functions at ``x[rows]`` from their values at ``self.nodes[nodes]``.
        """
        if expected is not None: x = jnp.where((x > expected * reach) | (x < expected / reach), jnp.nan, x)
        x, matrices = jnp.clip(x, self.edges[0], self.edges[-1]), []
        last_interval = len(self.sizes) - 1
        for interval in range(len(self.sizes)):
            rows = slice(0, len(x))
            if expected is not None:  # only those that can be in this interval
                first, last = np.searchsorted(expected, self.edges[interval] / reach), np.searchsorted(expected, self.edges[interval + 1] * reach)
                rows = slice(0 if interval == 0 else int(first), len(x) if interval == last_interval else int(last))
            if rows.stop <= rows.start: continue
            inside, nodes, terms = self._barycentric_terms(x[rows], interval)
            weights = jnp.where(inside[:, None] | jnp.isnan(x[rows])[:, None], terms / jnp.sum(terms, axis=-1, keepdims=True), 0.)
            matrices.append((rows, nodes, weights))
        return matrices

    def product(self, matrices, values):
        """Interpolate the columns of ``values``, of shape (number of nodes, number of functions), with matrices from :meth:`matrices`, in the precision of ``values``."""
        size = max((rows.stop for rows, *_ in matrices), default=0)
        result = jnp.zeros((size, values.shape[1]), dtype=values.dtype)
        for rows, nodes, weights in matrices: result = result.at[rows].add(matmul(weights.astype(values.dtype), values[nodes]))
        return result


class MultipoleGrid:
    """Multipoles where spectra are calculated, and their interpolation to all multipoles from 2 to ``last``: a spline of degree 7.

    Parameters
    ----------
    last : int
        Largest multipole.
    spacing : float, optional
        Between nodes, at large multipoles.
    growth : float, optional
        At small multipoles, spacing relative to the multipole.
    among : array, optional
        Multipoles among which the nodes are chosen, all by default.
    """
    def __init__(self, last, spacing=40., growth=0.1, among=None):
        def index(ell): return ell / spacing + np.log(ell) / growth  # its derivative is the inverse of the spacing

        among = np.arange(2, last + 1, dtype='i4') if among is None else among
        targets = np.linspace(index(2.), index(last), int(np.ceil(index(last) - index(2.))) + 1)
        self.nodes = np.unique(among[np.argmin(np.abs(index(among) - targets[:, None]), axis=1)])
        self.ell = np.arange(2, last + 1)
        self.matrix = make_interp_spline(index(self.nodes), np.eye(len(self.nodes)), k=7)(index(self.ell))

    def __call__(self, spectrum, power=1):
        """Spectrum at all multipoles, from its values at the nodes. The interpolated function is (ell (ell + 1))^power times the spectrum."""
        # sums of positive and negative weights: in double precision
        return self.matrix @ (spectrum * (self.nodes * (self.nodes + 1.))**power) / (self.ell * (self.ell + 1.))**power
