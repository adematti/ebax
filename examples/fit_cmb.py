"""Fit cosmological parameters to simulated spectra of the CMB, with the derivatives of ebax.

    python examples/fit_cmb.py --output fit_cmb.png

The data are the lensed spectra TT, TE and EE of 40% of the sky, with the noise and the resolution of a ground-based telescope. The likelihood is exact for a Gaussian CMB on a fraction of the sky.
"""
import argparse

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt

from ebax import EbaxEngine

sky_fraction, noise, resolution = 0.4, 10., 1.4  # noise of the temperature in micro-kelvin arcmin, sqrt(2) larger for polarization, and width of the beam in arcmin
truth = {'h': 0.6736, 'omega_cdm': 0.12, 'omega_b': 0.02237, 'n_s': 0.9649, 'log_A': 3.044, 'tau_reio': 0.0544}  # log_A is ln(10^10 A_s)
prior = {'tau_reio': 0.006}  # width of the Gaussian prior, from the largest scales


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ellmin', type=int, default=30, help='smallest multipole')
    parser.add_argument('--ellmax', type=int, default=2500, help='largest multipole')
    parser.add_argument('--output', default='fit_cmb.png', help='figure')
    parser.add_argument('--seed', type=int, default=42, help='seed of the data, and of the starting point')
    args = parser.parse_args()

    engine, names, ell = EbaxEngine(model='base', ellmax=args.ellmax), list(truth), np.arange(args.ellmin, args.ellmax + 1)
    center, arcmin = np.array(list(truth.values())), np.pi / (180. * 60.)
    noise_cl = (noise * arcmin / (1e6 * engine.params['T_cmb']))**2 * np.exp(ell * (ell + 1.) * (resolution * arcmin)**2 / (8. * np.log(2.)))

    def covariance_cl(values):
        """Covariance matrix of the multipoles of temperature and polarization, signal and noise, of shape (len(ell), 2, 2)."""
        params = dict(zip(names, values))
        params['A_s'] = 1e-10 * jnp.exp(params.pop('log_A'))
        lensed_cl = engine(params).harmonic.lensed_cl
        tt, ee, te = (lensed_cl[name][ell] for name in ['tt', 'ee', 'te'])
        return jnp.stack([jnp.stack([tt + noise_cl, te], axis=-1), jnp.stack([te, ee + 2. * noise_cl], axis=-1)], axis=-1)

    # Simulated data: the average over independent multipoles, m = -l to l, of products of Gaussian variables (Bartlett decomposition)
    rng = np.random.default_rng(args.seed)
    nmodes, expected = sky_fraction * (2. * ell + 1.), np.asarray(jax.jit(covariance_cl)(center))
    triangle = np.zeros((len(ell), 2, 2))
    triangle[:, 0, 0], triangle[:, 1, 0], triangle[:, 1, 1] = np.sqrt(rng.chisquare(nmodes)), rng.standard_normal(len(ell)), np.sqrt(rng.chisquare(nmodes - 1.))
    triangle = np.linalg.cholesky(expected) @ triangle
    data = triangle @ np.swapaxes(triangle, 1, 2) / nmodes[:, None, None]

    def minus_log_posterior(values):
        """It is 0 for spectra equal to the data and parameters at the center of the prior."""
        ratio = jnp.linalg.solve(covariance_cl(values), data)
        determinant = ratio[:, 0, 0] * ratio[:, 1, 1] - ratio[:, 0, 1] * ratio[:, 1, 0]
        from_prior = sum(((values[names.index(name)] - truth[name]) / width)**2 for name, width in prior.items())
        return 0.5 * jnp.sum(nmodes * (jnp.trace(ratio, axis1=1, axis2=2) - jnp.log(determinant) - 2.)) + 0.5 * from_prior

    # Fisher matrix, for the errors: derivatives of all spectra with respect to a few parameters, in forward mode
    derivatives = np.moveaxis(jax.jit(jax.jacfwd(covariance_cl))(center), -1, 0)
    relative = np.linalg.solve(expected, derivatives)
    fisher = 0.5 * np.einsum('l,ilab,jlba->ij', nmodes, relative, relative)
    for name, width in prior.items(): fisher[names.index(name), names.index(name)] += 1. / width**2
    covariance = np.linalg.inv(fisher)

    # Best fit, with gradients in reverse mode and Newton's method: the Fisher matrix is close to the matrix of second derivatives
    objective, best = jax.jit(jax.value_and_grad(minus_log_posterior)), center + 3. * np.linalg.cholesky(covariance) @ rng.standard_normal(len(names))
    for iteration in range(10):
        value, gradient = objective(best)
        step = -covariance @ gradient
        distance = np.sqrt(step @ fisher @ step)
        print(f'iteration {iteration}: -2 ln(posterior) = {2. * value:.1f}, about {distance:.3f} sigma from the best fit')
        if distance < 0.01: break
        best = best + step

    print(f'{3 * len(ell)} spectra and {len(names)} parameters')
    for name, value, width in zip(names, best, np.sqrt(np.diag(covariance))): print(f'{name:10s} {value:8.5f} +- {width:.5f}, truth {truth[name]:.5f}')

    # Averages of 30 multipoles, without the noise
    fit, size = np.asarray(jax.jit(covariance_cl)(best)), 30
    edges = np.arange(0, len(ell) - size + 1, size)
    factor = ell * (ell + 1.) / (2. * np.pi) * (1e6 * engine.params['T_cmb'])**2
    fig, axes = plt.subplots(2, 3, figsize=(13, 5), sharex=True, height_ratios=[3, 2], layout='constrained')
    for (ax, ax_residual), (title, first, second, bias) in zip(axes.T, [('TT', 0, 0, noise_cl), ('TE', 0, 1, 0.), ('EE', 1, 1, 2. * noise_cl)]):
        error = np.sqrt((fit[:, first, first] * fit[:, second, second] + fit[:, first, second]**2) / nmodes)
        weights, residual = 1. / error**2, data[:, first, second] - fit[:, first, second]
        binned_ell, binned_residual, binned_factor = (np.add.reduceat(weights * values, edges) / np.add.reduceat(weights, edges) for values in [ell, residual, factor])
        binned_error = 1. / np.sqrt(np.add.reduceat(weights, edges))
        model = factor * (fit[:, first, second] - bias)
        ax.plot(ell, model, color='#D55E00', label='best fit')
        style = {'color': '#000000', 'marker': 'o', 'markersize': 2.5, 'linestyle': 'none', 'linewidth': 1.}
        ax.errorbar(binned_ell, np.interp(binned_ell, ell, model) + binned_factor * binned_residual, binned_factor * binned_error, label='simulated data', **style)
        ax_residual.errorbar(binned_ell, binned_residual / binned_error, 1., **style)
        ax_residual.axhline(0., color='#D55E00')
        ax.set(title=title, ylabel=r'$\ell (\ell + 1) C_\ell / 2 \pi$ [$\mu$K$^2$]')
        ax_residual.set(xlabel=r'$\ell$', ylabel=r'residual / $\sigma$', ylim=(-4., 4.))
    axes[0, 0].legend(frameon=False)
    for ax in axes.flat: ax.grid(alpha=0.3)
    fig.savefig(args.output, dpi=150)
