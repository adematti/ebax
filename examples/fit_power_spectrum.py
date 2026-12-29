"""Fit cosmological parameters to a simulated power spectrum, with the gradients of ebax.

    python examples/fit_power_spectrum.py --output fit_power_spectrum.png

The data are the linear matter power spectrum at z = 0.5, with the noise of cosmic variance in a volume of (2 Gpc/h)^3, and the angular size of the sound horizon in the CMB. The latter measures h:
the power spectrum in Mpc^3 only depends on it through the growth, as on the amplitude A_s. The best fit is found by scipy, with derivatives of all data from ebax.
"""
import argparse

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt
from scipy import optimize

from ebax import EbaxEngine

z, volume, step = 0.5, (2000. / 0.6736)**3, 0.004  # volume in Mpc^3, width of the bins of k in 1/Mpc
truth = {'h': 0.6736, 'omega_cdm': 0.12, 'omega_b': 0.02237, 'n_s': 0.9649, 'log_A': 3.044}  # log_A is ln(10^10 A_s)
scales = {'h': 0.01, 'omega_cdm': 0.003, 'omega_b': 0.0004, 'n_s': 0.02, 'log_A': 0.05}  # typical errors, such that all variables of the fit are of order 1
prior = {'omega_b': 0.0004}  # width of the Gaussian prior, from nucleosynthesis
theta_star_precision = 3e-4  # relative error on the angular size of the sound horizon


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', default='fit_power_spectrum.png', help='figure')
    parser.add_argument('--seed', type=int, default=42, help='seed of the noise, and of the starting point')
    args = parser.parse_args()

    k = np.arange(0.01, 0.15, step)
    engine, names = EbaxEngine(k=k, model='base'), list(truth)

    @jax.jit
    def predict(variables):
        """Power spectrum, and angular size of the sound horizon, for parameters truth + scales * variables."""
        params = {name: truth[name] + scales[name] * variable for name, variable in zip(names, variables)}
        params['A_s'] = 1e-10 * jnp.exp(params.pop('log_A'))
        solution = engine(params)
        return solution.fourier.pk_kz(z=z), solution.thermodynamics.theta_star

    # Simulated data: the number of independent modes in a bin is volume k^2 step / (4 pi^2)
    rng = np.random.default_rng(args.seed)
    expected, theta_star = (np.asarray(array) for array in predict(jnp.zeros(len(names))))
    error = expected / np.sqrt(volume * k**2 * step / (4. * np.pi**2))
    data, theta_star_data = expected + error * rng.standard_normal(len(k)), theta_star * (1. + theta_star_precision * rng.standard_normal())

    @jax.jit
    def residuals(variables):
        """Differences relative to the errors, for the data and the prior: half the sum of their squares is minus the logarithm of the posterior."""
        pk, theta_star = predict(variables)
        from_prior = [variables[names.index(name)] * scales[name] / width for name, width in prior.items()]
        return jnp.concatenate([(pk - data) / error, jnp.stack([(theta_star / theta_star_data - 1.) / theta_star_precision, *from_prior])])

    # Best fit. The derivatives of all residuals are a batch of gradients.
    result = optimize.least_squares(residuals, 2. * rng.standard_normal(len(names)), jac=jax.jit(jax.jacrev(residuals)), ftol=1e-6)
    covariance = np.linalg.inv(result.jac.T @ result.jac)

    print(f'chi2 = {2. * result.cost:.1f} for {len(k) + 1} data and {len(names)} parameters, after {result.nfev} calls')
    for name, variable, width in zip(names, result.x, np.sqrt(np.diag(covariance))):
        print(f'{name:10s} {truth[name] + scales[name] * variable:8.5f} +- {scales[name] * width:.5f}, truth {truth[name]:.5f}')

    fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
    ax.errorbar(k, data / expected, error / expected, color='#000000', marker='o', markersize=4, linestyle='none', label='simulated data')
    ax.plot(k, predict(result.x)[0] / expected, color='#D55E00', label='best fit')
    ax.set(xlabel='$k$ [1/Mpc]', ylabel=r'$P(k) / P_{\mathrm{truth}}(k)$')
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.savefig(args.output, dpi=150)
