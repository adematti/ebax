"""Add models to ebax, without any compilation: a dark energy, and a theory of gravity.

    python examples/new_model.py --output new_model.png

The figure shows the effect of each on the matter power spectrum.
"""
import argparse

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt

from ebax import MODELS, EbaxEngine, gravity
from ebax.grid import LNA
from ebax.models import Model


def density_cubic(params, lna):
    """Density of dark energy, relative to today, for the equation of state w = -1 + w_cubic a^3."""
    return jnp.exp(params['w_cubic'] * (1. - jnp.exp(3. * lna)))


def power_law_gravity(params, background):
    """Gravity that is stronger by mu_today a^mu_exponent than general relativity, on scales smaller than a comoving length, in Mpc. Light is deflected as in general relativity."""
    excess = params['mu_today'] * np.exp(params['mu_exponent'] * LNA)
    # the strength is 1 + excess at large k, and 1 at small k
    return gravity.scalar_tensor(background, 1. + excess, mu_transition=-excess, length2=params['mu_length']**2)


# A model is a compiled solver, default values of its parameters, and a function: a density for dark energy, or strengths of gravity
MODELS['cubic'] = Model('base', MODELS['base'].params | {'w_cubic': 0.}, dark_energy=density_cubic)
MODELS['power_law'] = Model('modified', MODELS['base'].params | {'mu_today': 0., 'mu_exponent': 1., 'mu_length': 50.}, power_law_gravity)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', default='new_model.png', help='figure')
    args = parser.parse_args()

    k, z = np.geomspace(1e-3, 2., 100), [0., 1.]
    models = {r'$w = -1 + 0.3 \, a^3$': ('cubic', {'w_cubic': 0.3}), r'$\mu = 1 + 0.2 \, a$ below 50 Mpc': ('power_law', {'mu_today': 0.2})}

    fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
    for color, (label, (model, params)) in zip(['#0072B2', '#D55E00'], models.items()):
        engine = EbaxEngine(k=k, model=model)
        solution = engine(params)
        # without the parameter, this is the cosmological constant or general relativity
        ratio = solution.fourier.pk_kz(z=z) / engine({}).fourier.pk_kz(z=z)
        print(f'{label}: P(k) at k = {k[-1]:.0f} /Mpc is multiplied by {ratio[-1, 0]:.3f} at z = {z[0]:.0f}, and {ratio[-1, 1]:.3f} at z = {z[1]:.0f}; '
              f"violation of the domain of validity: {solution.background.diagnostics.get('violation', 0.):.2f}")
        for iz, linestyle in enumerate(['-', '--']): ax.semilogx(k, ratio[:, iz], color=color, linestyle=linestyle, label=f'{label}, z = {z[iz]:.0f}')
    ax.set(xlabel='$k$ [1/Mpc]', ylabel=r'$P(k) / P_{\Lambda\mathrm{CDM}}(k)$')
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1., 0.22))
    fig.savefig(args.output, dpi=150)
