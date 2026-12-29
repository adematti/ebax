"""Density contrast of each species: growth with time at a few scales, and power spectra today.

    python examples/species.py --output species.png

Cold dark matter grows during radiation domination, while baryons oscillate with photons, until they decouple and fall in the potential wells of cold dark matter. Massive neutrinos follow both
on large scales only, as they are too fast to stay in small structures.
"""
import argparse

import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
from matplotlib import pyplot as plt

from ebax import EbaxEngine

labels = {'delta_cdm': 'cold dark matter', 'delta_b': 'baryons', 'delta_ncdm': 'massive neutrinos', 'delta_m': 'all matter'}
colors = dict(zip(labels, ['#0072B2', '#D55E00', '#009E73', '#000000']))


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--m-ncdm', type=float, default=0.3, help='mass of neutrinos, in eV')
    parser.add_argument('--output', default='species.png', help='figure')
    args = parser.parse_args()

    scales = np.array([0.01, 0.1, 1.])  # wavenumbers in 1/Mpc
    k = np.unique(np.append(np.geomspace(1e-4, 5., 200), scales))
    solution = jax.jit(EbaxEngine(k=k, model='base'))({'m_ncdm': args.m_ncdm})

    # Density contrasts for a unit curvature perturbation, in the synchronous gauge: arrays of shape (len(k), len(z))
    z = np.geomspace(1., 1e5, 1000) - 1.
    transfer = solution.fourier.transfer_functions(z=z)
    # Photons are only followed until they stream freely. What is known is the source of the CMB: their temperature with the gravitational potential, Theta_0 + psi in the Newtonian gauge.
    photons = solution.perturbations.at(-np.log1p(z), ['monopole'])['monopole'].T

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    for ax, scale in zip(axes.flat, scales):
        ik = np.argmin(np.abs(k - scale))
        for name, label in labels.items():
            if name != 'delta_m': ax.loglog(1. + z, np.abs(transfer[name][ik]), color=colors[name], label=label)
        visible = photons[ik] != 0.
        ax.loglog(1. + z[visible], np.abs(photons[ik][visible]), color='#999999', linewidth=1., label=r'photons, $\Theta_0 + \psi$')
        ax.axvline(1. + solution.thermodynamics.z_drag, color='#999999', linestyle=':')
        ax.set(xlim=(1e5, 1.), ylim=(1e-2, None), xlabel='$1 + z$', ylabel=r'$|\delta|$ for a unit curvature perturbation', title=f'$k = {scale:g}$ / Mpc')
        contrasts = [f"{label} {transfer[name][ik, 0] / transfer['delta_cdm'][ik, 0]:.3f}" for name, label in labels.items()]
        print(f'k = {scale:g} / Mpc, contrasts today relative to cold dark matter: ' + ', '.join(contrasts))
    axes[0, 0].legend(frameon=False)

    for name, label in labels.items(): axes[1, 1].loglog(k, solution.fourier.pk_kz(z=0., of=name), color=colors[name], linestyle='--' if name == 'delta_m' else '-', label=label)
    axes[1, 1].set(xlabel='$k$ [1/Mpc]', ylabel='$P(k)$ [Mpc$^3$]', title='$z = 0$')
    axes[1, 1].legend(frameon=False)
    for ax in axes.flat: ax.grid(alpha=0.3)
    fig.savefig(args.output, dpi=150)
