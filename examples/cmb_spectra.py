"""Spectra of the CMB for a few models, at the same angular size of the sound horizon.

    python examples/cmb_spectra.py --output cmb_spectra.png

The position of the acoustic peaks is measured to 0.03%: h is changed for each model such that they do not move, and the figure shows what remains.
"""
import argparse

import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
from matplotlib import pyplot as plt
from scipy import optimize

from ebax import EbaxEngine

models = {'neutrinos of 0.3 eV': ('base', {'m_ncdm': 0.3}),
          '5% of early dark energy': ('early_dark_energy', {'f_ede': 0.05}),
          r'deflection of light, $\Sigma_0 = 0.2$': ('mu_sigma', {'Sigma0': 0.2})}


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ellmax', type=int, default=2500, help='largest multipole')
    parser.add_argument('--output', default='cmb_spectra.png', help='figure')
    args = parser.parse_args()

    reference = jax.jit(EbaxEngine(model='base', ellmax=args.ellmax))({})
    theta_star = float(reference.thermodynamics.theta_star)
    solutions = {'reference': reference}
    for label, (model, params) in models.items():
        engine = EbaxEngine(model=model, ellmax=args.ellmax)
        # jax.jit removes what this does not need: perturbations, and the CMB
        get_theta_star = jax.jit(lambda h: engine(params | {'h': h}, harmonic=False).thermodynamics.theta_star)
        h = optimize.brentq(lambda h: get_theta_star(h) - theta_star, 0.5, 0.9, xtol=1e-6)
        solutions[label] = jax.jit(engine)(params | {'h': h})
        print(f'{label}: h = {h:.4f}, sound horizon {solutions[label].thermodynamics.rs_star:.2f} Mpc, instead of {reference.thermodynamics.rs_star:.2f} Mpc')

    # Spectra in micro-kelvin squared, and that of the lensing potential
    ell = np.arange(2, args.ellmax + 1)
    factor, square = ell * (ell + 1.) / (2. * np.pi), (1e6 * engine.params['T_cmb'])**2
    panels = {'lensed TT': (lambda harmonic: harmonic.lensed_cl['tt'], factor * square, r'$\ell (\ell + 1) C_\ell / 2 \pi$ [$\mu$K$^2$]'),
              'lensed EE': (lambda harmonic: harmonic.lensed_cl['ee'], factor * square, r'$\ell (\ell + 1) C_\ell / 2 \pi$ [$\mu$K$^2$]'),
              'lensing potential': (lambda harmonic: harmonic.lens_potential_cl['pp'], 2. * np.pi * factor**2, r'$[L (L + 1)]^2 C_L^{\phi\phi} / 2 \pi$')}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, height_ratios=[3, 2], layout='constrained')
    for (ax, ax_ratio), (title, (get_cl, scale, ylabel)) in zip(axes.T, panels.items()):
        cl = {label: np.asarray(get_cl(solution.harmonic))[ell] for label, solution in solutions.items()}
        for color, (label, values) in zip(['#000000', '#0072B2', '#D55E00', '#009E73'], cl.items()):
            ax.plot(ell, scale * values, color=color, linewidth=1., label=label)
            ax_ratio.plot(ell, values / cl['reference'], color=color, linewidth=1.)
        ax.set(title=title, ylabel=ylabel)
        ax_ratio.set(xlabel='$L$' if 'potential' in title else r'$\ell$', ylabel='relative to the reference')
    axes[0, 2].set(yscale='log')
    for ax in axes[1, :2]: ax.set(ylim=(0.95, 1.05))
    axes[0, 0].legend(frameon=False)
    for ax in axes.flat: ax.grid(alpha=0.3)
    fig.savefig(args.output, dpi=150)
