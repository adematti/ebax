"""Compare ebax with CLASS: distances, matter power spectrum, and lensed spectra of the CMB. This needs pyclass, https://github.com/adematti/pyclass.

    python examples/compare_class.py --output compare_class.png

CLASS runs with a higher precision than by default, and takes about a minute.
"""
import argparse

import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
from matplotlib import pyplot as plt
from pyclass import Background as ClassBackground
from pyclass import ClassEngine
from pyclass import Fourier as ClassFourier
from pyclass import Harmonic as ClassHarmonic
from pyclass import Thermodynamics as ClassThermodynamics

from ebax import EbaxEngine

# Neutrinos without the fluid approximation, more multipoles, and precise lensing
precision = {'l_max_g': 25, 'l_max_pol_g': 25, 'l_max_ur': 40, 'l_max_ncdm': 30, 'ur_fluid_approximation': 3, 'ncdm_fluid_approximation': 3, 'tol_perturbations_integration': 1e-6,
             'perturbations_sampling_stepsize': 0.04, 'k_per_decade_for_pk': 20, 'k_per_decade_for_bao': 80, 'k_max_tau0_over_l_max': 2.4, 'delta_l_max': 2500, 'accurate_lensing': 1}


def get_class_params(params):
    """Parameters of CLASS for all those of the model 'base' of ebax."""
    names = ['h', 'omega_b', 'omega_cdm', 'T_cmb', 'YHe', 'tau_reio', 'A_s', 'n_s', 'k_pivot', 'm_ncdm', 'w0_fld', 'wa_fld']
    # N_eff includes massive neutrinos
    massive = params['N_ncdm'] * params['T_ncdm_over_cmb']**4 / (4. / 11.)**(4. / 3.)
    return {name: params[name] for name in names} | {'N_ur': params['N_eff'] - massive, 'N_ncdm': 1, 'deg_ncdm': params['N_ncdm'], 'T_ncdm': params['T_ncdm_over_cmb'],
                                                     'Omega_Lambda': 0., 'use_ppf': 'yes'}


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ellmax', type=int, default=2500, help='largest multipole of the CMB')
    parser.add_argument('--output', default='compare_class.png', help='figure')
    args = parser.parse_args()

    k, z = np.geomspace(1e-3, 5., 300), np.array([0., 1.])
    engine = EbaxEngine(k=k, model='base', ellmax=args.ellmax)
    params = engine.params | {'h': 0.69, 'm_ncdm': 0.1, 'w0_fld': -0.9, 'wa_fld': -0.2}
    solution = jax.jit(engine)(params)

    class_engine = ClassEngine(get_class_params(params) | precision | {'output': 'mPk,tCl,pCl,lCl', 'lensing': 'yes', 'l_max_scalars': args.ellmax, 'P_k_max_1/Mpc': 1.1 * k[-1], 'z_max_pk': z[-1]})
    class_pk = ClassFourier(class_engine).pk_kz(k / params['h'], z, of='delta_m') / params['h']**3  # CLASS has units of Mpc/h
    class_cl, class_thermodynamics = ClassHarmonic(class_engine).lensed_cl(), ClassThermodynamics(class_engine)

    redshifts = np.linspace(0.1, 3., 30)
    class_distance = ClassBackground(class_engine).comoving_radial_distance(redshifts) / params['h']
    print(f'comoving distance: largest difference {100. * np.max(np.abs(solution.background.comoving_radial_distance(redshifts) / class_distance - 1.)):.5f}% for z = 0.1 to 3')
    print(f"sound horizon at the drag epoch: {solution.thermodynamics.rs_drag:.3f} Mpc, CLASS {class_thermodynamics.rs_drag / params['h']:.3f} Mpc")
    fig, (ax_pk, ax_cl) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    ratio = np.asarray(solution.fourier.pk_kz(z=z)) / class_pk
    for iz, color in enumerate(['#0072B2', '#D55E00']):
        ax_pk.semilogx(k, 100. * (ratio[:, iz] - 1.), color=color, label=f'z = {z[iz]:.0f}')
        print(f'P(k) at z = {z[iz]:.0f}: largest difference {100. * np.max(np.abs(ratio[:, iz] - 1.)):.3f}%')
    ax_pk.set(xlabel='$k$ [1/Mpc]', ylabel='P(k), ebax / CLASS - 1 [%]')

    ell = np.arange(2, args.ellmax + 1)
    ebax_cl, class_cl = ({name: np.asarray(cl[name])[ell] for name in ['tt', 'ee', 'te']} for cl in [solution.harmonic.lensed_cl, class_cl])
    # TE crosses 0: its difference is relative to the geometric mean of TT and EE
    scale = {'tt': class_cl['tt'], 'ee': class_cl['ee'], 'te': np.sqrt(class_cl['tt'] * class_cl['ee'])}
    for name, color in zip(['tt', 'ee', 'te'], ['#0072B2', '#D55E00', '#009E73']):
        difference = (ebax_cl[name] - class_cl[name]) / scale[name]
        ax_cl.plot(ell, 100. * difference, color=color, linewidth=1., label=name.upper())
        print(f'{name.upper()}: mean difference {100. * np.mean(difference[ell >= 30]):.3f}% for l >= 30, largest {100. * np.max(np.abs(difference[ell >= 30])):.3f}%')
    ax_cl.set(xlabel=r'$\ell$', ylabel=r'lensed $C_\ell$, ebax / CLASS - 1 [%]', ylim=(-0.5, 0.5))
    for ax in [ax_pk, ax_cl]:
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    fig.savefig(args.output, dpi=150)
