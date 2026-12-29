"""Cosmological models: what the universe contains, and the theory of gravity.

To add one, write the function that makes it different, i.e. the density of dark energy (as in :mod:`dark_sector`) or the coefficients of the perturbations (as in :mod:`gravity`), and give it
a name and default parameters in :data:`MODELS`.
"""
from dataclasses import dataclass

import numpy as np

from . import dark_sector, gravity


@dataclass(frozen=True)
class Model:
    """A cosmological model.

    Attributes
    ----------
    solver : str
        Name of the compiled solver of the perturbations, see the end of include/ebax/content.h.
    params : dict
        Default values of the parameters.
    coefficients : callable, optional
        For theories that only change the perturbations: function of the parameters and of the background, that returns two dictionaries, the coefficients of include/ebax/content.h
        that are specific to the model, and diagnostics, see :class:`background.Background`.
    dark_energy : callable, optional
        Density of dark energy relative to today, function of the parameters and of ln(a). It must be smooth, but can cross 0. The default is that of the equation of state
        w0_fld + wa_fld (1 - a). The solver 'minimal' only has a cosmological constant.
    variations : tuple, optional
        Cosmologies for which the time steps are also chosen, as parameters that differ from the fiducial ones, when these steps depend a lot on the parameters.
    max_step : tuple, optional
        A redshift, and the largest time step in ln(a) after it, for coefficients that change too fast to be noticed by the control of errors.
    """
    solver: str
    params: dict
    coefficients: callable = None
    dark_energy: callable = dark_sector.density_w0wa
    variations: tuple = ()
    max_step: tuple = (0., np.inf)


# m_e is the mass of the electron before z = 50, relative to its usual value
_MINIMAL = {'h': 0.6736, 'omega_b': 0.02237, 'omega_cdm': 0.12, 'N_eff': 3.044, 'T_cmb': 2.7255, 'YHe': 0.2454, 'tau_reio': 0.0544,
            'A_s': 2.1e-9, 'n_s': 0.9649, 'alpha_s': 0., 'beta_s': 0., 'k_pivot': 0.05, 'm_e': 1.}
# N_eff includes massive neutrinos: N_ncdm species of mass m_ncdm (eV), and temperature T_ncdm_over_cmb relative to photons. A negative number of species, with the same N_eff, is the same
# as a negative mass (Elbers et al. 2024, arXiv:2407.10965).
_BASE = _MINIMAL | {'m_ncdm': 0.06, 'N_ncdm': 1., 'T_ncdm_over_cmb': 0.71611, 'w0_fld': -1., 'wa_fld': 0.}
_EXCHANGE = {'dark_exchange': 0., 'dark_exchange_H0': 0., 'dark_exchange_cdm': 0., 'dark_exchange_cdm_H0': 0., 'dark_exchange_mixed': 0., 'dark_exchange_mixed_H0': 0.}
_THAWING = {name: value for name, value in _BASE.items() if name != 'wa_fld'} | {'wp': 1., 'wb': 0.3}

#: All models, by name
MODELS = {
    # Cold dark matter, baryons, photons, massless neutrinos and a cosmological constant
    'minimal': Model('minimal', _MINIMAL),

    # With massive neutrinos, and dark energy of the equation of state w0_fld + wa_fld (1 - a). All the following models have them too.
    'base': Model('base', _BASE),

    # Curvature: omega_k = Omega_k h^2
    'curved': Model('curved', _BASE | {'omega_k': 0.}),

    # Horndeski gravity, with the equation of its scalar field
    'propto_omega': Model('horndeski', _BASE | {'c_K': 1., 'c_B': 0., 'c_M': 0.}, gravity.propto_omega,
                          variations=({'c_B': 0.3}, {'c_B': 1., 'c_M': 0.5})),
    'hill_valley': Model('horndeski', _BASE | {'alpha_K': 1., 'c_M': 0., 'tau_M': 1., 'a_t': 0.5, 'braiding_ratio': 2.}, gravity.hill_valley,
                         variations=({'c_M': -0.05}, {'c_M': -0.05, 'alpha_K': 0.01})),

    # Gravity of a strength that depends on time and scale
    'mu_sigma': Model('modified', _BASE | {'mu0': 0., 'Sigma0': 0.}, gravity.mu_sigma),
    'hu_sawicki': Model('modified', _BASE | {'fR0': 1e-6, 'n_fR': 1.}, gravity.hu_sawicki,
                        variations=({'fR0': 1e-4}, {'fR0': 1e-5}, {'fR0': 1e-7})),
    'ndgp': Model('modified', _BASE | {'omega_rc': 0.1}, gravity.ndgp),
    'bertschinger_zukin': Model('modified', _BASE | {'beta_1': 1., 'lambda_1': 0., 'exp_s': 0.}, gravity.bertschinger_zukin,
                                variations=({'beta_1': 1.3, 'lambda_1': 30., 'exp_s': 3.},)),
    'bertschinger_zukin_mass': Model('modified', _BASE | {'mu_kinf_BZmass': 1., 'lambda_a_BZmass': 30., 'lambda_dS_BZmass': 30.}, gravity.bertschinger_zukin_mass,
                                     variations=({'mu_kinf_BZmass': 1.3},)),
    'growth_index': Model('modified', _BASE | {'gamma_0': 6. / 11., 'gamma_a': 0., 't_k': 0.}, gravity.growth_index,
                          variations=({'gamma_0': 0.7}, {'gamma_0': 0.4})),
    'binned': Model('modified', _BASE | {f'{name}{number}': 1. for name in ['mu', 'Sigma'] for number in range(1, 5)} | {'z_TGR': 2., 'z_tw': 0.05}, gravity.binned,
                    max_step=(2.3, 0.02)),

    # Interaction of cold dark matter with dark energy: exchange of energy, and scattering with the cross section xi_ds
    'interacting': Model('interacting', _BASE | {'xi_ds': 0.} | _EXCHANGE, dark_sector.interaction,
                         variations=({'dark_exchange': -0.5, 'omega_cdm': 0.055, 'h': 0.73},)),
    'interacting_thawing': Model('interacting', _THAWING | {'xi_ds': 0.} | _EXCHANGE, dark_sector.interaction, dark_energy=dark_sector.density_thawing,
                                 variations=({'dark_exchange': -0.5, 'omega_cdm': 0.055, 'h': 0.73},)),

    # Decays of cold dark matter and massive neutrinos to dark radiation, see dark_sector.Decays
    'decaying': Model('decaying', _BASE | {'decay_fraction': 0., 'decay_rate': 0., 'decay_rate_ncdm': 0.},
                      variations=({'decay_fraction': 0.1, 'decay_rate': 1000.},)),

    # Early dark energy, in addition to dark energy, see scalar_field.py
    'early_dark_energy': Model('oscillating', _BASE | {'f_ede': 0.05, 'log10_z_c': 3.55, 'theta_i': 2.8, 'n_ede': 3.},
                               variations=({'log10_z_c': 3.}, {'log10_z_c': 4.}, {'f_ede': 0.2}, {'theta_i': 1.})),
}
