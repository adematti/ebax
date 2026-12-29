"""Spectra of other codes, to which test_references.py compares ebax. They are in the directory references/, one file for each entry of REFERENCES.

    python tests/references.py                      # list them
    python tests/references.py curved_open minimal  # calculate some of them again
    python tests/references.py all

Only this script needs the other codes: CLASS and its variants with pyclass, https://github.com/adematti/pyclass, CAMB, ISiTGR and MGCAMB. Each reference takes 10 seconds to a few minutes.
"""
import argparse
import importlib
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

DIRECTORY = Path(__file__).parent / 'references'
K = np.geomspace(1e-3, 3., 60)  # 1/Mpc
Z = np.array([0., 1.])  # redshifts of the power spectra
Z_DISTANCES = np.array([0.3, 1., 3.])

#: Cosmology of all references, with the names of ebax, for the parameters that an entry does not change. It has one massive neutrino.
COSMOLOGY = {'h': 0.6736, 'omega_b': 0.02237, 'omega_cdm': 0.12, 'N_eff': 3.044, 'T_cmb': 2.7255, 'YHe': 0.2454, 'tau_reio': 0.0544, 'A_s': 2.1e-9, 'n_s': 0.9649, 'k_pivot': 0.05,
             'm_ncdm': 0.06, 'T_ncdm_over_cmb': 0.71611, 'w0_fld': -1., 'wa_fld': 0.}


def get_ell(ellmax):
    """Multipoles that are compared: all of them up to 30, then one out of 10."""
    return np.concatenate([np.arange(2, 30), np.arange(30, ellmax + 1, 10)])


def run_class(params, options, ellmax, module='pyclass'):
    """Results of CLASS, or of one of its variants in pyclass.

    Parameters
    ----------
    params : dict
        Cosmological parameters, with the names of ebax.
    options : dict
        Parameters of CLASS, which replace those made from ``params``. Those that are None are removed.
    ellmax : int
        Largest multipole.
    module : str, optional
        Module of pyclass with the code.

    Returns
    -------
    results : dict
        Arrays: 'pk_m' and 'pk_cb' of shape (len(K), len(Z)) in Mpc^3, 'tt', 'ee', 'te', 'bb' (lensed) and 'pp' at the multipoles of :func:`get_ell`, 'luminosity_distance' and 'rs_drag' in Mpc.
    """
    code = importlib.import_module(module)
    names = ['h', 'omega_b', 'omega_cdm', 'T_cmb', 'YHe', 'tau_reio', 'A_s', 'n_s', 'k_pivot']
    settings = {name: params[name] for name in names}
    settings |= {'N_ur': params['N_eff'] - params['T_ncdm_over_cmb']**4 / (4. / 11.)**(4. / 3.), 'N_ncdm': 1, 'm_ncdm': params['m_ncdm'], 'T_ncdm': params['T_ncdm_over_cmb']}
    if (params['w0_fld'], params['wa_fld']) != (-1., 0.): settings |= {'Omega_Lambda': 0., 'w0_fld': params['w0_fld'], 'wa_fld': params['wa_fld'], 'use_ppf': 'yes'}
    settings |= {'output': 'mPk,tCl,pCl,lCl', 'lensing': 'yes', 'l_max_scalars': ellmax, 'P_k_max_1/Mpc': 1.1 * K[-1], 'z_max_pk': Z[-1] + 0.1}
    engine = code.ClassEngine({name: value for name, value in (settings | options).items() if value is not None})
    h, ell = params['h'], get_ell(ellmax)
    fourier, harmonic = code.Fourier(engine), code.Harmonic(engine)
    results = {}
    for name in ['m', 'cb']:
        # one redshift at a time, as some versions of pyclass mix several ones; CLASS does not have P_cb with decays
        if name == 'm' or 'Gamma_dcdm' not in options: results[f'pk_{name}'] = np.column_stack([np.ravel(fourier.pk_kz(K / h, np.array([z]), of=f'delta_{name}')) for z in Z]) / h**3
    lensed = harmonic.lensed_cl(ellmax)
    results |= {name: lensed[name][ell] for name in ['tt', 'ee', 'te', 'bb']} | {'pp': harmonic.lens_potential_cl(ellmax)['pp'][ell]}
    return results | {'luminosity_distance': code.Background(engine).luminosity_distance(Z_DISTANCES) / h, 'rs_drag': code.Thermodynamics(engine).rs_drag / h}


def run_camb(params, options, ellmax, module='camb'):
    """Results of CAMB, or of one of its variants: same arguments and results as :func:`run_class`.

    ``options`` are those of ``CAMBparams.set_cosmology``, except 'mgparams' for ``set_mgparams`` of MGCAMB, 'accuracy' for ``set_accuracy``, 'lmax' for ``set_for_lmax``, and 'dark_energy' for the
    table (a, w) of ``set_dark_energy_w_a``.
    """
    np.int = int  # for ISiTGR and MGCAMB, which use this old name
    code, options = importlib.import_module(module), dict(options)
    accuracy, lmax, mgparams, dark_energy = (options.pop(name, {}) for name in ['accuracy', 'lmax', 'mgparams', 'dark_energy'])
    pars = code.CAMBparams()
    pars.set_accuracy(**accuracy)
    pars.set_cosmology(H0=100. * params['h'], ombh2=params['omega_b'], omch2=params['omega_cdm'], mnu=params['m_ncdm'], num_massive_neutrinos=1, nnu=params['N_eff'], YHe=params['YHe'],
                       TCMB=params['T_cmb'], tau=params['tau_reio'], **options)
    if mgparams: pars.set_mgparams(**mgparams)
    if dark_energy: pars.set_dark_energy_w_a(*dark_energy, dark_energy_model='ppf')
    elif (params['w0_fld'], params['wa_fld']) != (-1., 0.): pars.set_dark_energy(w=params['w0_fld'], wa=params['wa_fld'], dark_energy_model='ppf')
    pars.InitPower.set_params(As=params['A_s'], ns=params['n_s'], pivot_scalar=params['k_pivot'])
    pars.set_matter_power(redshifts=list(Z), kmax=1.5 * K[-1])
    pars.set_for_lmax(ellmax, **({'max_eta_k': 72000., 'lens_potential_accuracy': 0} | lmax))
    pars.NonLinear = code.model.NonLinear_none
    results = code.get_results(pars)
    ell = get_ell(ellmax)
    power = {name: results.get_matter_power_interpolator(nonlinear=False, hubble_units=False, k_hunit=False, var1=variable, var2=variable).P(Z, K).T
             for name, variable in [('pk_m', 'delta_tot'), ('pk_cb', 'delta_nonu')]}
    lensed = dict(zip(['tt', 'ee', 'bb', 'te'], results.get_lensed_scalar_cls(ellmax, raw_cl=True)[ell].T))
    # without raw_cl, the potential is multiplied by [l (l + 1)]^2 / 2 pi
    potential = results.get_lens_potential_cls(ellmax)[ell, 0] * 2. * np.pi / (ell * (ell + 1.))**2
    return power | lensed | {'pp': potential, 'luminosity_distance': results.luminosity_distance(Z_DISTANCES), 'rs_drag': results.get_derived_params()['rdrag']}


#: Largest accepted relative differences: P(k), spectra of the CMB for l < 30 ('_low') and beyond, distances and sound horizon
TOLERANCES = {'pk': 1e-3, 'tt': 1.5e-3, 'ee': 3.5e-3, 'te': 2e-3, 'bb': 5e-3, 'pp': 1.5e-3, 'luminosity_distance': 1e-6, 'rs_drag': 1e-5} \
    | {f'{name}_low': 5e-3 for name in ['tt', 'ee', 'te', 'bb', 'pp']}


@dataclass(frozen=True)
class Reference:
    """A cosmology for which ebax is compared to another code.

    Attributes
    ----------
    model : str
        Model of ebax.
    params : dict
        Its parameters that differ from ``MODELS[model].params``, the same as COSMOLOGY.
    code : callable
        :func:`run_class` or :func:`run_camb`.
    module : str
        Python module of the code.
    options : dict
        Options of the code for the same cosmology.
    tolerances : dict
        Largest accepted relative differences, where they are not those of TOLERANCES.
    without : tuple, optional
        Parameters of ebax, that differ from those of the model, and options of the code without the effect that is tested. If given, what is compared is the ratio of the results with and
        without the effect. It does not depend on what the codes do differently in all cosmologies, such as recombination, so that its tolerance only depends on the model.
    ellmax : int, optional
        Largest multipole.
    """
    model: str
    params: dict
    code: callable
    module: str
    options: dict
    tolerances: dict
    without: tuple = None
    ellmax: int = 2500


#: High precision for CLASS: neutrinos without the fluid approximation, more multipoles, and precise lensing
PRECISE = {'l_max_g': 25, 'l_max_pol_g': 25, 'l_max_ur': 40, 'l_max_ncdm': 30, 'ur_fluid_approximation': 3, 'ncdm_fluid_approximation': 3, 'tol_perturbations_integration': 1e-6,
           'perturbations_sampling_stepsize': 0.04, 'k_per_decade_for_pk': 20, 'k_per_decade_for_bao': 80, 'k_max_tau0_over_l_max': 2.4, 'delta_l_max': 2500, 'accurate_lensing': 1}
#: Without the fluid approximation for massive neutrinos, which has a different error when their mass is negative
NO_FLUID = {'ncdm_fluid_approximation': 3, 'l_max_ncdm': 30}


def w_in_bins(lna, values=(-0.7, -1.1, -1.5, -0.6), edges=(0.4, 0.9, 1.6), width=0.1):
    """Equation of state of dark energy in bins of redshift, with smooth edges."""
    steps = [0.5 * (1. - np.tanh((lna + np.log1p(edge)) / width)) for edge in edges]
    return values[0] + sum((after - before) * step for before, after, step in zip(values[:-1], values[1:], steps))


def table_w():
    lna = np.linspace(np.log(1e-5), 0., 3000)
    return np.exp(lna), w_in_bins(lna)


def horndeski(model, parameters, **options):
    """Options of hi_class for the expansion of a cosmological constant."""
    return {'Omega_Lambda': 0., 'Omega_fld': 0., 'Omega_smg': -1., 'expansion_model': 'lcdm', 'expansion_smg': 0.68, 'gravity_model': model, 'parameters_smg': parameters} | options


def table_hill_valley(alpha_K, c_M, tau_M, a_t, braiding_ratio):
    """File for hi_class with ln(a), alpha_K, alpha_B, alpha_M and alpha_T."""
    lna = np.linspace(np.log(1e-14), 0.01, 20000)
    phase = 0.5 * tau_M * (lna - np.log(a_t))
    alpha_M = c_M * np.tanh(phase) / np.cosh(phase)**2
    filename = Path(tempfile.gettempdir()) / f'ebax_hill_valley_{alpha_K}_{c_M}_{tau_M}_{a_t}_{braiding_ratio}.txt'
    np.savetxt(filename, np.column_stack([lna, np.full_like(lna, alpha_K), -braiding_ratio * alpha_M, alpha_M, np.zeros_like(lna)]))
    return str(filename)


GENERAL_RELATIVITY = {'mgparams': {'MG_flag': 0}}  # MGCAMB keeps the options of the previous calculation, if it does not have new ones
HILL_VALLEY = {'alpha_K': 1e-2, 'c_M': -0.05, 'tau_M': 1., 'a_t': 0.5, 'braiding_ratio': 2.}
BINNED = {'mu1': 1.2, 'mu2': 0.8, 'mu3': 1.15, 'mu4': 0.9, 'Sigma1': 0.9, 'Sigma2': 1.1, 'Sigma3': 1., 'Sigma4': 1.1}
SCATTERING = {'dark_scattering': 'yes', 'use_ppf': 'yes', 'gauge': 'Newtonian', 'cs2_fld': 1.}
EARLY = {'scf_potential': 'axion', 'n_axion': 3, 'log10_axion_ac': -np.log10(1. + 10.**3.55), 'fraction_axion_ac': 0.1, 'scf_parameters': '2.8, 0.', 'scf_evolve_as_fluid': 'no',
         'scf_evolve_like_axionCAMB': 'no', 'attractor_ic_scf': 'no', 'do_shooting': 'yes', 'do_shooting_scf': 'yes', 'compute_phase_shift': 'no', 'include_scf_in_delta_m': 'no',
         'security_small_Omega_scf': 1e-3}
VARYING = {'recombination': 'HyRec', 'varying_fundamental_constants': 'instantaneous', 'varying_transition_redshift': 50., 'varying_me': 1.05}
MASSLESS = {'N_ur': COSMOLOGY['N_eff'], 'N_ncdm': None, 'm_ncdm': None, 'T_ncdm': None}

#: All references, by name
REFERENCES = {
    # Standard cosmology: the results themselves are compared
    'minimal': Reference('minimal', {}, run_class, 'pyclass', MASSLESS | PRECISE, {'pk': 7e-4}),
    'base': Reference('base', {'h': 0.69, 'm_ncdm': 0.1, 'w0_fld': -0.9, 'wa_fld': -0.2}, run_class, 'pyclass', PRECISE, {'pk': 1.5e-3}),
    'base_camb': Reference('base', {}, run_camb, 'camb', {'accuracy': {'AccuracyBoost': 2., 'lSampleBoost': 2., 'lAccuracyBoost': 2., 'DoLateRadTruncation': False},
                                                          'lmax': {'max_eta_k': 1e5, 'lens_potential_accuracy': 8, 'lens_output_margin': 5000}},
                           {'tt': 4e-3, 'luminosity_distance': 3e-6, 'rs_drag': 5e-5}, ellmax=9500),

    # Extensions of the standard cosmology: their effects are compared
    'electron_mass': Reference('minimal', {'m_e': 1.05}, run_class, 'pyclass', MASSLESS | VARYING, {}, without=({}, MASSLESS | {'recombination': 'HyRec'})),
    'negative_mass': Reference('base', {'N_ncdm': -1.}, run_class, 'pyclass.negnuclass',
                               NO_FLUID | {'m_ncdm': -0.06, 'N_ur': COSMOLOGY['N_eff'] + COSMOLOGY['T_ncdm_over_cmb']**4 / (4. / 11.)**(4. / 3.)}, {'pk': 3e-3, 'pp': 2.5e-3}, without=({}, NO_FLUID)),
    'w_in_bins': Reference('w_in_bins', {}, run_camb, 'camb', {'dark_energy': table_w()}, {'pk': 1.5e-3, 'bb': 1e-2}, without=({'amplitude': 0.}, {})),
    'curved_open': Reference('curved', {'omega_k': 0.02 * COSMOLOGY['h']**2}, run_class, 'pyclass', {'Omega_k': 0.02}, {'pk': 3e-4}, without=({}, {})),
    'curved_closed': Reference('curved', {'omega_k': -0.02 * COSMOLOGY['h']**2}, run_class, 'pyclass', {'Omega_k': -0.02}, {'pk': 3e-4}, without=({}, {})),
    'curved_w0wa': Reference('curved', {'omega_k': 0.02 * COSMOLOGY['h']**2, 'm_ncdm': 0.2, 'w0_fld': -0.8, 'wa_fld': -0.6}, run_class, 'pyclass', NO_FLUID | {'Omega_k': 0.02}, {},
                             without=({}, NO_FLUID)),  # all effects together

    # Modified gravity
    'propto_omega': Reference('propto_omega', {'c_K': 1., 'c_B': 0.8, 'c_M': 0.4}, run_class, 'pyclass.mochiclass',
                              horndeski('propto_omega', '1., 0.8, 0.4, 0., 1.', perturbations_sampling_stepsize=0.01), {}, without=({}, {'perturbations_sampling_stepsize': 0.01})),
    'hill_valley': Reference('hill_valley', HILL_VALLEY, run_class, 'pyclass.mochiclass', horndeski('external_alphas', '1.', smg_file_name=table_hill_valley(**HILL_VALLEY)), {'pk': 1e-4},
                             without=({}, {})),
    'mu_sigma': Reference('mu_sigma', {'mu0': 0.3, 'Sigma0': 0.1}, run_camb, 'isitgr', {'MG_parameterization': 'muSigma', 'mu0': 0.3, 'Sigma0': 0.1}, {'pk': 1e-4}, without=({}, {})),
    'mu_sigma_mgcamb': Reference('mu_sigma', {'mu0': 0.3, 'Sigma0': 0.1}, run_camb, 'mgcamb',
                                 {'mgparams': {'MG_flag': 1, 'pure_MG_flag': 2, 'musigma_par': 1, 'mu0': 0.3, 'sigma0': 0.1}}, {'pk': 2.5e-3}, without=({}, GENERAL_RELATIVITY)),
    'hu_sawicki': Reference('hu_sawicki', {'fR0': 1e-5, 'n_fR': 1.}, run_camb, 'mgcamb', {'mgparams': {'MG_flag': 3, 'QSA_flag': 4, 'F_R0': 1e-5, 'FRn': 1.}}, {'pk': 2.5e-3},
                            without=({'fR0': 1e-20}, GENERAL_RELATIVITY)),
    'bertschinger_zukin': Reference('bertschinger_zukin', {'beta_1': 1.3, 'lambda_1': 30., 'exp_s': 3.}, run_camb, 'isitgr',
                                    {'MG_parameterization': 'mueta', 'use_BZ_form': True, 'beta_1': 1.3, 'lambda_1': 30., 'exp_s': 3., 'beta_2': 2. / 1.3 - 1., 'lambda_2': 1.3**0.5 * 30.},
                                    {'pk': 1.5e-2, 'bb': 6e-3}, without=({}, {})),  # beyond 1 /Mpc, ISiTGR differs from the equation of the growth, see test_growth.py
    'binned': Reference('binned', BINNED, run_camb, 'isitgr', {'MG_parameterization': 'muSigma', 'redshift_bins': True, 'scale_bins': False} | BINNED, {'pp': 7e-3}, without=({}, {})),

    # Dark sector
    'scattering': Reference('interacting', {'w0_fld': -0.9, 'xi_ds': 10.}, run_class, 'pyclass.dsclass', SCATTERING | {'xi_ds': 10.}, {'pk': 6e-3, 'pp': 3e-3},
                            without=({'w0_fld': -0.9}, SCATTERING | {'xi_ds': 0.})),
    'decaying': Reference('decaying', {'decay_fraction': 0.1, 'decay_rate': 1000.}, run_class, 'pyclass',
                          {'omega_cdm': 0.9 * COSMOLOGY['omega_cdm'], 'Omega_ini_dcdm': 0.1 * COSMOLOGY['omega_cdm'] / COSMOLOGY['h']**2, 'Gamma_dcdm': 1000., 'l_max_dr': 300}, {'rs_drag': 5e-5},
                          without=({}, {})),
    'early_dark_energy': Reference('early_dark_energy', {'f_ede': 0.1, 'log10_z_c': 3.55, 'theta_i': 2.8, 'n_ede': 3.}, run_class, 'pyclass.axiclass', EARLY, {'pk': 3e-4, 'pp_low': 2e-2},
                                   without=({'f_ede': 1e-8}, {})),
}


def write(name):
    """Calculate a reference and save it."""
    reference = REFERENCES[name]
    cases = {'with': (reference.params, reference.options)} | ({} if reference.without is None else {'without': reference.without})
    results = {}
    for case, (params, options) in cases.items():
        params = COSMOLOGY | {name: value for name, value in params.items() if name in COSMOLOGY}
        results[case] = reference.code(params, options, reference.ellmax, module=reference.module)
    DIRECTORY.mkdir(exist_ok=True)
    with h5py.File(DIRECTORY / f'{name}.h5', 'w') as file:
        for group, arrays in results.items():
            for quantity, values in arrays.items(): file[f'{group}/{quantity}'] = values
        file.attrs['code'] = f"{reference.module} {getattr(importlib.import_module(reference.module.split('.')[0]), '__version__', '')}"
        for case, (params, options) in cases.items():
            file[case].attrs['params'], file[case].attrs['options'] = (json.dumps(values, default=lambda array: 'table') for values in [params, options])


def read(name):
    """Results of a reference: dictionary of the arrays with the effect, and another one without it, or None."""
    with h5py.File(DIRECTORY / f'{name}.h5') as file:
        return tuple({quantity: values[()] for quantity, values in file[group].items()} if group in file else None for group in ['with', 'without'])


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', help="references to calculate, or 'all'")
    args = parser.parse_args()
    if not args.names: print('\n'.join(f'{name}: {reference.model}, {reference.module}' for name, reference in REFERENCES.items()))
    for name in REFERENCES if args.names == ['all'] else args.names:
        write(name)
        print(f'saved {DIRECTORY / name}.h5', flush=True)
