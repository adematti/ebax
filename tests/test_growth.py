"""ebax against the equations of the growth of matter, integrated here, for models that other codes do not have, or not as accurately.

Well inside the horizon, and once photons do not push baryons any more, cold dark matter and baryons only feel their gravity, of strength mu(a, k): for each of them,
delta'' + (2 + H' / H) delta' = 3 / 2 mu (Omega_cdm delta_cdm + Omega_b delta_b), where derivatives are with respect to ln(a). Neutrinos are massless, such that densities have a formula.
"""
import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from ebax import EbaxEngine

K = np.array([0.05, 0.3, 3.])  # 1/Mpc
Z = np.array([0., 1.])
Z_START = 1000.  # when baryons start to fall
h, omega_cdm, omega_b = 0.6736, 0.12, 0.02237
omega_r = 2.47298e-5 * (1. + 3.044 * 7. / 8. * (4. / 11.)**(4. / 3.))  # photons and massless neutrinos
omega_de = h**2 - omega_cdm - omega_b - omega_r


def get_engine(model, params):
    return EbaxEngine({'m_ncdm': 1e-6} | params, k=K, model=model, precision='double', tolerance=1e-5)


def get_delta_cb(model, params):
    """Density contrast of cold dark matter and baryons, of shape (len(K), len(Z)), from ebax."""
    return np.asarray(get_engine(model, params)({}).fourier.transfer_functions(z=Z)['delta_cb'])


def get_densities(lna, w=-1., exchange=0.):
    """Fractions of cold dark matter, baryons and dark energy, H / (100 km/s/Mpc), and H' / H. Dark energy gives ``exchange`` times its density to cold dark matter per unit of ln(a)."""
    slope = -3. * (1. + w) - exchange  # of ln(density) for dark energy
    received = exchange * omega_de / (slope + 3.)
    cdm, de = (omega_cdm - received) * np.exp(-3. * lna) + received * np.exp(slope * lna), omega_de * np.exp(slope * lna)
    b, radiation = omega_b * np.exp(-3. * lna), omega_r * np.exp(-4. * lna)
    total = cdm + b + de + radiation
    return cdm / total, b / total, de / total, np.sqrt(total), -0.5 * (3. * (cdm + b) + 4. * radiation + 3. * (1. + w) * de) / total


def grow(strength=lambda lna: 1., w=-1., exchange=0.):
    """delta_cb(Z), relative to that of cold dark matter at Z_START, for a strength of gravity that is a function of ln(a).

    The energy that cold dark matter receives is the same everywhere, and has its velocity.
    """
    def derivatives(lna, state):
        cdm, b, de, _, dlnH = get_densities(lna, w, exchange)
        delta_cdm, rate_cdm, delta_b, rate_b = state  # rates are minus the divergences of the velocities, divided by aH
        attraction = 1.5 * strength(lna) * (cdm * delta_cdm + b * delta_b)
        return [rate_cdm - exchange * de / cdm * delta_cdm, -(2. + dlnH) * rate_cdm + attraction, rate_b, -(2. + dlnH) * rate_b + attraction]

    delta_cdm, _, delta_b, _ = solve_ivp(derivatives, [-np.log1p(Z_START), 0.], [1., 1., 0., 0.], t_eval=-np.log1p(Z[::-1]), rtol=1e-9, atol=1e-9, max_step=0.02).y[:, ::-1]
    cdm, b = get_densities(-np.log1p(Z), w, exchange)[:2]
    return (cdm * delta_cdm + b * delta_b) / (cdm + b)


def strength_ndgp(lna, k, omega_rc=0.25 * h**2):
    """1 + 1 / (3 beta), where beta = 1 + 2 H r_c [1 + H' / (3 H)] and Omega_rc = 1 / (2 H0 r_c)^2 (Koyama & Maartens 2006)."""
    hubble, dlnH = get_densities(lna)[3:]
    return 1. + 1. / (3. + 3. * hubble / np.sqrt(omega_rc) * (1. + dlnH / 3.))


def strength_bertschinger_zukin(lna, k, beta_1=1.3, lambda_1=30., exp_s=3.):
    x = lambda_1**2 * k**2 * np.exp(exp_s * lna)
    return (1. + beta_1 * x) / (1. + x)


def strength_bertschinger_zukin_mass(lna, k, mu_kinf=1.3, lambda_a=30., lambda_dS=30.):
    """With the length of a scalar field whose mass depends on time (arXiv:2208.10508)."""
    x = (lambda_a * lambda_dS * k / (lambda_dS * np.exp(-2. * lna) + lambda_a * np.exp(lna)))**2
    return (1. + mu_kinf * x) / (1. + x)


@pytest.mark.parametrize('model, params, strength, tolerance', [
    ('ndgp', {'omega_rc': 0.25 * h**2}, strength_ndgp, 5e-4),
    ('bertschinger_zukin', {'beta_1': 1.3, 'lambda_1': 30., 'exp_s': 3.}, strength_bertschinger_zukin, 2e-3),
    ('bertschinger_zukin_mass', {'mu_kinf_BZmass': 1.3, 'lambda_a_BZmass': 30., 'lambda_dS_BZmass': 30.}, strength_bertschinger_zukin_mass, 1e-3)],
    ids=['ndgp', 'bertschinger_zukin', 'bertschinger_zukin_mass'])
def test_gravity(model, params, strength, tolerance):
    """Effect of the strength of gravity. In ebax, the flux of radiation after recombination is that of general relativity: the relative error on the effect, about twice the fraction of radiation,
    is what the tolerances are for."""
    effect = get_delta_cb(model, params) / get_delta_cb('mu_sigma', {})
    expected = np.array([grow(lambda lna: strength(lna, k)) for k in K]) / grow()
    print(f'effect on delta: {effect - 1.}\nrelative difference: {effect / expected - 1.}')
    np.testing.assert_allclose(effect, expected, rtol=tolerance)


# One set of parameters for each model where matter does not grow in the same way
MODELS = {'base': {'w0_fld': -0.8, 'wa_fld': -0.6}, 'curved': {'omega_k': 0.02}, 'mu_sigma': {'mu0': 0.3}, 'ndgp': {'omega_rc': 0.1}, 'hu_sawicki': {'fR0': 1e-5},
          'bertschinger_zukin': {'beta_1': 1.3, 'lambda_1': 30., 'exp_s': 3.}, 'growth_index': {'gamma_0': 0.65}, 'binned': {'mu1': 1.2, 'mu2': 0.9}, 'propto_omega': {'c_B': 0.3, 'c_M': 0.1},
          'hill_valley': {'c_M': -0.05, 'tau_M': 1.5}, 'interacting': {'dark_exchange': 0.2, 'xi_ds': 50., 'w0_fld': -0.9}, 'decaying': {'decay_fraction': 0.1, 'decay_rate': 50., 'm_ncdm': 0.02},
          'early_dark_energy': {'f_ede': 0.1}}


@pytest.mark.parametrize('model', MODELS)
def test_background(model, step=1e-3):
    """Growth factor and rate of the background, against the perturbations."""
    solution, z = get_engine(model, MODELS[model])({}), np.array([0.3, 1., 2.])
    delta = {shift: np.asarray(solution.fourier.transfer_functions(z=np.exp(-shift) * (1. + z) - 1.)['delta_cb']) for shift in [-step, 0., step]}
    today = np.asarray(solution.fourier.transfer_functions(z=np.zeros(1))['delta_cb'])
    factor, rate = solution.background.growth_factor(z, k=K), solution.background.growth_rate(z, k=K)
    expected_factor, expected_rate = delta[0.] / today, np.log(delta[step] / delta[-step]) / (2. * step)
    print(f'relative differences: growth factor {factor / expected_factor - 1.}\ngrowth rate {rate / expected_rate - 1.}')
    np.testing.assert_allclose(factor, expected_factor, rtol=2e-4)
    np.testing.assert_allclose(rate, expected_rate, rtol=1e-3)
    # without a wavenumber, the limit of small ones
    if model in ['hu_sawicki', 'bertschinger_zukin']: np.testing.assert_allclose(solution.background.growth_factor(Z), grow() / grow()[0], rtol=1e-5)  # general relativity
    elif model != 'propto_omega': np.testing.assert_allclose(solution.background.growth_factor(z), factor[0], rtol=1e-4)


def test_growth_index():
    """d ln(delta) / d ln(a) = Omega_m^gamma, by definition."""
    delta = get_delta_cb('growth_index', {'gamma_0': 0.65})
    growth, expected = delta[:, 0] / delta[:, 1], np.exp(quad(lambda lna: sum(get_densities(lna)[:2])**0.65, -np.log(2.), 0.)[0])
    print(f'growth from z = 1 to 0: {growth}\nrelative difference: {growth / expected - 1.}')
    np.testing.assert_allclose(growth, expected, rtol=1e-4)


@pytest.mark.parametrize('w', [-1., -0.9])
def test_exchange(w, exchange=0.1):
    """Effect of an exchange of energy on the expansion, and on the growth from z = 1 to 0. That on the total growth also depends on the matter-radiation equality."""
    solutions = [get_engine('interacting', {'w0_fld': w, 'dark_exchange': value})({}) for value in [exchange, 0.]]
    z = np.array([0.5, 2., 10.])
    np.testing.assert_allclose(solutions[0].background.efunc(z), get_densities(-np.log1p(z), w, exchange)[3] / h, rtol=1e-6)
    effect, reference = (np.asarray(solution.fourier.transfer_functions(z=Z)['delta_cb']) for solution in solutions)
    effect = effect[:, 0] / effect[:, 1] / (reference[:, 0] / reference[:, 1])
    expected, reference = grow(w=w, exchange=exchange), grow(w=w)
    expected = expected[0] / expected[1] / (reference[0] / reference[1])
    print(f'effect on the growth: {effect - 1.}\nrelative difference: {effect / expected - 1.}')
    np.testing.assert_allclose(effect, expected, rtol=1e-5)


def test_binned_steps():
    """Steps are chosen for the parameters of the engine. For others, phases of the calculation end at different times, and steps must still resolve the transitions between bins."""
    params = {'omega_cdm': 0.16, 'h': 0.75, 'mu1': 0.5, 'mu2': 0.5, 'mu3': 0.5, 'mu4': 0.5}
    k = np.geomspace(5e-3, 0.3, 30)
    values, expected = [EbaxEngine(fiducial, k=k, model='binned')(params).fourier.transfer_functions(z=np.array([0.5])) for fiducial in [{}, params]]
    for name in ['delta_cb', 'theta_cb']:
        print(f'largest relative difference, {name}: {np.max(np.abs(values[name] / expected[name] - 1.)):.1e}')
        np.testing.assert_allclose(values[name], expected[name], rtol=2e-3)
