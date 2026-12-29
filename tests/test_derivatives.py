"""Derivatives in reverse and forward mode against each other, and against finite differences, on the device that JAX uses.

Both modes differentiate the same time steps: they agree to rounding, for each solver of the package, in double precision.
"""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from ebax import EbaxEngine

# One model for each solver, away from the special values of its parameters
CASES = {'minimal': {}, 'base': {'w0_fld': -0.9, 'wa_fld': -0.2}, 'curved': {'omega_k': 0.005}, 'propto_omega': {'c_B': 0.3, 'c_M': 0.1}, 'mu_sigma': {'mu0': 0.2, 'Sigma0': 0.1},
         'interacting': {'w0_fld': -0.9, 'xi_ds': 5., 'dark_exchange': 0.02}, 'decaying': {'decay_fraction': 0.05, 'decay_rate': 100.}, 'early_dark_energy': {}}


def get_function(model, precision, ellmax=None):
    """Sum of logarithms of spectra with random weights, as a function of all parameters, and these."""
    engine = EbaxEngine(CASES[model], k=np.geomspace(1e-3, 3., 30), ellmax=ellmax, model=model, precision=precision)
    rng = np.random.default_rng(42)
    weights = rng.standard_normal((30, 2)) / 30.
    if ellmax is not None: weights_cl = {name: rng.standard_normal(ellmax - 1) / ellmax for name in ['tt', 'ee']}

    def function(params):
        solution = engine(params)
        value = jnp.sum(weights * jnp.log(solution.fourier.pk_kz(z=np.array([0., 1.]))))
        if ellmax is not None: value += sum(jnp.sum(weights_cl[name] * jnp.log(solution.harmonic.lensed_cl[name][2:])) for name in weights_cl)
        return value

    return function, {name: jnp.asarray(value, dtype='f8') for name, value in engine.params.items()}


def compare(function, params, tolerance):
    """Derivative along a random direction of the space of parameters."""
    rng = np.random.default_rng(3)
    direction = {name: 1e-3 * (jnp.abs(value) if value != 0. else 1.) * rng.standard_normal() for name, value in params.items()}
    if 'dark_exchange_cdm' in params:  # these parameters are at the edge of the domain of validity
        direction |= {name: jnp.zeros_like(value) for name, value in params.items() if name.startswith('dark_exchange') and value == 0.}
    forward = jax.jit(lambda params: jax.jvp(function, (params,), (direction,))[1])(params)
    gradient = jax.jit(jax.grad(function))(params)
    reverse = sum(gradient[name] * direction[name] for name in params)
    print(f'forward {forward:.10e}, reverse / forward - 1 = {reverse / forward - 1.:.1e}')
    assert abs(reverse / forward - 1.) < tolerance
    return forward, direction


@pytest.mark.parametrize('precision, tolerance', [('double', 1e-8), ('standard', 1e-4)])
@pytest.mark.parametrize('model', CASES)
def test_modes(model, precision, tolerance):
    function, params = get_function(model, precision)
    forward, direction = compare(function, params, tolerance)
    if precision == 'double':
        function = jax.jit(function)
        # the times at which approximations change depend on the parameters: they are constant in the derivatives, but not in finite differences
        difference = (function({name: params[name] + direction[name] for name in params}) - function({name: params[name] - direction[name] for name in params})) / 2.
        print(f'finite differences / forward - 1 = {difference / forward - 1.:.1e}')
        assert abs(difference / forward - 1.) < 5e-3


@pytest.mark.parametrize('model', ['base', 'curved'])
def test_modes_cmb(model):
    compare(*get_function(model, 'standard', ellmax=1000), 1e-3)
