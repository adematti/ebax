"""ebax against other codes: matter power spectra, spectra of the CMB, distances and sound horizon, for each entry of references.REFERENCES.

    pytest tests/test_references.py -rP            # -rP shows the differences
    pytest tests/test_references.py -k curved -rP
"""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from ebax import MODELS, EbaxEngine
from ebax.models import Model
from references import K, REFERENCES, TOLERANCES, Z, Z_DISTANCES, get_ell, read


def density_in_bins(params, lna, w=(-0.7, -1.1, -1.5, -0.6), edges=(0.4, 0.9, 1.6), width=0.1):
    """Density of dark energy, relative to today, for the equation of state :func:`references.w_in_bins`: exp(3 integral of 1 + w from ln(a) to 0). The amplitude multiplies 1 + w."""
    def primitive(lna, edge): return 0.5 * (lna - width * jnp.logaddexp((lna - edge) / width, -(lna - edge) / width))
    integral = -(1. + w[0]) * lna
    for before, after, edge in zip(w[:-1], w[1:], -np.log1p(edges)): integral += (after - before) * (primitive(0., edge) - primitive(lna, edge))
    return jnp.exp(3. * params['amplitude'] * integral)


@pytest.fixture(autouse=True)
def model_in_bins(monkeypatch):
    """A model that is not in ebax, for dark energy of any density."""
    monkeypatch.setitem(MODELS, 'w_in_bins', Model('base', MODELS['base'].params | {'amplitude': 1.}, dark_energy=density_in_bins))


def compare(results, expected):
    """Relative differences between two dictionaries of arrays. That of TE, which crosses 0, is relative to the geometric mean of TT and EE."""
    return {name: (results[name] - values) / (np.sqrt(expected['tt'] * expected['ee']) if name == 'te' else values) for name, values in expected.items()}


@pytest.mark.parametrize('name', REFERENCES)
def test_reference(name):
    reference = REFERENCES[name]
    engine = EbaxEngine(reference.params, k=K, ellmax=reference.ellmax, model=reference.model)
    ell = get_ell(reference.ellmax)

    @jax.jit
    def compute(params):
        solution = engine(params)
        cl = solution.harmonic.lensed_cl | solution.harmonic.lens_potential_cl
        return {f'pk_{of}': solution.fourier.pk_kz(z=Z, of=f'delta_{of}') for of in ['m', 'cb']} | {name: cl[name][ell] for name in ['tt', 'ee', 'te', 'bb', 'pp']} \
            | {'luminosity_distance': solution.background.luminosity_distance(Z_DISTANCES), 'rs_drag': solution.thermodynamics.rs_drag}

    expected, expected_without = read(name)
    differences = compare(jax.device_get(compute(engine.params)), expected)
    if reference.without is not None:
        expected_without = {name: expected_without[name] for name in expected}
        without = compare(jax.device_get(compute(MODELS[reference.model].params | reference.without[0])), expected_without)
        differences = {name: difference - without[name] for name, difference in differences.items()}
        effects = compare(expected, expected_without)

    failures = []

    def check(quantity, axes, difference, effect):
        largest, tolerance = np.max(np.abs(difference)), (TOLERANCES | reference.tolerances)['pk' if quantity.startswith('pk') else quantity]
        where = np.unravel_index(np.argmax(np.abs(difference)), np.shape(difference))
        where = ', '.join(f'{axis[index]:.4g}' for axis, index in zip(axes, where))
        line = f'{quantity:20s} largest difference {largest:.1e} at ({where}), tolerance {tolerance:.1e}' + ('' if effect is None else f', effect {np.max(np.abs(effect)):.1e}')
        print(line)
        if not largest < tolerance: failures.append(line)

    for quantity, difference in differences.items():
        effect = None if reference.without is None else effects[quantity]
        if quantity in ['pk_m', 'pk_cb']: check(quantity, (K, Z), difference, effect)
        elif quantity == 'luminosity_distance': check(quantity, (Z_DISTANCES,), difference, effect)
        elif quantity == 'rs_drag': check(quantity, (), difference, effect)
        else:
            for name, select in {f'{quantity}_low': ell < 30, quantity: ell >= 30}.items(): check(name, (ell[select],), difference[select], None if effect is None else effect[select])
    if failures: pytest.fail('\n'.join(failures), pytrace=False)
