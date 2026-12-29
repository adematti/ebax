"""Measure the computing time of ebax on this machine: matter power spectrum, lensed spectra of the CMB, and their gradients, for batches of cosmologies.

    python examples/timing.py --model base --batch 1 16 64 --ellmax 9500
"""
import argparse
import time

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from ebax import MODELS, EbaxEngine


def measure(function, params, nrepeats):
    """Time a function of the parameters.

    Returns
    -------
    first, median : float
        Time of the first call, with the compilation, and median time of the next ones, in s.
    """
    function, times = jax.jit(function), []
    for _ in range(nrepeats + 1):
        begin = time.perf_counter()
        jax.block_until_ready(function(params))
        times.append(time.perf_counter() - begin)
    return times[0], np.median(times[1:])


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default='base', choices=list(MODELS), help='cosmological model')
    parser.add_argument('--batch', type=int, nargs='+', default=[1, 16], help='numbers of cosmologies')
    parser.add_argument('--ellmax', type=int, default=2500, help='largest multipole of the CMB')
    parser.add_argument('--nrepeats', type=int, default=10, help='number of calls after the first one')
    args = parser.parse_args()

    z = np.linspace(0., 2., 10)
    fourier_engine, harmonic_engine = EbaxEngine(model=args.model), EbaxEngine(model=args.model, ellmax=args.ellmax)

    def power(params): return fourier_engine(params).fourier.pk_kz(z=z)

    def cmb(params):
        lensed_cl = harmonic_engine(params).harmonic.lensed_cl
        return lensed_cl['tt'], lensed_cl['ee'], lensed_cl['te']

    def with_gradient(function):
        """Value and gradient of the sum of all spectra."""
        return jax.value_and_grad(lambda params: sum(jnp.sum(array) for array in jax.tree.leaves(function(params))))

    print(f'{args.model}, on {jax.devices()[0].device_kind}: {len(fourier_engine.k)} wavenumbers and {len(z)} redshifts for P(k), multipoles up to {args.ellmax} for the CMB')
    print(f'{"":32s} {"cosmologies":>12s} {"first call":>12s} {"next calls":>12s} {"per cosmology":>14s}')
    for size in args.batch:
        # cosmologies around the default one
        params = {name: harmonic_engine.params[name] * jnp.linspace(1., 1.05, size) for name in ['h', 'omega_cdm', 'omega_b', 'A_s', 'n_s', 'tau_reio']}
        for name, function in {'P(k)': power, 'P(k), with gradient': with_gradient(power), 'CMB': cmb, 'CMB, with gradient': with_gradient(cmb)}.items():
            first, median = measure(jax.vmap(function), params, args.nrepeats)
            print(f'{name:32s} {size:12d} {first:10.1f} s {1e3 * median:9.1f} ms {1e3 * median / size:11.2f} ms', flush=True)
