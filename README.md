# ebax

Another Einstein-Boltzmann code, in JAX, with compiled CPU and CUDA solvers. From cosmological parameters, it calculates the linear matter power spectrum, velocities, and the spectra of the CMB.

- **Fast.** On a GPU, one cosmology takes about 20 ms, and a batch of 64 less than 80 ms.
- **Differentiable.** Gradients take 2 to 4 times longer than spectra, for any number of parameters. On a GPU, the derivatives of whole spectra with respect to 7 parameters take 4 to 5 times longer.
- **Accurate.** P(k) is within about 0.1% of CLASS, and the lensed spectra of the CMB within 0.03%.
- **Easy to extend.** It has curvature, theories of gravity, interactions, decays, early dark energy... and a new theory of gravity takes a few lines of Python.

## Installation

```bash
git clone https://github.com/adematti/ebax
cd ebax
pip install .
```

This needs a C++17 compiler and, for the GPU, the CUDA compiler `nvcc`. It takes about an hour and a half, as each model has its own solvers. To make it shorter:

```bash
pip install -C cmake.define.EBAX_BUILD_CUDA=OFF .  # for the CPU only: 25 minutes
pip install -C cmake.define.EBAX_CONTENTS="Minimal;Base" .  # without curvature and the theories beyond w0wa dark energy
pip install -C cmake.define.EBAX_JOBS=32 .  # 32 files at the same time instead of 4: about 20 minutes, but each can take 5 GB of memory
```

At NERSC, build with the JAX of the environment:

```bash
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
CXX=g++ pip install --no-build-isolation .
```

All options are in [doc/development.md](doc/development.md#build).

## Quick start

```python
import jax
jax.config.update('jax_enable_x64', True)
from ebax import EbaxEngine

engine = EbaxEngine(model='base', ellmax=2500)  # chooses the time steps, and calculates tables, once
solution = engine({'h': 0.67, 'omega_cdm': 0.12, 'm_ncdm': 0.1})  # other parameters have their default values

solution.background.comoving_radial_distance(0.5)  # in Mpc; also efunc, hubble_function, time, luminosity_distance...
solution.thermodynamics.rs_drag                    # sound horizon, in Mpc
solution.fourier.pk_kz(z=[0., 1.])                 # matter power spectrum in Mpc^3, of shape (len(engine.k), 2)
solution.fourier.pk_kz(z=0.5, of='theta_cb')       # that of the velocity divergence of cold dark matter and baryons
solution.fourier.transfer_functions(z=0.5)         # density contrasts and velocities: 'delta_cdm', 'delta_b', 'delta_ncdm'...
solution.harmonic.lensed_cl['tt']                  # C_l of the CMB, for l = 0, 1, ..., ellmax
```

The engine is a function of a dictionary of parameters, to compile, batch and differentiate:

```python
def power(params): return engine(params).fourier.pk_kz(z=0.)

jax.jit(power)({'h': 0.67})
jax.jit(jax.vmap(power))({'h': jax.numpy.linspace(0.6, 0.7, 64)})  # one call of the solvers for the whole batch
jax.jit(jax.grad(lambda params: power(params).sum()))({'h': 0.67, 'omega_cdm': 0.12})  # of a number, for any number of parameters
jax.jit(jax.jacfwd(power))({'h': 0.67, 'omega_cdm': 0.12})  # of an array, for a few parameters
```

To go further:

- [nb/examples.ipynb](nb/examples.ipynb) goes through each section of the solution, batches, derivatives and models;
- [examples/species.py](examples/species.py) follows the density contrast of each species with time;
- [examples/cmb_spectra.py](examples/cmb_spectra.py) shows what neutrinos, early dark energy and modified gravity change in the CMB, at fixed angular size of the sound horizon;
- [examples/fit_cmb.py](examples/fit_cmb.py) fits cosmological parameters to simulated spectra of the CMB;
- [examples/fit_power_spectrum.py](examples/fit_power_spectrum.py) fits them to a simulated matter power spectrum;
- [examples/compare_class.py](examples/compare_class.py) compares P(k) and the CMB with CLASS;
- [examples/new_model.py](examples/new_model.py) adds a dark energy and a theory of gravity;
- [examples/timing.py](examples/timing.py) measures the computing time on your machine.

ebax is also an engine of [cosmoprimo](https://github.com/cosmodesi/cosmoprimo), with its units and interface, and the non-linear corrections of HMcode-2020. It is not in the main branch of cosmoprimo yet.

```python
from cosmoprimo import Cosmology

cosmo = Cosmology(engine='ebax', h=0.67, omega_cdm=0.12)
cosmo.get_fourier().sigma8_m
Cosmology(engine='ebax', ebax_model='mu_sigma', mu0=0.2)
```

## Models

| `model` | Content |
|---|---|
| `minimal` | massless neutrinos and a cosmological constant |
| `base` | massive neutrinos, and dark energy with w = w0 + wa (1 - a) |
| `curved` | curvature |
| `propto_omega`, `hill_valley` | Horndeski gravity |
| `mu_sigma`, `binned`, `bertschinger_zukin`, `bertschinger_zukin_mass`, `growth_index` | strengths of gravity that depend on time and scale |
| `hu_sawicki`, `ndgp` | f(R) and DGP gravity |
| `interacting`, `interacting_thawing` | exchange of energy between cold dark matter and dark energy, and scattering |
| `decaying` | decays of cold dark matter and massive neutrinos to dark radiation |
| `early_dark_energy` | scalar field in the potential (1 - cos theta)^n |

All of them have the parameters of `base`, except `minimal`. You can add yours to `ebax.MODELS`, for instance a dark energy of any density. [doc/models.md](doc/models.md) gives their own parameters, their accuracy, their computing time and their domain of validity.

## Accuracy and computing time

- **P(k)** is within 0.11% of CLASS up to 10 /Mpc, for 0 < z < 2 and up to 3 x 0.2 eV, when CLASS does not use its fluid approximation for neutrinos.
- **Lensed spectra of the CMB** are within 3e-4 of CLASS for TT and EE, and 1e-4 for TE, up to l = 7000 (mean difference in wide ranges of l). Between l = 7000 and 9500, TT and EE are within 0.15% of CAMB.
- **The spectrum of the lensing potential** is within 0.1% for 30 < L < 9500.

These numbers are for a high precision of CLASS and CAMB. In particular, lensing at l = 9500 needs at least 4000 multipoles beyond the last one: with 2500, CLASS is 1% too low in EE.

Time in ms on an A100, in single precision, after compilation, which takes less than a minute (2026-12-29; 2026-12-26 for `minimal`):

| | 1 cosmology | with its gradient | 64 cosmologies | with their gradients |
|---|---|---|---|---|
| P(k), `minimal` | 9 | 18 | 16 | 60 |
| P(k), `base` | 21 | 45 | 38 | 156 |
| lensed spectra of the CMB up to l = 9500, `base` | 22 | 50 | 78 | 266 |

P(k) is calculated at 100 wavenumbers up to 10 /Mpc and 10 redshifts. A batch of 64 takes 7 GB of memory with the gradient of the CMB.

Not there yet: tensor modes, the correlation of the lensing potential with temperature and polarization, the density contrasts of photons and massless neutrinos, and second derivatives (`jax.hessian`).

Known error: on a GPU, derivatives in reverse mode (`jax.grad`) of `propto_omega` and `hill_valley` miss a contribution, in the parts of the integration that are in double precision. With `precision='double'`, they can be wrong
by more than 10%. In forward mode (`jax.jacfwd`), or on a CPU, they are right.

## Documentation

- [doc/models.md](doc/models.md): parameters, accuracy and domain of validity of each model
- [doc/method.md](doc/method.md): equations, approximations and algorithms
- [doc/development.md](doc/development.md): layout of the code, how to add a model, build options

## Credits

- The integration method is Rodas5P (Steinebach 2023), with coefficients taken from modax.
- The recombination equations are those of RECFAST, by way of [DISCO-EB](https://github.com/ohahn/DISCO-EB) (GPL-3); the licence of RECFAST is in [include/ebax/recombination.h](include/ebax/recombination.h). The corrections to
  them, fitted to CosmoRec, are those of CAMB 2 (Lewis 2026, arXiv:2607.14854).
- The approximations follow CLASS (Blas, Lesgourgues & Tram 2011).
- The lensed spectra follow Challinor & Lewis (2005); the idea to transform only the difference with the spectra before lensing comes from DISCO-CMB.

## Licence

ebax is distributed under the [GNU General Public License, version 3](LICENSE).
