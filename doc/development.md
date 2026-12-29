# Development

## Layout

In `ebax/`, modules and quantities have the names of CLASS and cosmoprimo where they exist there. By order in the calculation:

| Module | Content |
|---|---|
| `engine.py` | `EbaxEngine`: the whole calculation; choices made once, tables. `Solution`: what it returns, by section |
| `models.py` | `MODELS`: solver, parameters and functions of each model |
| `gravity.py`, `dark_sector.py`, `scalar_field.py` | what is specific to models: theories of gravity; dark energy, its interactions, and decays; early dark energy |
| `background.py` | `Background`: expansion, densities, distances |
| `thermodynamics.py` | `Thermodynamics`: recombination, reionization, opacity, sound speed of baryons, decoupling. `Visibility` of the CMB |
| `growth.py` | growth factor and rate of matter well inside the horizon, for `Background` |
| `primordial.py` | `Primordial`: power spectrum of the initial perturbations |
| `perturbations.py` | `Perturbations`: coefficients of the equations, initial conditions, result of the integration |
| `steps.py` | approximations, i.e. phases of the integration, and choice of the time steps |
| `fourier.py` | `Fourier`: transfer functions of densities and velocities, matter power spectrum |
| `harmonic.py` | `Harmonic`: spectra of the CMB before lensing and of the lensing potential, from integrals over the line of sight and the wavenumber |
| `lensing.py` | lensed spectra of the CMB |
| `solvers.py` | the compiled solvers as JAX functions, with their derivatives |
| `grid.py`, `interpolation.py`, `constants.py` | grid of ln(a) and operations on it; interpolation in time, wavenumber and multipole; physical constants |

In C++, `include/ebax/` is compiled for the CPU and for the GPU:

| File | Content |
|---|---|
| `synchronous.h` | perturbation equations, as a list of terms |
| `content.h` | what the universe can contain, and the coefficients of the equations |
| `linear.h`, `solver.h` | generated from the list of terms: products with the matrix of the equations, its transpose and its derivatives; linear solve |
| `table.h` | interpolation of the coefficients in time |
| `integrate.h`, `adjoint.h`, `tangent.h` | phases of the integration and time stepping; its derivatives in reverse mode, and in forward mode |
| `scalar_field.h` | early dark energy: potential for the requested fraction and redshift, evolution of the field and its derivatives |
| `recombination.h` | RECFAST 1.5.2 equations with corrections fitted to CosmoRec, their integration and its derivatives |
| `rodas5p.h`, `dual.h` | integration method, automatic derivatives |
| `calls*.h`, `handlers.h` | arrays exchanged with JAX, list of the solvers |

`cpu/` and `cuda/` have the loops over threads and the Python modules, with the choice of the steps and the Bessel functions on the CPU. `tools/` computes the constants of neutrinos and photons in `content.h`.

## Add a model

The first two cases do not need any compilation, and can be done from outside the package: see [examples/new_model.py](../examples/new_model.py).

**Dark energy.** Its density relative to today is a function of the parameters and of ln(a), given to an entry of `MODELS` with its parameters. For instance, for w = -1 + w_cubic a^3:

```python
def density_cubic(params, lna):
    return jnp.exp(params['w_cubic'] * (1. - jnp.exp(3. * lna)))

MODELS['cubic'] = Model('base', MODELS['base'].params | {'w_cubic': 0.}, dark_energy=density_cubic)
```

**Gravity.** Write a function `theory(params, background)` in `gravity.py` that calls

- `mu_nu`, for the strengths of gravity mu and nu as functions of time and scale;
- `scalar_tensor`, for the same with Sigma = 1;
- or `horndeski`, for the functions alpha of time.

For instance, this is all that DGP gravity needs, with its entry in `models.py`:

```python
def ndgp(params, background):
    hubble2 = background.aH**2 * np.exp(-2. * LNA) / constants.hubble**2
    dlnH = -(background.rho_plus_p + background.rho_plus_p_de) / background.aH**2  # derivative of ln(H)
    beta = 1. + jnp.sqrt(hubble2 / params['omega_rc']) * (1. + dlnH / 3.)
    return scalar_tensor(background, 1. + 1. / (3. * beta))

MODELS['ndgp'] = Model('modified', _BASE | {'omega_rc': 0.1}, gravity.ndgp)
```

**New equations**, e.g. those of a new species.

1. In C++, in `content.h`: an option and its coefficients, i.e. the functions of time of the equations, and a content with this option at the end of the file.
2. In C++, in `synchronous.h`: the variables and the terms of the equations, under `if constexpr (has(OPTION))`. All the rest is generated: products, linear solves, derivatives.
3. In Python, in `background.py`: the density of the species and its coefficients, by name, as for decays.
4. In Python, in `perturbations.py`: its initial conditions, if they are not 0.
5. In `models.py`: an entry with the name of the content as `solver`. The content is compiled if it is in the option `EBAX_CONTENTS` of CMake.

If the steps of the integration depend a lot on the new parameters, give `variations` in `models.py`: cosmologies for which the steps must also be short enough.

Then add tests: see below.

## Tests

```bash
pip install .[tests]
pytest tests                                    # 11 minutes on 4 cores
pytest tests/test_references.py -k curved -rP   # some of them, with the differences that were measured
```

They run on the device that JAX uses: `JAX_PLATFORMS=cpu` chooses the CPU.

| File | ebax is compared with |
|---|---|
| `test_references.py` | CLASS, CAMB, or one of their variants: P(k), spectra of the CMB, distances and sound horizon, for each entry of `REFERENCES` in `references.py` |
| `test_growth.py` | the equations of the growth of matter, integrated apart, for the gravity of DGP, that of Bertschinger & Zukin, the growth index, and exchanges of energy between dark matter and dark energy; and, for each model, the growth factor and rate of `Background` with the perturbations |
| `test_derivatives.py` | itself: derivatives in reverse mode, in forward mode, and from finite differences, for each compiled solver |

For extensions of the standard cosmology, what is compared is the ratio of the results with and without the effect. The tolerance then depends on the model only, not on recombination for instance.

The results of the other codes are in `tests/references/`, with their version and options: these codes are not needed to run the tests. To add a reference, write an entry of `REFERENCES`, then run

```bash
python tests/references.py NAME
```

This needs [pyclass](https://github.com/adematti/pyclass) for CLASS and its variants, or CAMB, ISiTGR or MGCAMB, depending on the entry.

## Build

`pip install .` runs CMake. Its options are given with `-C cmake.define.NAME=VALUE`:

| Option | Default | |
|---|---|---|
| `EBAX_BUILD_CUDA` | `ON` | whether to build the CUDA backend; the CPU backend is always built |
| `EBAX_CONTENTS` | all | contents of the universe to compile, among those at the end of `content.h`, e.g. `"Minimal;Base"`: see `solver` in `models.py` for the one that each model needs |
| `EBAX_JOBS` | 4 | number of files compiled at the same time |
| `CMAKE_CUDA_ARCHITECTURES` | `80` | architecture of the GPU: 80 for an A100 |

There are six files for each content, which take 1 to 11 minutes each, and up to 5 GB of memory. With all contents, this is 6 hours of compilation: about an hour and a half with the default number of jobs, and
20 minutes with 32. The default is safe on a login node of NERSC, where memory is limited to 32 GB for each user. Increase it on a node of your own.

To compile only what changed since the last time, keep the compiled files, on a disk with a few hundred MB:

```bash
pip install --no-build-isolation -C build-dir=$SCRATCH/ebax_build .
```

CMake can also be called directly. Python then needs to find `ebax/` and the directory of the build:

```bash
cmake -S . -B $SCRATCH/ebax_build -DCMAKE_CXX_COMPILER=g++ -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build $SCRATCH/ebax_build -j 4
export PYTHONPATH=$PWD:$SCRATCH/ebax_build:$PYTHONPATH
```
