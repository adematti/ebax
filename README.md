# ebax

An Einstein-Boltzmann code in JAX, with compiled CPU and CUDA solvers. It is meant to run chains with a few ms per cosmology on a
GPU, and to be easy to extend.

**Status (2026-12-27).** From cosmological parameters to the linear matter power spectrum and to the spectra of the CMB, for a flat universe, with two contents:

- `minimal`: massless neutrinos and a cosmological constant. P(k) at z = 0 is within 0.1% of CLASS up to 10 /Mpc.
- `extended`: massive neutrinos and dark energy with w = w0 + wa (1 - a), which may cross -1. P(k) is within 0.11% of CLASS without its fluid approximation
  for neutrinos, for 0 < z < 2, up to 3 x 0.2 eV.

The lensed spectra of the CMB are within 3e-4 of CLASS for TT and EE up to l = 7000, and 1e-4 for TE (mean difference in wide ranges of l), and the spectrum of the
lensing potential is within 0.1% for 30 < L < 9500. Such differences are those between CLASS and CAMB. Between l = 7000 and 9500, TT and EE are within 0.15% of CAMB. There,
the comparison needs a reference with at least 4000 multipoles beyond the last one for lensing: CLASS with 2500 is 1% too low in EE at l = 9500.

Time in ms on an A100, for 100 wavenumbers up to 10 /Mpc and 10 redshifts, in single precision (2026-12-26). Gradients are in reverse mode only.

| Cosmologies | `minimal` | with its gradient | `extended` | with its gradient |
|---|---|---|---|---|
| 1 | 8.9 | 18 | 19 | 40 |
| 16 | 11 | 30 | 20 | 63 |
| 64 | 16 | 60 | 39 | 149 |

In double precision, one cosmology takes 11 ms (`minimal`) or 27 ms (`extended`).

The spectra of the CMB up to l = 9500, on the same GPU, with `extended` (2026-12-27). The gradient is that of a sum over TT and EE.

| Cosmologies | lensed spectra | with their gradient |
|---|---|---|
| 1 | 25 | 50 |
| 64 | 78 | 262 |

A batch of 64 takes 7 GB with its gradient, and each function takes less than a minute to compile. Most of the time is that of the perturbations.

The engine `ebax` of cosmoprimo gives access to P(k), to velocities, to the sound horizon and to the spectra of the CMB, with the non-linear corrections of HMcode-2020.
Not there yet: curvature, tensor modes, and the correlation of the lensing potential with temperature and polarization.

## Use

```python
import jax
jax.config.update('jax_enable_x64', True)
from ebax import Model

model = Model()  # chooses the time steps, for a fiducial cosmology
power = jax.jit(lambda params: model(params).matter_power([0., 1.]))  # Mpc^3, at the wavenumbers model.k in 1/Mpc
power({'h': 0.67, 'omega_cdm': 0.12})
jax.vmap(power)({'h': h, 'omega_cdm': omega_cdm})  # arrays of parameters: one call of the solvers for the whole batch
jax.jit(jax.value_and_grad(lambda params: power(params).sum()))({'h': 0.67, 'omega_cdm': 0.12})  # with jax.vmap inside or outside
```

```python
model = Model(content='extended')  # one species of 0.06 eV, and w = -1, unless specified
solution = model({'m_ncdm': 0.1, 'N_ncdm': 3., 'w0_fld': -0.8, 'wa_fld': -0.7})
solution.matter_power(0.5), solution.matter_power(0.5, massive_neutrinos=False)  # of matter, and of cdm and baryons
```

```python
model = Model(content='extended', ell_max=4000)
spectra = model.cmb(model({'h': 0.67}))
spectra['lensed']['tt'], spectra['unlensed']['pp']  # C_l for l = 2, 3, ..., without units: 'tt', 'ee', 'te', and 'bb' or the lensing potential 'pp'
```

Parameters that are not given take the values of `ebax.background.DEFAULT_PARAMETERS[content]`. The helium fraction `YHe` is one of them:
`ebax.thermodynamics.helium_fraction(omega_b, N_eff)` gives its value from nucleosynthesis.

`solution.contrasts(z)` gives the density contrasts and velocities of each species, and `solution.thermodynamics.acoustic_scales(solution.background)`
the redshifts at which baryons and photons decouple, with the sound horizon at these times.

## Layout

| Path | Content |
|---|---|
| `ebax/background.py` | expansion, on a grid of ln(a) |
| `ebax/thermodynamics.py` | recombination, reionization, opacity, baryon sound speed, drag epoch |
| `ebax/perturbations.py` | coefficients of the equations, phases of the integration, initial conditions, choice of the steps |
| `ebax/harmonic.py` | spectra of the CMB: visibility, sources, integrals over the line of sight and the wavenumber |
| `ebax/lensing.py` | spectrum of the lensing potential, lensed spectra |
| `ebax/interpolation.py` | interpolation in wavenumber and multipole |
| `ebax/model.py` | the whole calculation, and the matter power spectrum |
| `ebax/library.py` | the compiled solvers as JAX functions, with their gradients |
| `include/ebax/synchronous.h` | perturbation equations, as a list of terms |
| `include/ebax/columns.h` | what the universe contains, and the functions of time that enter the equations |
| `include/ebax/linear.h`, `solver.h` | generated from the list of terms: products with the matrix of the equations, its transpose and its derivatives; linear solve |
| `include/ebax/table.h` | interpolation of the functions of time |
| `include/ebax/integrate.h`, `adjoint.h` | phases of the integration and time stepping, and the gradient of the integration |
| `include/ebax/recombination.h` | RECFAST 1.5.2 equations with corrections fitted to CosmoRec, their integration and its gradient |
| `include/ebax/rodas5p.h`, `dual.h` | integration method, automatic derivatives |
| `include/ebax/calls.h` | arrays exchanged with JAX |
| `cpu/`, `cuda/` | loops over threads and Python modules; both compile the headers above. Bessel functions, on the CPU, in `cpu/src/bessel.h` |
| `tools/` | computes the constants of neutrinos and photons in `columns.h` |

## Method

- The perturbation equations are linear, and declared once, as terms: target, function of time, factor, source. The compiler finds which elements of the
  matrix are not zero, and generates the solve, the products and their transposes. Each hierarchy of multipoles only couples to its neighbours, and hierarchies
  talk to each other through a few sums, so that the number of operations is proportional to the number of variables.
- The set of variables changes during the integration: tight coupling, full hierarchies of photons, radiation streaming, with fewer multipoles of neutrinos
  well inside the horizon. The conditions are in `perturbations.PhaseSwitches`. Each of these approximations changes P(k) by less than 1e-4.
- Neutrinos follow a hierarchy that stops at l = 12 near the horizon and at l = 4 well inside it. A damping of the last multipoles absorbs what flows to them,
  as if the hierarchies were infinite. Massive neutrinos have one for each of 3 momenta, until today; they follow massless ones as long as they are
  relativistic. The fluid approximation of CLASS would save variables, but it changes P(k) by up to 0.08% for 0.06 eV, 0.3% for 3 x 0.1 eV and 0.6% for 3 x 0.2 eV.
- Photons have 12 multipoles for temperature and 10 for polarization, also with an absorbing end. With the usual cut, the reflection at the last multipole changes the
  spectrum of the polarization of the CMB before lensing by 4% at l = 6500, and by 0.2% after lensing.
- Dark energy follows the parameterized post-Friedmann prescription, as in CLASS with `use_ppf`.
- The steps are chosen once with error control, for a fiducial cosmology, and stored as fractions of each phase. The tolerance is 150 times smaller when
  the wavenumber enters the horizon, where almost all the error on P(k) is made. This error is 1e-4 at the fiducial cosmology with the default tolerance, and
  up to 3e-4 for others in a wide prior.
- Single precision is enough, except in tight coupling, recombination and lensing, which run in double precision. The exponentials, logarithms and
  square roots of recombination are in single precision, which is several times faster on a GPU. Matrix products ask for it explicitly: on some GPUs, the default of JAX has
  only 10 bits of precision (TF32), which adds 0.1 to 0.6% of noise to the polarization beyond l = 5000.
- The heating of baryons by reionization is neglected.
- The CMB needs about 150 wavenumbers: transfer functions are integrals over the line of sight of sources that are smooth in k, and that are interpolated by Chebyshev
  polynomials, after division by an approximate damping. The matter power spectrum of the same model is interpolated from these wavenumbers too, with the same accuracy as its direct
  integration. Bessel functions are tabulated once, on a grid of distances and wavenumbers that is stretched with the distance to the CMB, which leaves their
  argument k chi unchanged. Large multipoles only use distances around recombination. The step in k resolves the oscillations of the squared transfer functions: with larger
  steps, some k always has an integer number of oscillations per step, since their frequency grows from 0 at k chi = l. The gradient follows this stretching: with a fixed grid, it would be the sum of large terms that almost cancel out.
- The spectrum of the lensing potential is an exact integral below L = 15, and the Limber approximation above, which is then accurate to 0.25% at worst, and to 0.01% beyond
  L = 30. Beyond the last wavenumber (2 /Mpc, or more if the matter power spectrum needs it), k^2 times the potential is a linear function of ln(k).
- Lensing goes through correlation functions on the sphere, in double precision, for the difference with the spectra before lensing only. Sums over
  multipoles are over about 300 of them: all but the Wigner functions is a spline through its values there.
- The gradient is that of the operations of the integration, taken backwards. Its cost does not depend on the number of parameters. The positions of
  the steps and of the switches between sets of variables are constant for it: they only change the result by the error of the integration.

## Build

```bash
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
cmake -S . -B $SCRATCH/ebax_build -DCMAKE_CXX_COMPILER=g++ -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build $SCRATCH/ebax_build -j 2
export PYTHONPATH=$PWD:$SCRATCH/ebax_build:$PYTHONPATH
```

`-DEBAX_BUILD_CUDA=OFF` builds the CPU backend alone.

## Credits

The integration method is Rodas5P (Steinebach 2023), with coefficients taken from modax. The recombination equations are those of RECFAST, by way of
DISCO-EB; the licence of RECFAST is in `include/ebax/recombination.h`. The corrections to them, fitted to CosmoRec, are those of CAMB 2 (Lewis 2026, arXiv:2607.14854). The approximations follow CLASS (Blas, Lesgourgues & Tram 2011).
The lensed spectra follow Challinor & Lewis (2005); the idea to transform only the difference with the spectra before lensing comes from DISCO-CMB.
