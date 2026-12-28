# ebax

An Einstein-Boltzmann code in JAX, with compiled CPU and CUDA solvers. It is meant to run chains with a few ms per cosmology on a
GPU, and to be easy to extend.

**Status (2026-12-28).** From cosmological parameters to the linear matter power spectrum and to the spectra of the CMB. The two main contents of the universe are:

- `minimal`: massless neutrinos and a cosmological constant. P(k) at z = 0 is within 0.1% of CLASS up to 10 /Mpc.
- `extended`: massive neutrinos and dark energy with w = w0 + wa (1 - a), which may cross -1. P(k) is within 0.11% of CLASS without its fluid approximation
  for neutrinos, for 0 < z < 2, up to 3 x 0.2 eV.

Others add curvature, theories of gravity, interactions, decays or early dark energy, see [Models](#models).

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
Not there yet: tensor modes, and the correlation of the lensing potential with temperature and polarization.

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

Parameters that are not given take the values of `ebax.background.CONTENTS[content].parameters`. The helium fraction `YHe` is one of them:
`ebax.thermodynamics.helium_fraction(omega_b, N_eff)` gives its value from nucleosynthesis.

`solution.contrasts(z)` gives the density contrasts and velocities of each species, and `solution.thermodynamics.acoustic_scales(solution.background)`
the redshifts at which baryons and photons decouple, with the sound horizon at these times.

## Models

Each content has its parameters, in addition to those of `extended`: `Model(content='early_dark_energy')({'f_ede': 0.1})`. The last column is the largest difference with the reference code for the
effect of the model on P(k), up to 3 /Mpc, then on the temperature of the CMB, up to l = 2500.

| `content` | Parameters | Model | Reference |
|---|---|---|---|
| `minimal`, `extended` | `m_e` | mass of the electron before z = 50, relative to today | CLASS with HyRec: 4e-4, 6e-4 |
| `extended` | `N_ncdm` < 0 | negative neutrino mass, for the same `N_eff` (Elbers et al. 2024) | their code: 2e-3, 2e-3 (1.4e-4 in P(k) without its fluid approximation) |
| `extended` | `dark_energy=function` of `Model` | any density of dark energy, which may cross 0 | CAMB, w in bins: 1e-3, 9e-4 |
| `curved` | `omega_k` | curvature | CLASS: 3e-4, 4e-3 (1e-3 for l > 10); CAMB up to l = 9500: 1e-3 |
| `propto_omega` | `c_K`, `c_B`, `c_M` | Horndeski gravity, functions proportional to the fraction of dark energy | hi_class: 4e-4, 1e-3 |
| `hill_valley` | `alpha_K`, `c_M`, `tau_M`, `a_t`, `braiding_ratio` | Horndeski gravity, no slip by default (Linder 2018) | hi_class: 6e-5, 6e-4 |
| `mu_sigma` | `mu0`, `Sigma0` | strengths of gravity proportional to the fraction of dark energy | ISiTGR: 2e-5, 4e-4 |
| `hu_sawicki` | `fR0`, `n_fR` | f(R) gravity, quasi-static | MGCAMB: 2e-3, 4e-5 |
| `ndgp` | `omega_rc` | normal branch of DGP gravity, quasi-static | equation of the growth: 3e-4 |
| `bertschinger_zukin` | `beta_1`, `lambda_1`, `exp_s` | mu = (1 + beta_1 x) / (1 + x), with x = lambda_1^2 k^2 a^exp_s, and Sigma = 1 | ISiTGR: 2e-4 up to 1 /Mpc and 1e-2 at 3 /Mpc, 1e-4; equation of the growth: 7e-4 up to 3 /Mpc |
| `bertschinger_zukin_mass` | `mu_kinf_BZmass`, `lambda_a_BZmass`, `lambda_dS_BZmass` | the same, for a length that depends on time and tends to that of a de Sitter universe | equation of the growth: 1e-4 |
| `growth_index` | `gamma_0`, `gamma_a`, `t_k` | growth rate Omega_m(a)^gamma, on scales smaller than `t_k` times the comoving Hubble rate | ISiTGR: 1e-4, 1e-4 |
| `binned` | `mu1` to `mu4`, `Sigma1` to `Sigma4`, `z_TGR`, `z_tw` | strengths of gravity in four bins of redshift | ISiTGR: 6e-4, 1e-3 |
| `interacting` | `xi_ds`, `dark_exchange`, `dark_exchange_cdm`, `dark_exchange_mixed`, and these three with `_H0` | scattering of cold dark matter on dark energy, exchange of energy | dsCLASS: 1e-3, 2e-3; isitide, `dark_exchange` from -0.5 to 0.45: 1.4e-3; equation of the growth, each exchange: 2e-4 |
| `interacting_thawing` | the same, `wp`, `wb`, without `wa_fld` | the same, with the equation of state of a scalar field that starts to move late | equation of the growth: 3e-5 |
| `decaying` | `decay_fraction`, `decay_rate`, `decay_rate_ncdm` | decays of cold dark matter and of massive neutrinos to dark radiation | CLASS, with 300 multipoles of dark radiation: 4e-4, 9e-4 |
| `early_dark_energy` | `f_ede`, `log10_z_c`, `theta_i`, `n_ede` | scalar field in the potential (1 - cos theta)^n | AxiCLASS: 2e-4, 8e-4 |

Some of these theories have no solution for some values of their parameters, where their perturbations would diverge:

- mu > 2 Sigma near the horizon, as the strength of the potential Phi, 2 Sigma - mu, is then negative: mu0 > 1 + 2 Sigma0, for instance, and gamma_0 < 0.4, unless mu tends to 1 at large scales (`t_k` = 3);
- unstable Horndeski theories, where the squared speed of sound of the scalar field is negative, or alpha_B > 2. For `propto_omega`, stability during the domination of radiation needs about c_B + c_M > 0;
- an exchange of energy such that the density of cold dark matter was negative at early times: `dark_exchange` above about 0.8.

`background.diagnostics['violation']` tells by how much a theory is outside its domain, and is 0 inside. The spectra are then nan or, with `Model(clip=True)`, those of another theory, inside, for a sampler or a
minimizer that applies the limit itself: the same mu with a larger Sigma, general relativity instead of an unstable Horndeski theory, or cold dark matter that never goes below 1% of the density of baryons.

For k < 0.002 /Mpc, scattering depends on how dark energy is described: the largest difference is 0.4% at 0.001 /Mpc.

Lengths are in Mpc. The energy that dark energy gives to cold dark matter per unit of ln(a) is the sum of `dark_exchange` times its density, `dark_exchange_cdm` times that of cold dark matter, and
`dark_exchange_mixed` times their product divided by their sum; with `_H0`, the same times H0 / H. When this energy follows the perturbations of cold dark matter, dark energy, which stays smooth, flows
towards them, such that the total energy is conserved.

`background.growth_coefficients` and, for theories of gravity, `background.diagnostics['quasi_static']` give the equation of the growth of cold dark matter and baryons inside the horizon.

Time in ms on an A100, in the same conditions as above (2026-12-28), for one cosmology, then for each cosmology of a batch of 64. On the GPU, spectra are within 6e-5 of those of the CPU, except P(k) with
early dark energy, 2e-4, since steps are chosen on each device.

| `content` | P(k) | with its gradient | lensed spectra of the CMB | with their gradient |
|---|---|---|---|---|
| `extended` | 21, 0.6 | 46, 2.4 | 22, 1.2 | 49, 4.1 |
| `curved` | 23, 0.7 | 52, 2.8 | 25, 2.7 | 63, - |
| `mu_sigma`, `hu_sawicki`, `ndgp` | 23, 0.7 | 51, 2.8 | 23 to 27, 1.3 | 55, 4.5 |
| `interacting` | 25, 0.7 | 48, 2.6 | 23, 1.3 | 51, 4.3 |
| `decaying` | 30, 1.6 | 64, 4.4 | 36, 2.4 | 69, 6.2 |
| `early_dark_energy` | 56, 1.4 | 102, 4.7 | 57, 2.0 | 106, 6.9 |
| `propto_omega` | 69, 1.9 | 149, 6.2 | 72, 2.8 | 156, 9.3 |
| `hill_valley` | 201 | 440 | 64 | 139 |

`hill_valley` takes up to 4300 steps for the largest wavenumbers, where its scalar field oscillates. The gradient of the spectra of the CMB takes 0.5 GB for each cosmology with `curved`, four times more than
without curvature: batches of 64 need a GPU of 80 GB for them alone, and smaller ones are safer.

A new model of gravity, or a new density of dark energy, is a function in Python, in `gravity.py` or given to `Model`. A new species also needs its equations in `synchronous.h` and the functions of time that
they use in `columns.h`: options there select what each content has. The option `EBAX_CONTENTS` of CMake selects which contents are compiled.

## Layout

| Path | Content |
|---|---|
| `ebax/background.py` | contents of the universe with their parameters, expansion |
| `ebax/gravity.py` | theories of gravity |
| `ebax/dark_sector.py`, `scalar_field.py` | interactions and decays; early dark energy |
| `ebax/grid.py` | grid of ln(a), operations on it, quadrature over the momentum of neutrinos |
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
| `include/ebax/scalar_field.h` | early dark energy: potential for the requested fraction and redshift, evolution of the field and its gradient |
| `include/ebax/recombination.h` | RECFAST 1.5.2 equations with corrections fitted to CosmoRec, their integration and its gradient |
| `include/ebax/rodas5p.h`, `dual.h` | integration method, automatic derivatives |
| `include/ebax/calls*.h` | arrays exchanged with JAX |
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
- In a curved universe, transfer functions are those of a flat one with a rescaled distance and wavenumber, chosen to match the frequency of the exact radial functions at the distance of the CMB.
  Multipoles are divided by factors that remove all square roots from the hierarchies.
- The scalar field of Horndeski gravity follows its full equation, with implicit steps that do not resolve its fast oscillations when they do not matter. The strengths of gravity of the other theories are applied to
  the comoving density contrast, in the synchronous gauge, such that energy and momentum are conserved.
- The steps are chosen once with error control, for a fiducial cosmology and, when they depend a lot on the parameters, for variations around it: at each time, the shortest step is kept. They are stored as fractions of
  each phase. The tolerance is 150 times smaller when
  the wavenumber enters the horizon, where almost all the error on P(k) is made. This error is 1e-4 at the fiducial cosmology with the default tolerance, and
  up to 3e-4 for others in a wide prior. It is larger for two models: up to 1e-3 beyond 1 /Mpc for f(R) with `fR0` = 1e-4 (6e-4 for 1e-5), and 1.5e-3 at 10 /Mpc for early dark energy
  (3e-4 up to 3 /Mpc). For lensed spectra of the CMB it is at most 5e-4, except for the polarization below l = 30, where it is very small: up to 4e-3 near l = 14.
- Single precision is enough, except in tight coupling, recombination and lensing, and for the scalar field of Horndeski gravity once radiation is dropped, which run in double precision. The exponentials, logarithms and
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

`-DEBAX_BUILD_CUDA=OFF` builds the CPU backend alone. `-DEBAX_CONTENTS="Minimal;Extended"` compiles only some of the contents: there are four files for each, which take
1 to 6 minutes, and up to 4 GB of memory for the CPU backend. On a login node of NERSC, whose memory is limited to 32 GB for each user, more than 4 jobs can fail.

## Credits

The integration method is Rodas5P (Steinebach 2023), with coefficients taken from modax. The recombination equations are those of RECFAST, by way of
DISCO-EB; the licence of RECFAST is in `include/ebax/recombination.h`. The corrections to them, fitted to CosmoRec, are those of CAMB 2 (Lewis 2026, arXiv:2607.14854). The approximations follow CLASS (Blas, Lesgourgues & Tram 2011).
The lensed spectra follow Challinor & Lewis (2005); the idea to transform only the difference with the spectra before lensing comes from DISCO-CMB.
