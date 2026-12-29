# Models

`EbaxEngine(model=...)` selects one of the models of `ebax.MODELS`. Each has its own parameters, in addition to those of `base`:

```python
EbaxEngine(model='early_dark_energy')({'f_ede': 0.1})
ebax.MODELS['early_dark_energy'].params  # all parameters, with their default values
```

- `minimal` has massless neutrinos and a cosmological constant;
- `base` has massive neutrinos, and dark energy with w = w0 + wa (1 - a), which may cross -1. All the following ones include it.

## Parameters and accuracy

The last column is the largest difference with a reference code for the effect of the model on P(k), up to 3 /Mpc, then on the temperature of the CMB, up to l = 2500. Most of these comparisons are in [tests/](development.md#tests).

| `model` | Parameters | Description | Reference |
|---|---|---|---|
| `minimal`, `base` | `m_e` | mass of the electron before z = 50, relative to today | CLASS with HyRec: 4e-4, 6e-4 |
| `base` | `N_ncdm` < 0 | negative neutrino mass, for the same `N_eff` (Elbers et al. 2024) | their code: 2e-3, 2e-3 (1.4e-4 in P(k) without its fluid approximation) |
| yours, with the solver `base` | yours | any density of dark energy, which may cross 0: see [development.md](development.md#add-a-model) | CAMB, w in bins: 1e-3, 9e-4 |
| `curved` | `omega_k` | curvature | CLASS: 3e-4, 4e-3 (1e-3 for l > 10); CAMB up to l = 9500: 1e-3 |
| `propto_omega` | `c_K`, `c_B`, `c_M` | Horndeski gravity, functions proportional to the fraction of dark energy | hi_class: 4e-4, 1e-3 |
| `hill_valley` | `alpha_K`, `c_M`, `tau_M`, `a_t`, `braiding_ratio` | Horndeski gravity, no slip by default (Linder 2018) | hi_class: 6e-5, 6e-4 |
| `mu_sigma` | `mu0`, `Sigma0` | strengths of gravity proportional to the fraction of dark energy | ISiTGR: 2e-5, 4e-4 |
| `hu_sawicki` | `fR0`, `n_fR` | f(R) gravity, quasi-static | MGCAMB: 2e-3, 4e-5 |
| `ndgp` | `omega_rc` | normal branch of DGP gravity, quasi-static | equation of the growth: 3e-4 |
| `bertschinger_zukin` | `beta_1`, `lambda_1`, `exp_s` | mu = (1 + beta_1 x) / (1 + x), with x = lambda_1^2 k^2 a^exp_s, and Sigma = 1 | ISiTGR: 2e-4 up to 1 /Mpc and 1e-2 at 3 /Mpc, 1e-4; equation of the growth: 1.5e-3 up to 3 /Mpc |
| `bertschinger_zukin_mass` | `mu_kinf_BZmass`, `lambda_a_BZmass`, `lambda_dS_BZmass` | the same, for a length that depends on time and tends to that of a de Sitter universe | equation of the growth: 6e-4 |
| `growth_index` | `gamma_0`, `gamma_a`, `t_k` | growth rate Omega_m(a)^gamma, on scales smaller than `t_k` times the comoving Hubble rate | ISiTGR: 1e-4, 1e-4 |
| `binned` | `mu1` to `mu4`, `Sigma1` to `Sigma4`, `z_TGR`, `z_tw` | strengths of gravity in four bins of redshift | ISiTGR: 6e-4, 1e-3 |
| `interacting` | `xi_ds`, `dark_exchange`, `dark_exchange_cdm`, `dark_exchange_mixed`, and these three with `_H0` | scattering of cold dark matter on dark energy, exchange of energy | dsCLASS: 1e-3, 2e-3; isitide, `dark_exchange` from -0.5 to 0.45: 1.4e-3; equation of the growth, each exchange: 2e-4 |
| `interacting_thawing` | the same, `wp`, `wb`, without `wa_fld` | the same, with the equation of state of a scalar field that starts to move late | equation of the growth: 3e-5 |
| `decaying` | `decay_fraction`, `decay_rate`, `decay_rate_ncdm` | decays of cold dark matter and of massive neutrinos to dark radiation | CLASS, with 300 multipoles of dark radiation: 4e-4, 9e-4 |
| `early_dark_energy` | `f_ede`, `log10_z_c`, `theta_i`, `n_ede` | scalar field in the potential (1 - cos theta)^n | AxiCLASS: 2e-4, 8e-4 |

Lengths are in Mpc.

In theories of gravity, the flux of photons and massless neutrinos after recombination is that of general relativity. This is most of the difference with the equation of the growth: relative to the effect of the theory, it is
about twice the fraction of radiation in the universe when gravity starts to change.

## Domain of validity

Some of these theories have no solution for some values of their parameters, as their perturbations would diverge:

- **mu > 2 Sigma near the horizon.** The strength of the potential Phi, 2 Sigma - mu, is then negative. This is the case for mu0 > 1 + 2 Sigma0, for instance, and for gamma_0 < 0.4, unless mu tends to 1 at large
  scales (`t_k` = 3).
- **Unstable Horndeski theories**, where the squared speed of sound of the scalar field is negative, or alpha_B > 2. For `propto_omega`, stability during the domination of radiation needs about c_B + c_M > 0.
- **Too strong an exchange of energy**, if the density of cold dark matter was negative at early times: `dark_exchange` above about 0.8.
- **Scattering that amplifies the velocity of cold dark matter**, by more than exp(10), instead of damping it, when rho + p of dark energy is negative. This happens for `xi_ds` > 0 with a `dark_exchange_cdm` of the
  sign opposite to 1 + w, even as small as 1e-4, since the density of dark energy then follows that of cold dark matter in the past. Phantom dark energy alone is inside the domain.

`solution.background.diagnostics['violation']` tells by how much a theory is outside its domain, and is 0 inside. Outside, spectra are nan by default. With `EbaxEngine(clip=True)`, they are those of another theory, inside
the domain, for a sampler or a minimizer that applies the limit itself: the same mu with a larger Sigma, general relativity instead of an unstable Horndeski theory, cold dark matter that never goes below 1% of the
density of baryons, or a smaller cross section.

## Interactions of dark energy

- The energy that dark energy gives to cold dark matter per unit of ln(a) is the sum of `dark_exchange` times its density, `dark_exchange_cdm` times that of cold dark matter, and `dark_exchange_mixed` times their product
  divided by their sum. Parameters with `_H0` add the same terms times H0 / H.
- When this energy follows the perturbations of cold dark matter, dark energy, which stays smooth, flows towards them, such that the total energy is conserved.
- For k < 0.002 /Mpc, the effect of scattering depends on how dark energy is described: the largest difference with dsCLASS is 0.4%, at 0.001 /Mpc.

## Growth of matter

`solution.background.growth_factor(z, k=0.)` and `solution.background.growth_rate(z, k=0.)` are those of cold dark matter and baryons well inside the horizon, with the expansion, the interactions and the strength of gravity of the
model. `k`, in 1/Mpc, is for theories of gravity whose strength depends on it. By default, the result is the limit of small wavenumbers: that of general relativity for `hu_sawicki`, for instance.
For z < 3, they are within 2e-4 of the perturbations if neutrinos are light. Neutrinos do not follow matter, unless `mass='m'`: with 0.4 eV, the growth from z = 1 is 0.5% different from that of the perturbations.

`solution.background.growth_coefficients` and, for theories of gravity, `solution.background.diagnostics['quasi_static']` give the coefficients of the equation of the growth of cold dark matter and baryons inside the
horizon. They are what perturbation theory codes need to calculate non-linear corrections.

## Computing time

Time in ms on an A100, in single precision, for one cosmology, then for each cosmology of a batch of 64 (2026-12-28). P(k) is calculated at 100 wavenumbers up to 10 /Mpc and 10 redshifts, and the CMB up to l = 9500.

| `model` | P(k) | with its gradient | lensed spectra of the CMB | with their gradient |
|---|---|---|---|---|
| `base` | 21, 0.6 | 45, 2.4 | 22, 1.2 | 50, 4.2 |
| `curved` | 23, 0.7 | 52, 2.8 | 25, 2.7 | 63, - |
| `mu_sigma`, `hu_sawicki`, `ndgp` | 23, 0.7 | 51, 2.8 | 23 to 27, 1.3 | 55, 4.5 |
| `interacting` | 25, 0.7 | 48, 2.6 | 23, 1.3 | 51, 4.3 |
| `decaying` | 30, 1.6 | 64, 4.4 | 36, 2.4 | 69, 6.2 |
| `early_dark_energy` | 56, 1.4 | 102, 4.7 | 57, 2.0 | 106, 6.9 |
| `propto_omega` | 69, 1.9 | 149, 6.2 | 72, 2.8 | 156, 9.3 |
| `hill_valley` | 201 | 440 | 64 | 139 |

- `hill_valley` takes up to 4300 steps for the largest wavenumbers, where its scalar field oscillates.
- The gradient of the spectra of the CMB takes 0.5 GB for each cosmology with `curved`, four times more than without curvature: batches of 64 need a GPU of 80 GB for them alone, and smaller ones are safer.
- In double precision, P(k) of one cosmology takes 11 ms for `minimal` and 27 ms for `base`.
- On the GPU, spectra are within 6e-5 of those of the CPU, except P(k) with early dark energy, 2e-4, since the time steps are chosen on each device.
