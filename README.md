# ebax

An Einstein-Boltzmann code in JAX, with compiled CPU and CUDA solvers. It is meant to run chains with a few ms per cosmology on a
GPU, and to be easy to extend.

**Status (2026-12-26).** From cosmological parameters to the linear matter power spectrum, for flat ΛCDM with massless neutrinos.
P(k) at z = 0 is within 0.1% of CLASS up to 10 /Mpc. On an A100, it takes 10 ms for one cosmology, 24 ms with its gradient (reverse mode only),
and 16 ms for 64 cosmologies. Not there yet: massive neutrinos, dark energy, CMB spectra, a cosmoprimo engine.

## Use

```python
import jax
jax.config.update('jax_enable_x64', True)
from ebax import Model

model = Model()  # chooses the time steps, for a fiducial cosmology
power = jax.jit(lambda params: model(params).matter_power([0., 1.]))  # Mpc^3, at the wavenumbers model.grid.k in 1/Mpc
power({'h': 0.67, 'omega_cdm': 0.12})
jax.vmap(power)({'h': h, 'omega_cdm': omega_cdm})  # arrays of parameters: one call of the solvers for the whole batch
jax.jit(jax.value_and_grad(lambda params: power(params).sum()))({'h': 0.67, 'omega_cdm': 0.12})  # also under jax.vmap
```

Parameters that are not given take the values of `ebax.background.DEFAULT_PARAMETERS`. The helium fraction `YHe` is one of them: it is not
computed from nucleosynthesis.

## Layout

| Path | Content |
|---|---|
| `ebax/background.py` | expansion, on a grid of ln(a) |
| `ebax/thermodynamics.py` | recombination, reionization, opacity, baryon sound speed, drag epoch |
| `ebax/perturbations.py` | coefficients of the equations, phases of the integration, initial conditions, choice of the steps |
| `ebax/model.py` | the whole calculation, and the power spectrum |
| `ebax/library.py` | the compiled solvers as JAX functions, with their gradients |
| `include/ebax/synchronous.h` | perturbation equations, and the linear solve of each set of variables |
| `include/ebax/linear.h` | products with the matrix of the equations, its transpose and its derivatives, from the terms listed in `synchronous.h` |
| `include/ebax/integrate.h`, `adjoint.h` | phases of the integration and time stepping, and the gradient of the integration |
| `include/ebax/recombination.h` | RECFAST 1.5.2 equations, their integration and its gradient |
| `include/ebax/rodas5p.h`, `dual.h` | integration method, automatic derivatives |
| `include/ebax/calls.h` | arrays exchanged with JAX |
| `cpu/`, `cuda/` | loops over threads and Python modules; both compile the headers above |

## Method

- The perturbation equations are linear. Each hierarchy of multipoles is a tridiagonal chain, and the chains only talk to each other through
  four quantities: h', eta', the polarization source and the baryon velocity. A solve eliminates the chains, solves a 4 x 4 system, and
  substitutes back.
- The set of variables changes during the integration: tight coupling, full hierarchies, neutrino fluid, radiation streaming. The conditions
  are in `perturbations.PhaseSwitches`.
- The steps are chosen once with error control, for a fiducial cosmology, and stored as fractions of each phase.
- Single precision is enough, except in tight coupling and recombination, which run in double precision. The exponentials, logarithms and
  square roots of recombination are in single precision, which is several times faster on a GPU.
- The heating of baryons by reionization is neglected.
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
DISCO-EB; the licence of RECFAST is in `include/ebax/recombination.h`. The approximations follow CLASS (Blas, Lesgourgues & Tram 2011).
