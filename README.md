# boltzax

A Boltzmann code for cosmology, with compiled CPU and CUDA solvers and a JAX interface. It is meant to run chains with a few ms
per cosmology on a GPU, and to be easy to extend.

**Status (2026-12-26): first solver only.** It integrates the matter perturbations of ΛCDM with massless neutrinos, from background
and thermodynamics tables given by the caller. There is no background, recombination, CMB, massive neutrino, gradient or JAX
interface yet.

## Layout

| Path | Content |
|---|---|
| `include/boltzax/synchronous.h` | equations, and the linear solve of each set of variables |
| `include/boltzax/integrate.h` | phases of the integration, and the time stepping |
| `include/boltzax/rodas5p.h` | coefficients of the integration method |
| `include/boltzax/common.h` | background columns and their interpolation |
| `cpu/`, `cuda/` | drivers and Python bindings; both compile the headers above |
| `boltzax/perturbations.py` | background columns, phase switches, initial conditions, choice of the steps |

## Method

- The system is linear. Each hierarchy of multipoles is a tridiagonal chain, and the chains only talk to each other through four
  quantities: h', eta', the polarization source and the baryon velocity. A solve eliminates the chains, solves a 4 x 4 system, and
  substitutes back.
- The set of variables changes during the integration: tight coupling, full hierarchies, neutrino fluid, radiation streaming.
- The steps are chosen once with error control, for a fiducial cosmology, and stored as fractions of each phase.
- Single precision is enough, except in tight coupling, which runs in double precision.

## Build

```bash
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
cmake -S . -B $SCRATCH/boltzax_build -DCMAKE_CXX_COMPILER=g++ -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build $SCRATCH/boltzax_build -j 2
export PYTHONPATH=$PWD:$SCRATCH/boltzax_build:$PYTHONPATH
```

`-DBOLTZAX_BUILD_CUDA=OFF` builds the CPU backend alone.

## Use

```python
from boltzax.perturbations import StepGrid, Table, integrate

table = Table.from_background(lna, aH=aH, tau=tau, opacity=opacity, sound_speed2=sound_speed2, densities=densities)
grid = StepGrid.adapt(k, fiducial_table)  # once per model
result = integrate(k, table, grid, backend='cuda')  # or backend='cpu'
```
