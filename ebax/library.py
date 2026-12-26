"""Compiled solvers, called from JAX. Sources are in include/ebax, cpu and cuda."""
import jax
from ebaxlib import cpu

try:
    from ebaxlib import cuda
except ImportError:
    cuda = None

for _platform, _module in {'cpu': cpu, 'CUDA': cuda}.items():
    if _module is None: continue
    for _name in ['perturbations_standard', 'perturbations_double', 'recombination']:
        jax.ffi.register_ffi_target(f'ebax_{_name}', getattr(_module, _name)(), platform=_platform)


def call(name, shape, dtype, *args, **attributes):
    """Call a solver on the device of the computation. Under :func:`jax.vmap`, the whole batch goes to the solver at once."""
    return jax.ffi.ffi_call(f'ebax_{name}', jax.ShapeDtypeStruct(shape, dtype), vmap_method='broadcast_all')(*args, **attributes)
