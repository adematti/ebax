// Python module of the CUDA backend.
#include "ebax/handlers.h"

PYBIND11_MODULE(cuda, module) {
    module.def("handlers", &ebax::handlers, "Solvers to register with jax.ffi.register_ffi_target.");
}
