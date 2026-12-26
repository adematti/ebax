#pragma once
// The solvers that each backend gives to JAX.
#include <pybind11/pybind11.h>
#include "xla/ffi/api/ffi.h"

#define EBAX_FOR_EACH_HANDLER(DO) \
    DO(perturbations_minimal_standard) DO(perturbations_minimal_double) DO(perturbations_adjoint_minimal_standard) DO(perturbations_adjoint_minimal_double) \
    DO(perturbations_extended_standard) DO(perturbations_extended_double) DO(perturbations_adjoint_extended_standard) DO(perturbations_adjoint_extended_double) \
    DO(recombination) DO(recombination_adjoint)

#define EBAX_DECLARE(NAME) XLA_FFI_DECLARE_HANDLER_SYMBOL(ebax_##NAME);
EBAX_FOR_EACH_HANDLER(EBAX_DECLARE)

namespace ebax {

// To register with jax.ffi.register_ffi_target
inline pybind11::dict handlers() {
    pybind11::dict handlers;
#define EBAX_ADD(NAME) handlers[#NAME] = pybind11::capsule(reinterpret_cast<void *>(&ebax_##NAME));
    EBAX_FOR_EACH_HANDLER(EBAX_ADD)
    return handlers;
}

}  // namespace ebax
