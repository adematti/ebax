#pragma once
// The solvers that each backend gives to JAX.
#include <pybind11/pybind11.h>
#include "xla/ffi/api/ffi.h"
#include "ebax/contents.h"  // written by CMake: EBAX_FOR_EACH_CONTENT(DO) is DO(Minimal, minimal) DO(Base, base) ...

#define EBAX_FOR_EACH_PERTURBATIONS(DO, SUFFIX) \
  DO(perturbations_##SUFFIX##_standard) DO(perturbations_##SUFFIX##_double) \
  DO(perturbations_adjoint_##SUFFIX##_standard) DO(perturbations_adjoint_##SUFFIX##_double) \
  DO(perturbations_tangent_##SUFFIX##_standard) DO(perturbations_tangent_##SUFFIX##_double)
#define EBAX_FOR_EACH_OTHER(DO) \
  DO(recombination) DO(recombination_adjoint) DO(recombination_tangent) DO(scalar_field) DO(scalar_field_adjoint) DO(scalar_field_tangent)

#define EBAX_DECLARE(NAME) XLA_FFI_DECLARE_HANDLER_SYMBOL(ebax_##NAME);
#define EBAX_DECLARE_PERTURBATIONS(CONTENT, SUFFIX) EBAX_FOR_EACH_PERTURBATIONS(EBAX_DECLARE, SUFFIX)
EBAX_FOR_EACH_CONTENT(EBAX_DECLARE_PERTURBATIONS)
EBAX_FOR_EACH_OTHER(EBAX_DECLARE)

namespace ebax {

// To register with jax.ffi.register_ffi_target
inline pybind11::dict handlers() {
    pybind11::dict handlers;
#define EBAX_ADD(NAME) handlers[#NAME] = pybind11::capsule(reinterpret_cast<void *>(&ebax_##NAME));
#define EBAX_ADD_PERTURBATIONS(CONTENT, SUFFIX) EBAX_FOR_EACH_PERTURBATIONS(EBAX_ADD, SUFFIX)
    EBAX_FOR_EACH_CONTENT(EBAX_ADD_PERTURBATIONS)
    EBAX_FOR_EACH_OTHER(EBAX_ADD)
    return handlers;
}

}  // namespace ebax
