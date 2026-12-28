#pragma once
// Calls from JAX: the arrays of a batch of cosmologies, and the work of one thread, are in calls_perturbations.h, calls_recombination.h and calls_scalar_field.h. The handlers of cpu/ and cuda/
// only differ in the way they loop over threads. All arrays have the batch dimensions first.
#include <type_traits>
#include "xla/ffi/api/ffi.h"
#include "common.h"

namespace ebax {

namespace ffi = xla::ffi;
template <typename Element> constexpr ffi::DataType DTYPE = std::is_same<Element, float>::value ? ffi::DataType::F32 : (std::is_same<Element, double>::value ? ffi::DataType::F64 : ffi::DataType::S32);
template <typename Element> using Input = ffi::Buffer<DTYPE<Element>>;
template <typename Element> using Output = ffi::ResultBuffer<DTYPE<Element>>;

struct Times {
    double start, spacing;  // of the grid of ln(a)
};

}  // namespace ebax
