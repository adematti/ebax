#include "ebax/calls_scalar_field.h"
#include "launch.h"

using namespace ebax;

// One thread per cosmology
template <class Call>
struct CosmologyWork {
    Call call;
    __device__ __forceinline__ void operator()(size_t item) const {call.run(item);}
};

// One thread per cosmology, step and input of the step
struct LinearizeWork {
    ScalarFieldAdjointCall call;
    __device__ __forceinline__ void operator()(size_t item) const {call.linearize<1>(item);}
};

static ffi::Error field(cudaStream_t stream, Input<double> parameters, Input<double> species, Output<double> output, double start, double spacing) {
    return call_scalar_field(parameters, species, output, start, spacing,
                             [&](const auto &call) {return launch(stream, call.size(), 32, CosmologyWork<ScalarFieldCall>{call});});
}

static ffi::Error field_tangent(cudaStream_t stream, Input<double> parameters, Input<double> species, Input<double> output, Input<double> parameters_dot, Input<double> species_dot,
                                Output<double> output_dot, double start, double spacing) {
    return call_scalar_field_tangent(parameters, species, output, parameters_dot, species_dot, output_dot, start, spacing,
                                     [&](const auto &call) {return launch(stream, call.size(), 32, CosmologyWork<ScalarFieldTangentCall>{call});});
}

static ffi::Error field_adjoint(cudaStream_t stream, Input<double> parameters, Input<double> species, Input<double> output, Input<double> output_bar, Output<double> parameters_bar,
                                Output<double> species_bar, Output<double> jacobians, double start, double spacing) {
    clear<double>(stream, species_bar);
    return call_scalar_field_adjoint(parameters, species, output, output_bar, parameters_bar, species_bar, jacobians, start, spacing, [&](const auto &call) {
        const ffi::Error error = launch(stream, call.template linearize_size<1>(), 32, LinearizeWork{call});
        return error.success() ? launch(stream, call.size(), 32, CosmologyWork<ScalarFieldAdjointCall>{call}) : error;
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(ebax_scalar_field, field, EBAX_BIND_SCALAR_FIELD(EBAX_STREAM));
XLA_FFI_DEFINE_HANDLER_SYMBOL(ebax_scalar_field_tangent, field_tangent, EBAX_BIND_SCALAR_FIELD_TANGENT(EBAX_STREAM));
XLA_FFI_DEFINE_HANDLER_SYMBOL(ebax_scalar_field_adjoint, field_adjoint, EBAX_BIND_SCALAR_FIELD_ADJOINT(EBAX_STREAM));
