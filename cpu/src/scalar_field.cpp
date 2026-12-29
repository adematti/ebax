#include "ebax/calls_scalar_field.h"
#include "loop.h"

using namespace ebax;

static ffi::Error field(Input<double> parameters, Input<double> species, Output<double> output, double start, double spacing) {
    return call_scalar_field(parameters, species, output, start, spacing, [](const auto &call) {
        return parallel_for(call.size(), [&](size_t item) {call.run(item);});
    });
}

static ffi::Error field_tangent(Input<double> parameters, Input<double> species, Input<double> output, Input<double> parameters_dot, Input<double> species_dot, Output<double> output_dot,
                                double start, double spacing) {
    return call_scalar_field_tangent(parameters, species, output, parameters_dot, species_dot, output_dot, start, spacing, [](const auto &call) {
        return parallel_for(call.size(), [&](size_t item) {call.run(item);});
    });
}

static ffi::Error field_adjoint(Input<double> parameters, Input<double> species, Input<double> output, Input<double> output_bar, Output<double> parameters_bar,
                                Output<double> species_bar, Output<double> jacobians, double start, double spacing) {
    clear<double>(species_bar);
    return call_scalar_field_adjoint(parameters, species, output, output_bar, parameters_bar, species_bar, jacobians, start, spacing, [](const auto &call) {
        constexpr int NDIRECTIONS = scalar_field::NINPUTS;  // all at once, with vector instructions
        parallel_for(call.template linearize_size<NDIRECTIONS>(), [&](size_t item) {call.template linearize<NDIRECTIONS>(item);});
        return parallel_for(call.size(), [&](size_t item) {call.run(item);});
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(ebax_scalar_field, field, EBAX_BIND_SCALAR_FIELD());
XLA_FFI_DEFINE_HANDLER_SYMBOL(ebax_scalar_field_tangent, field_tangent, EBAX_BIND_SCALAR_FIELD_TANGENT());
XLA_FFI_DEFINE_HANDLER_SYMBOL(ebax_scalar_field_adjoint, field_adjoint, EBAX_BIND_SCALAR_FIELD_ADJOINT());
