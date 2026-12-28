#include "ebax/calls_recombination.h"
#include "loop.h"

using namespace ebax;

static ffi::Error history(Input<double> parameters, Input<double> aH, Input<double> step_ends, Output<double> output, double start, double spacing) {
    return call_recombination(parameters, aH, step_ends, output, start, spacing, [](const auto &call) {
        return parallel_for(call.size(), [&](size_t item) {call.run(item);});
    });
}

static ffi::Error history_adjoint(Input<double> parameters, Input<double> aH, Input<double> step_ends, Input<double> history, Input<double> output_bar,
                                  Output<double> parameters_bar, Output<double> aH_bar, Output<double> jacobians, double start, double spacing) {
    clear<double>(aH_bar);
    return call_recombination_adjoint(parameters, aH, step_ends, history, output_bar, parameters_bar, aH_bar, jacobians, start, spacing, [](const auto &call) {
        constexpr int NDIRECTIONS = recombination::NINPUTS;  // all at once, with vector instructions
        parallel_for(call.template linearize_size<NDIRECTIONS>(), [&](size_t item) {call.template linearize<NDIRECTIONS>(item);});
        return parallel_for(call.size(), [&](size_t item) {call.run(item);});
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(ebax_recombination, history, EBAX_BIND_RECOMBINATION());
XLA_FFI_DEFINE_HANDLER_SYMBOL(ebax_recombination_adjoint, history_adjoint, EBAX_BIND_RECOMBINATION_ADJOINT());
