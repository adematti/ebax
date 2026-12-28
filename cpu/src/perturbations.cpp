#include "ebax/calls_perturbations.h"
#include "loop.h"

using namespace ebax;

static ffi::Error perturbations(Input<double> k, Input<Stored> values, Input<Stored> slopes, Input<double> x_start, Input<double> initial, Input<double> step_ends,
                                Input<int32_t> phase_ends, Output<Stored> output, Output<double> trajectory, double start, double spacing) {
    return call_perturbations<Inputs>(k, values, slopes, x_start, initial, step_ends, phase_ends, output, trajectory, start, spacing, [](const auto &call) {
        return parallel_for(call.size(), [&](size_t item) {call.run(item);});
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(EBAX_NAME(perturbations), perturbations, EBAX_BIND_PERTURBATIONS());
