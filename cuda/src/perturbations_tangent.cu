#include "ebax/calls_perturbations.h"
#include "launch.h"

using namespace ebax;

struct WavenumberWork {
    PerturbationsTangentCall<Inputs> call;
    __device__ __forceinline__ void operator()(size_t item) const {call.run(item);}
};

static ffi::Error perturbations_tangent(cudaStream_t stream, Input<double> k, Input<Stored> values, Input<Stored> slopes, Input<double> x_start, Input<double> initial,
                                        Input<double> step_ends, Input<int32_t> phase_ends, Input<Stored> values_dot, Input<Stored> slopes_dot, Input<double> initial_dot,
                                        Output<Stored> output_dot, double start, double spacing) {
    return call_perturbations_tangent<Inputs>(k, values, slopes, x_start, initial, step_ends, phase_ends, values_dot, slopes_dot, initial_dot, output_dot, start, spacing,
                                              [&](const auto &call) {return launch(stream, call.size(), wavenumbers_per_block(call), WavenumberWork{call});});
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(EBAX_NAME(perturbations_tangent), perturbations_tangent, EBAX_BIND_PERTURBATIONS_TANGENT(EBAX_STREAM));
