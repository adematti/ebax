#include "ebax/calls_perturbations.h"
#include "launch.h"

using namespace ebax;

struct WavenumberWork {
    PerturbationsCall<Inputs> call;
    __device__ __forceinline__ void operator()(size_t item) const {call.run(item);}
};

static ffi::Error perturbations(cudaStream_t stream, Input<double> k, Input<Stored> values, Input<Stored> slopes, Input<double> x_start, Input<double> initial,
                                Input<double> step_ends, Input<int32_t> phase_ends, Output<Stored> output, Output<double> trajectory, double start, double spacing) {
    return call_perturbations<Inputs>(k, values, slopes, x_start, initial, step_ends, phase_ends, output, trajectory, start, spacing,
                                      [&](const auto &call) {return launch(stream, call.size(), wavenumbers_per_block(call), WavenumberWork{call});});
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(EBAX_NAME(perturbations), perturbations, EBAX_BIND_PERTURBATIONS(EBAX_STREAM));
