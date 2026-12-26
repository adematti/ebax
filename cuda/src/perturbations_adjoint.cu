#include "launch.h"

using namespace ebax;

// One thread per wavenumber: the sweep from the last step to the first one
struct SweepWork {
    PerturbationsAdjointCall<Stored> call;
    __device__ __forceinline__ void operator()(size_t item) const {call.template run<false, DOUBLE_PHASES>(item);}
};

// One thread per wavenumber and step: the derivatives with respect to the table
struct StepWork {
    PerturbationsAdjointCall<Stored> call;
    __device__ __forceinline__ void operator()(size_t item) const {call.template run_step<DOUBLE_PHASES>(item);}
};

static ffi::Error perturbations_adjoint(cudaStream_t stream, Input<double> k, Input<Stored> values, Input<Stored> slopes, Input<double> x_start, Input<double> initial,
                                        Input<double> step_ends, Input<int32_t> phase_ends, Input<double> trajectory, Input<Stored> output_bar,
                                        Output<Stored> values_bar, Output<Stored> slopes_bar, Output<double> initial_bar, Output<double> trajectory_bar,
                                        double start, double spacing) {
    clear<Stored>(stream, values_bar);
    clear<Stored>(stream, slopes_bar);
    return call_perturbations_adjoint<Stored>(k, values, slopes, x_start, initial, step_ends, phase_ends, trajectory, output_bar, values_bar, slopes_bar, initial_bar,
                                              trajectory_bar, start, spacing, [&](const auto &call) {
        const ffi::Error error = launch(stream, call.size(), wavenumbers_per_block(call), SweepWork{call});
        return error.success() ? launch(stream, call.steps_size(), 128, StepWork{call}) : error;
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(EBAX_NAME(perturbations_adjoint), perturbations_adjoint, EBAX_BIND_PERTURBATIONS_ADJOINT(EBAX_STREAM));
