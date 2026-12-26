#include "launch.h"

using namespace ebax;

static ffi::Error perturbations_adjoint(cudaStream_t stream, Input<double> k, Input<Stored> values, Input<Stored> slopes, Input<double> x_start, Input<double> initial,
                                        Input<double> step_ends, Input<int32_t> phase_ends, Input<double> trajectory, Input<Stored> output_bar,
                                        Output<Stored> values_bar, Output<Stored> slopes_bar, Output<double> initial_bar, double start, double spacing) {
    clear<Stored>(stream, values_bar);
    clear<Stored>(stream, slopes_bar);
    return call_perturbations_adjoint<Stored>(k, values, slopes, x_start, initial, step_ends, phase_ends, trajectory, output_bar, values_bar, slopes_bar, initial_bar,
                                              start, spacing, [&](const auto &call) {return launch_wavenumbers<DOUBLE_PHASES>(stream, call);});
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(EBAX_NAME(perturbations_adjoint), perturbations_adjoint, EBAX_BIND_PERTURBATIONS_ADJOINT(EBAX_STREAM));
