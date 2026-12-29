#include "ebax/calls_recombination.h"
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
    RecombinationAdjointCall call;
    __device__ __forceinline__ void operator()(size_t item) const {call.linearize<1>(item);}
};

static ffi::Error history(cudaStream_t stream, Input<double> parameters, Input<double> aH, Input<double> step_ends, Output<double> output,
                          double start, double spacing) {
    return call_recombination(parameters, aH, step_ends, output, start, spacing,
                              [&](const auto &call) {return launch(stream, call.size(), 32, CosmologyWork<RecombinationCall>{call});});
}

static ffi::Error history_tangent(cudaStream_t stream, Input<double> parameters, Input<double> aH, Input<double> step_ends, Input<double> parameters_dot, Input<double> aH_dot,
                                  Output<double> output_dot, double start, double spacing) {
    return call_recombination_tangent(parameters, aH, step_ends, parameters_dot, aH_dot, output_dot, start, spacing,
                                      [&](const auto &call) {return launch(stream, call.size(), 32, CosmologyWork<RecombinationTangentCall>{call});});
}

static ffi::Error history_adjoint(cudaStream_t stream, Input<double> parameters, Input<double> aH, Input<double> step_ends, Input<double> history,
                                  Input<double> output_bar, Output<double> parameters_bar, Output<double> aH_bar, Output<double> jacobians,
                                  double start, double spacing) {
    clear<double>(stream, aH_bar);
    return call_recombination_adjoint(parameters, aH, step_ends, history, output_bar, parameters_bar, aH_bar, jacobians, start, spacing, [&](const auto &call) {
        const ffi::Error error = launch(stream, call.template linearize_size<1>(), 32, LinearizeWork{call});
        return error.success() ? launch(stream, call.size(), 32, CosmologyWork<RecombinationAdjointCall>{call}) : error;
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(ebax_recombination, history, EBAX_BIND_RECOMBINATION(EBAX_STREAM));
XLA_FFI_DEFINE_HANDLER_SYMBOL(ebax_recombination_tangent, history_tangent, EBAX_BIND_RECOMBINATION_TANGENT(EBAX_STREAM));
XLA_FFI_DEFINE_HANDLER_SYMBOL(ebax_recombination_adjoint, history_adjoint, EBAX_BIND_RECOMBINATION_ADJOINT(EBAX_STREAM));
