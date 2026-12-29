#pragma once
// Calls of the integration of the recombination history from JAX, see calls.h
#include "calls.h"
#include "recombination.h"

namespace ebax {

struct RecombinationInputs {
    int nbatch, nsteps, table_size;
    Times times;
    const double *parameters, *aH, *step_ends;  // step_ends starts with the beginning of the first step

    HOSTDEVICE const double *steps(size_t ibatch) const {return step_ends + ibatch * (nsteps + 1);}
    HOSTDEVICE recombination::Expansion expansion(size_t ibatch) const {return {aH + ibatch * table_size, times.start, times.spacing, table_size};}

    ffi::Error set(Input<double> parameters_, Input<double> aH_, Input<double> step_ends_, Times times_) {
        using recombination::NPARAMETERS;
        if (parameters_.dimensions().size() < 1 || parameters_.dimensions().back() != NPARAMETERS || aH_.dimensions().size() < 1 || step_ends_.dimensions().size() < 1)
            return ffi::Error::InvalidArgument("unexpected shapes");
        nbatch = parameters_.element_count() / NPARAMETERS;
        nsteps = step_ends_.dimensions().back() - 1;
        table_size = aH_.dimensions().back();
        if (aH_.element_count() != (size_t) nbatch * table_size || step_ends_.element_count() != (size_t) nbatch * (nsteps + 1))
            return ffi::Error::InvalidArgument("arrays of different batch sizes");
        times = times_;
        parameters = parameters_.typed_data();
        aH = aH_.typed_data();
        step_ends = step_ends_.typed_data();
        return ffi::Error::Success();
    }
};

struct RecombinationCall {
    RecombinationInputs inputs;
    double *output;

    HOSTDEVICE size_t size() const {return inputs.nbatch;}

    HOSTDEVICE void run(size_t item) const {
        const double *row = inputs.parameters + item * recombination::NPARAMETERS, *steps = inputs.steps(item);
        recombination::integrate<double>({row[0], row[1], row[2]}, inputs.expansion(item), steps + 1, inputs.nsteps, steps[0],
                                         output + item * (inputs.nsteps + 1) * recombination::NOUTPUTS);
    }

    ffi::Error set(Output<double> output_) {
        if (output_->element_count() != size() * (inputs.nsteps + 1) * recombination::NOUTPUTS) return ffi::Error::InvalidArgument("unexpected size of the output");
        output = output_->typed_data();
        return ffi::Error::Success();
    }
};

struct RecombinationTangentCall {
    RecombinationInputs inputs;
    const double *parameters_dot, *aH_dot;
    double *output_dot;

    HOSTDEVICE size_t size() const {return inputs.nbatch;}

    HOSTDEVICE void run(size_t item) const {
        using namespace recombination;
        const double *row = inputs.parameters + item * NPARAMETERS, *row_dot = parameters_dot + item * NPARAMETERS, *steps = inputs.steps(item);
        const Expansion expansion = inputs.expansion(item), tangent = {aH_dot + item * inputs.table_size, expansion.start, expansion.spacing, expansion.size};
        integrate<Dual<1>>({directed(row[0], row_dot[0]), directed(row[1], row_dot[1]), directed(row[2], row_dot[2])}, DirectedExpansion{expansion, tangent}, steps + 1, inputs.nsteps,
                           steps[0], output_dot + item * (inputs.nsteps + 1) * recombination::NOUTPUTS);
    }

    ffi::Error set(Input<double> parameters_dot_, Input<double> aH_dot_, Output<double> output_dot_) {
        if (parameters_dot_.element_count() != size() * recombination::NPARAMETERS || aH_dot_.element_count() != size() * inputs.table_size)
            return ffi::Error::InvalidArgument("arrays of different batch sizes");
        if (output_dot_->element_count() != size() * (inputs.nsteps + 1) * recombination::NOUTPUTS) return ffi::Error::InvalidArgument("unexpected size of the output");
        parameters_dot = parameters_dot_.typed_data();
        aH_dot = aH_dot_.typed_data();
        output_dot = output_dot_->typed_data();
        return ffi::Error::Success();
    }
};

struct RecombinationAdjointCall {
    RecombinationInputs inputs;
    const double *history, *output_bar;
    double *parameters_bar, *aH_bar, *jacobians;

    // First pass: each step, for NDIRECTIONS of its inputs
    template <int NDIRECTIONS>
    HOSTDEVICE size_t linearize_size() const {return (size_t) inputs.nbatch * inputs.nsteps * ((recombination::NINPUTS + NDIRECTIONS - 1) / NDIRECTIONS);}

    template <int NDIRECTIONS>
    HOSTDEVICE void linearize(size_t item) const {
        using namespace recombination;
        const size_t ngroups = (NINPUTS + NDIRECTIONS - 1) / NDIRECTIONS, step = item / ngroups, ibatch = step / inputs.nsteps, istep = step % inputs.nsteps;
        const double *steps = inputs.steps(ibatch) + istep;
        linearize_step<NDIRECTIONS>(inputs.parameters + ibatch * NPARAMETERS, inputs.expansion(ibatch), steps[0], steps[1] - steps[0],
                                    history + (ibatch * (inputs.nsteps + 1) + istep) * recombination::NOUTPUTS, (item % ngroups) * NDIRECTIONS,
                                    jacobians + step * recombination::NOUTPUTS * NINPUTS);
    }

    // Second pass: each cosmology
    HOSTDEVICE size_t size() const {return inputs.nbatch;}

    HOSTDEVICE void run(size_t item) const {
        using namespace recombination;
        const double *steps = inputs.steps(item);
        double *row = aH_bar + item * inputs.table_size;
        integrate_adjoint(inputs.parameters + item * NPARAMETERS, inputs.expansion(item), steps + 1, inputs.nsteps, steps[0],
                          jacobians + item * inputs.nsteps * recombination::NOUTPUTS * NINPUTS, output_bar + item * (inputs.nsteps + 1) * recombination::NOUTPUTS,
                          parameters_bar + item * NPARAMETERS, row);
    }

    ffi::Error set(Input<double> history_, Input<double> output_bar_, Output<double> parameters_bar_, Output<double> aH_bar_, Output<double> jacobians_) {
        using namespace recombination;
        const size_t nbatch = inputs.nbatch, output_size = nbatch * (inputs.nsteps + 1) * recombination::NOUTPUTS;
        if (history_.element_count() != output_size || output_bar_.element_count() != output_size || parameters_bar_->element_count() != nbatch * NPARAMETERS
            || aH_bar_->element_count() != nbatch * inputs.table_size || jacobians_->element_count() != nbatch * inputs.nsteps * recombination::NOUTPUTS * NINPUTS)
            return ffi::Error::InvalidArgument("unexpected size of the output");
        history = history_.typed_data();
        output_bar = output_bar_.typed_data();
        parameters_bar = parameters_bar_->typed_data();
        aH_bar = aH_bar_->typed_data();
        jacobians = jacobians_->typed_data();
        return ffi::Error::Success();
    }
};

template <class Launch>
ffi::Error call_recombination(Input<double> parameters, Input<double> aH, Input<double> step_ends, Output<double> output, double start, double spacing, Launch launch) {
    RecombinationCall call;
    ffi::Error error = call.inputs.set(parameters, aH, step_ends, {start, spacing});
    if (error.success()) error = call.set(output);
    return error.success() ? launch(call) : error;
}

template <class Launch>
ffi::Error call_recombination_tangent(Input<double> parameters, Input<double> aH, Input<double> step_ends, Input<double> parameters_dot, Input<double> aH_dot, Output<double> output_dot,
                                      double start, double spacing, Launch launch) {
    RecombinationTangentCall call;
    ffi::Error error = call.inputs.set(parameters, aH, step_ends, {start, spacing});
    if (error.success()) error = call.set(parameters_dot, aH_dot, output_dot);
    return error.success() ? launch(call) : error;
}

template <class Launch>
ffi::Error call_recombination_adjoint(Input<double> parameters, Input<double> aH, Input<double> step_ends, Input<double> history, Input<double> output_bar,
                                      Output<double> parameters_bar, Output<double> aH_bar, Output<double> jacobians, double start, double spacing, Launch launch) {
    RecombinationAdjointCall call;
    ffi::Error error = call.inputs.set(parameters, aH, step_ends, {start, spacing});
    if (error.success()) error = call.set(history, output_bar, parameters_bar, aH_bar, jacobians);
    return error.success() ? launch(call) : error;
}

}  // namespace ebax

// Arguments of the handlers, with the context of the backend.
#define EBAX_BIND_RECOMBINATION(CONTEXT) \
    ebax::ffi::Ffi::Bind() CONTEXT \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>() \
        .Ret<ebax::Input<double>>().Attr<double>("start").Attr<double>("spacing")
#define EBAX_BIND_RECOMBINATION_ADJOINT(CONTEXT) \
    ebax::ffi::Ffi::Bind() CONTEXT \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>() \
        .Ret<ebax::Input<double>>().Ret<ebax::Input<double>>().Ret<ebax::Input<double>>().Attr<double>("start").Attr<double>("spacing")
#define EBAX_BIND_RECOMBINATION_TANGENT(CONTEXT) \
    ebax::ffi::Ffi::Bind() CONTEXT \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>() \
        .Ret<ebax::Input<double>>().Attr<double>("start").Attr<double>("spacing")
