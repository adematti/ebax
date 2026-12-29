#pragma once
// Calls of the integration of the perturbations from JAX, see calls.h
#include "adjoint.h"
#include "calls.h"
#include "tangent.h"

namespace ebax {

template <typename StoredType, class ContentType, int DOUBLE_PHASES>
struct PerturbationsInputs {
    using Stored = StoredType;
    using Content = ContentType;
    using Integration = Mode<Stored, Content, DOUBLE_PHASES>;
    using Adjoint = AdjointMode<Stored, Content, DOUBLE_PHASES>;
    using Tangent = TangentMode<Stored, Content, DOUBLE_PHASES>;
    static constexpr int NCOEFFICIENTS = Content::NCOEFFICIENTS, STATE_SIZE = Integration::STATE_SIZE, STEP_NOUTPUTS = Integration::STEP_NOUTPUTS;

    int nbatch, nmodes, max_steps, table_size;
    Times times;
    const double *k, *x_start, *initial, *step_ends;
    const Stored *values, *slopes;
    const int *phase_ends;

    // Work items are sorted by wavenumber, from the largest, which takes the most steps: threads next to each other take the same steps.
    HOSTDEVICE size_t size() const {return (size_t) nbatch * nmodes;}
    HOSTDEVICE size_t batch(size_t item) const {return item % nbatch;}
    HOSTDEVICE size_t row(size_t item) const {return batch(item) * nmodes + nmodes - 1 - item / nbatch;}
    HOSTDEVICE size_t table_offset(size_t item) const {return batch(item) * table_size * NCOEFFICIENTS;}
    HOSTDEVICE Integration mode(size_t item) const {
        const size_t offset = table_offset(item), mode_row = row(item);
        return {k[mode_row], {values + offset, slopes + offset, times.start, times.spacing, table_size}, x_start[mode_row], step_ends + mode_row * max_steps,
                phase_ends + mode_row * NPHASES};
    }

    ffi::Error set(Input<double> k_, Input<Stored> values_, Input<Stored> slopes_, Input<double> x_start_, Input<double> initial_, Input<double> step_ends_,
                   Input<int32_t> phase_ends_, Times times_) {
        const auto k_shape = k_.dimensions(), table_shape = values_.dimensions(), steps_shape = step_ends_.dimensions();
        if (k_shape.size() < 1 || table_shape.size() < 2 || steps_shape.size() < 2 || table_shape.back() != NCOEFFICIENTS)
            return ffi::Error::InvalidArgument("unexpected shapes");
        nmodes = k_shape.back();
        nbatch = k_.element_count() / nmodes;
        max_steps = steps_shape.back();
        table_size = table_shape[table_shape.size() - 2];
        if (values_.element_count() != (size_t) nbatch * table_size * NCOEFFICIENTS || slopes_.element_count() != values_.element_count()
            || x_start_.element_count() != size() || initial_.element_count() != size() * STATE_SIZE || step_ends_.element_count() != size() * max_steps
            || phase_ends_.element_count() != size() * NPHASES)
            return ffi::Error::InvalidArgument("arrays of different batch sizes");
        times = times_;
        k = k_.typed_data();
        values = values_.typed_data();
        slopes = slopes_.typed_data();
        x_start = x_start_.typed_data();
        initial = initial_.typed_data();
        step_ends = step_ends_.typed_data();
        phase_ends = phase_ends_.typed_data();
        return ffi::Error::Success();
    }
};

template <class Inputs>
struct PerturbationsCall {
    using Stored = typename Inputs::Stored;
    static constexpr int STATE_SIZE = Inputs::STATE_SIZE, STEP_NOUTPUTS = Inputs::STEP_NOUTPUTS;
    Inputs inputs;
    Stored *output;
    double *trajectory;  // may have no element, when the gradient is not needed

    HOSTDEVICE size_t size() const {return inputs.size();}

    HOSTDEVICE void run(size_t item) const {
        const size_t row = inputs.row(item), first = row * inputs.max_steps;
        inputs.mode(item).integrate(inputs.initial + row * STATE_SIZE, output + first * STEP_NOUTPUTS, trajectory == nullptr ? nullptr : trajectory + first * STATE_SIZE);
    }

    ffi::Error set(Output<Stored> output_, Output<double> trajectory_) {
        const size_t nrows = size() * inputs.max_steps;
        if (output_->element_count() != nrows * STEP_NOUTPUTS || (trajectory_->element_count() != 0 && trajectory_->element_count() != nrows * STATE_SIZE))
            return ffi::Error::InvalidArgument("unexpected size of the output");
        output = output_->typed_data();
        trajectory = trajectory_->element_count() == 0 ? nullptr : trajectory_->typed_data();
        return ffi::Error::Success();
    }
};

template <class Inputs>
struct PerturbationsAdjointCall {
    using Stored = typename Inputs::Stored;
    static constexpr int STATE_SIZE = Inputs::STATE_SIZE, STEP_NOUTPUTS = Inputs::STEP_NOUTPUTS;
    Inputs inputs;
    const double *trajectory;
    const Stored *output_bar;
    Stored *values_bar, *slopes_bar;
    double *initial_bar, *trajectory_bar;

    HOSTDEVICE size_t size() const {return inputs.size();}

    HOSTDEVICE typename Inputs::Adjoint mode(size_t item) const {
        const size_t offset = inputs.table_offset(item), first = inputs.row(item) * inputs.max_steps;
        return {inputs.mode(item), trajectory + first * STATE_SIZE, output_bar + first * STEP_NOUTPUTS, values_bar + offset, slopes_bar + offset, trajectory_bar + first * STATE_SIZE};
    }

    template <bool WITH_TABLE>
    HOSTDEVICE void run(size_t item) const {mode(item).template run<WITH_TABLE>(initial_bar + inputs.row(item) * STATE_SIZE);}

    // Second pass: each step. Threads next to each other do the same step of different wavenumbers.
    HOSTDEVICE size_t steps_size() const {return size() * inputs.max_steps;}

    HOSTDEVICE void run_step(size_t item) const {mode(item % size()).run_step(item / size());}

    ffi::Error set(Input<double> trajectory_, Input<Stored> output_bar_, Output<Stored> values_bar_, Output<Stored> slopes_bar_, Output<double> initial_bar_,
                   Output<double> trajectory_bar_) {
        const size_t nrows = size() * inputs.max_steps, table_size = (size_t) inputs.nbatch * inputs.table_size * Inputs::NCOEFFICIENTS;
        if (trajectory_.element_count() != nrows * STATE_SIZE || output_bar_.element_count() != nrows * STEP_NOUTPUTS || values_bar_->element_count() != table_size
            || slopes_bar_->element_count() != table_size || initial_bar_->element_count() != size() * STATE_SIZE || trajectory_bar_->element_count() != nrows * STATE_SIZE)
            return ffi::Error::InvalidArgument("unexpected size of the output");
        trajectory = trajectory_.typed_data();
        output_bar = output_bar_.typed_data();
        values_bar = values_bar_->typed_data();
        slopes_bar = slopes_bar_->typed_data();
        initial_bar = initial_bar_->typed_data();
        trajectory_bar = trajectory_bar_->typed_data();
        return ffi::Error::Success();
    }
};

template <class Inputs>
struct PerturbationsTangentCall {
    using Stored = typename Inputs::Stored;
    static constexpr int STATE_SIZE = Inputs::STATE_SIZE, STEP_NOUTPUTS = Inputs::STEP_NOUTPUTS;
    Inputs inputs;
    const Stored *values_dot, *slopes_dot;
    const double *initial_dot;
    Stored *output_dot;

    HOSTDEVICE size_t size() const {return inputs.size();}

    HOSTDEVICE void run(size_t item) const {
        const size_t row = inputs.row(item), offset = inputs.table_offset(item);
        typename Inputs::Tangent(inputs.mode(item), values_dot + offset, slopes_dot + offset, output_dot + row * inputs.max_steps * STEP_NOUTPUTS)
            .run(inputs.initial + row * STATE_SIZE, initial_dot + row * STATE_SIZE);
    }

    ffi::Error set(Input<Stored> values_dot_, Input<Stored> slopes_dot_, Input<double> initial_dot_, Output<Stored> output_dot_) {
        const size_t table_size = (size_t) inputs.nbatch * inputs.table_size * Inputs::NCOEFFICIENTS;
        if (values_dot_.element_count() != table_size || slopes_dot_.element_count() != table_size || initial_dot_.element_count() != size() * STATE_SIZE)
            return ffi::Error::InvalidArgument("arrays of different batch sizes");
        if (output_dot_->element_count() != size() * inputs.max_steps * STEP_NOUTPUTS) return ffi::Error::InvalidArgument("unexpected size of the output");
        values_dot = values_dot_.typed_data();
        slopes_dot = slopes_dot_.typed_data();
        initial_dot = initial_dot_.typed_data();
        output_dot = output_dot_->typed_data();
        return ffi::Error::Success();
    }
};

// Checks the arrays, then runs the loop of the backend.
template <class Inputs, typename Stored = typename Inputs::Stored, class Launch>
ffi::Error call_perturbations(Input<double> k, Input<Stored> values, Input<Stored> slopes, Input<double> x_start, Input<double> initial, Input<double> step_ends,
                              Input<int32_t> phase_ends, Output<Stored> output, Output<double> trajectory, double start, double spacing, Launch launch) {
    PerturbationsCall<Inputs> call;
    ffi::Error error = call.inputs.set(k, values, slopes, x_start, initial, step_ends, phase_ends, {start, spacing});
    if (error.success()) error = call.set(output, trajectory);
    return error.success() ? launch(call) : error;
}

template <class Inputs, typename Stored = typename Inputs::Stored, class Launch>
ffi::Error call_perturbations_adjoint(Input<double> k, Input<Stored> values, Input<Stored> slopes, Input<double> x_start, Input<double> initial,
                                      Input<double> step_ends, Input<int32_t> phase_ends, Input<double> trajectory, Input<Stored> output_bar,
                                      Output<Stored> values_bar, Output<Stored> slopes_bar, Output<double> initial_bar, Output<double> trajectory_bar,
                                      double start, double spacing, Launch launch) {
    PerturbationsAdjointCall<Inputs> call;
    ffi::Error error = call.inputs.set(k, values, slopes, x_start, initial, step_ends, phase_ends, {start, spacing});
    if (error.success()) error = call.set(trajectory, output_bar, values_bar, slopes_bar, initial_bar, trajectory_bar);
    return error.success() ? launch(call) : error;
}

template <class Inputs, typename Stored = typename Inputs::Stored, class Launch>
ffi::Error call_perturbations_tangent(Input<double> k, Input<Stored> values, Input<Stored> slopes, Input<double> x_start, Input<double> initial, Input<double> step_ends,
                                      Input<int32_t> phase_ends, Input<Stored> values_dot, Input<Stored> slopes_dot, Input<double> initial_dot, Output<Stored> output_dot,
                                      double start, double spacing, Launch launch) {
    PerturbationsTangentCall<Inputs> call;
    ffi::Error error = call.inputs.set(k, values, slopes, x_start, initial, step_ends, phase_ends, {start, spacing});
    if (error.success()) error = call.set(values_dot, slopes_dot, initial_dot, output_dot);
    return error.success() ? launch(call) : error;
}

// The files of the perturbations are compiled once for each content of the universe, a struct of content.h, and each precision. The standard precision is double
// in a few phases, see PHASES_IN_DOUBLE, and single in the others.
#ifdef EBAX_CONTENT
#define EBAX_JOIN(NAME, SUFFIX) ebax_##NAME##_##SUFFIX
#define EBAX_EXPAND(NAME, SUFFIX) EBAX_JOIN(NAME, SUFFIX)
#define EBAX_NAME(NAME) EBAX_EXPAND(NAME, EBAX_SUFFIX)
#if EBAX_DOUBLE
using Stored = double;
constexpr int DOUBLE_PHASES = 0;
#else
using Stored = float;
constexpr int DOUBLE_PHASES = PHASES_IN_DOUBLE<EBAX_CONTENT>;
#endif
using Inputs = PerturbationsInputs<Stored, EBAX_CONTENT, DOUBLE_PHASES>;
#endif

}  // namespace ebax

// Arguments of the handlers, with the context of the backend.
#define EBAX_BIND_PERTURBATIONS(CONTEXT) \
    ebax::ffi::Ffi::Bind() CONTEXT \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<ebax::Stored>>().Arg<ebax::Input<ebax::Stored>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>() \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<int32_t>>() \
        .Ret<ebax::Input<ebax::Stored>>().Ret<ebax::Input<double>>().Attr<double>("start").Attr<double>("spacing")
#define EBAX_BIND_PERTURBATIONS_ADJOINT(CONTEXT) \
    ebax::ffi::Ffi::Bind() CONTEXT \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<ebax::Stored>>().Arg<ebax::Input<ebax::Stored>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>() \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<int32_t>>().Arg<ebax::Input<double>>().Arg<ebax::Input<ebax::Stored>>() \
        .Ret<ebax::Input<ebax::Stored>>().Ret<ebax::Input<ebax::Stored>>().Ret<ebax::Input<double>>().Ret<ebax::Input<double>>() \
        .Attr<double>("start").Attr<double>("spacing")
#define EBAX_BIND_PERTURBATIONS_TANGENT(CONTEXT) \
    ebax::ffi::Ffi::Bind() CONTEXT \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<ebax::Stored>>().Arg<ebax::Input<ebax::Stored>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>() \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<int32_t>>().Arg<ebax::Input<ebax::Stored>>().Arg<ebax::Input<ebax::Stored>>().Arg<ebax::Input<double>>() \
        .Ret<ebax::Input<ebax::Stored>>().Attr<double>("start").Attr<double>("spacing")
