#pragma once
// Calls of the integration of a scalar field from JAX, see calls.h
#include "calls.h"
#include "scalar_field.h"

namespace ebax {

struct ScalarFieldInputs {
    int nbatch, nsteps, table_size;
    Times times;
    const double *parameters, *species;

    HOSTDEVICE const double *parameters_of(size_t ibatch) const {return parameters + ibatch * scalar_field::NPARAMETERS;}
    HOSTDEVICE scalar_field::Expansion expansion(size_t ibatch) const {return expansion(ibatch, species);}
    HOSTDEVICE scalar_field::Expansion expansion(size_t ibatch, const double *densities) const {
        return {densities + ibatch * table_size * scalar_field::NSPECIES, times.start, times.spacing, table_size - 1 - nsteps * scalar_field::STRIDE};
    }
    HOSTDEVICE size_t output_size() const {return scalar_field::NUNKNOWNS + (nsteps + 1) * scalar_field::NVARIABLES;}

    // The output has shape (number of steps + 2, 2). The integration ends today: the number of steps gives its start.
    template <class OutputDimensions>
    ffi::Error set(Input<double> parameters_, Input<double> species_, const OutputDimensions &output_dimensions, Times times_) {
        using namespace scalar_field;
        if (parameters_.dimensions().size() < 1 || parameters_.dimensions().back() != NPARAMETERS || species_.dimensions().size() < 2 || species_.dimensions().back() != NSPECIES
            || output_dimensions.size() < 2) return ffi::Error::InvalidArgument("unexpected shapes");
        nbatch = parameters_.element_count() / NPARAMETERS;
        table_size = species_.dimensions()[species_.dimensions().size() - 2];
        nsteps = output_dimensions[output_dimensions.size() - 2] - 2;
        if (species_.element_count() != (size_t) nbatch * table_size * NSPECIES) return ffi::Error::InvalidArgument("arrays of different batch sizes");
        if (nsteps < 2 || nsteps * STRIDE >= table_size) return ffi::Error::InvalidArgument("unexpected number of steps");
        times = times_;
        parameters = parameters_.typed_data();
        species = species_.typed_data();
        return ffi::Error::Success();
    }
};

struct ScalarFieldCall {
    ScalarFieldInputs inputs;
    double *output;

    HOSTDEVICE size_t size() const {return inputs.nbatch;}

    HOSTDEVICE void run(size_t item) const {scalar_field::integrate(inputs.parameters_of(item), inputs.expansion(item), inputs.nsteps, output + item * inputs.output_size());}
};

struct ScalarFieldTangentCall {
    ScalarFieldInputs inputs;
    const double *output, *parameters_dot, *species_dot;
    double *output_dot;

    HOSTDEVICE size_t size() const {return inputs.nbatch;}

    HOSTDEVICE void run(size_t item) const {
        const size_t first = item * inputs.output_size();
        scalar_field::integrate_tangent(inputs.parameters_of(item), parameters_dot + item * scalar_field::NPARAMETERS, inputs.expansion(item), inputs.expansion(item, species_dot), inputs.nsteps,
                                        output + first, output_dot + first);
    }
};

struct ScalarFieldAdjointCall {
    ScalarFieldInputs inputs;
    const double *output, *output_bar;
    double *parameters_bar, *species_bar, *jacobians;

    static constexpr int JACOBIAN_SIZE = scalar_field::NVARIABLES * scalar_field::NINPUTS;

    // First pass: each step, for NDIRECTIONS of its inputs
    template <int NDIRECTIONS>
    HOSTDEVICE size_t linearize_size() const {return (size_t) inputs.nbatch * inputs.nsteps * ((scalar_field::NINPUTS + NDIRECTIONS - 1) / NDIRECTIONS);}

    template <int NDIRECTIONS>
    HOSTDEVICE void linearize(size_t item) const {
        const size_t ngroups = (scalar_field::NINPUTS + NDIRECTIONS - 1) / NDIRECTIONS, step = item / ngroups, ibatch = step / inputs.nsteps;
        scalar_field::linearize_step<NDIRECTIONS>(inputs.parameters_of(ibatch), inputs.expansion(ibatch), step % inputs.nsteps, output + ibatch * inputs.output_size(),
                                                  (item % ngroups) * NDIRECTIONS, jacobians + step * JACOBIAN_SIZE);
    }

    // Second pass: each cosmology
    HOSTDEVICE size_t size() const {return inputs.nbatch;}

    HOSTDEVICE void run(size_t item) const {
        scalar_field::Adjoint{inputs.parameters_of(item), inputs.expansion(item), output + item * inputs.output_size(), jacobians + item * inputs.nsteps * JACOBIAN_SIZE,
                              parameters_bar + item * scalar_field::NPARAMETERS, species_bar + item * inputs.table_size * scalar_field::NSPECIES}
            .run(output_bar + item * inputs.output_size(), inputs.nsteps);
    }
};

template <class Launch>
ffi::Error call_scalar_field(Input<double> parameters, Input<double> species, Output<double> output, double start, double spacing, Launch launch) {
    ScalarFieldCall call;
    const ffi::Error error = call.inputs.set(parameters, species, output->dimensions(), {start, spacing});
    if (!error.success()) return error;
    if (output->element_count() != call.size() * call.inputs.output_size()) return ffi::Error::InvalidArgument("unexpected size of the output");
    call.output = output->typed_data();
    return launch(call);
}

template <class Launch>
ffi::Error call_scalar_field_tangent(Input<double> parameters, Input<double> species, Input<double> output, Input<double> parameters_dot, Input<double> species_dot, Output<double> output_dot,
                                     double start, double spacing, Launch launch) {
    ScalarFieldTangentCall call;
    const ffi::Error error = call.inputs.set(parameters, species, output.dimensions(), {start, spacing});
    if (!error.success()) return error;
    const size_t output_size = call.size() * call.inputs.output_size();
    if (output.element_count() != output_size || parameters_dot.element_count() != parameters.element_count() || species_dot.element_count() != species.element_count()
        || output_dot->element_count() != output_size) return ffi::Error::InvalidArgument("unexpected size of the output");
    call.output = output.typed_data();
    call.parameters_dot = parameters_dot.typed_data();
    call.species_dot = species_dot.typed_data();
    call.output_dot = output_dot->typed_data();
    return launch(call);
}

template <class Launch>
ffi::Error call_scalar_field_adjoint(Input<double> parameters, Input<double> species, Input<double> output, Input<double> output_bar, Output<double> parameters_bar,
                                     Output<double> species_bar, Output<double> jacobians, double start, double spacing, Launch launch) {
    ScalarFieldAdjointCall call;
    const ffi::Error error = call.inputs.set(parameters, species, output.dimensions(), {start, spacing});
    if (!error.success()) return error;
    const size_t output_size = call.size() * call.inputs.output_size();
    if (output.element_count() != output_size || output_bar.element_count() != output_size || parameters_bar->element_count() != parameters.element_count()
        || species_bar->element_count() != species.element_count() || jacobians->element_count() != call.size() * call.inputs.nsteps * ScalarFieldAdjointCall::JACOBIAN_SIZE)
        return ffi::Error::InvalidArgument("unexpected size of the output");
    call.output = output.typed_data();
    call.output_bar = output_bar.typed_data();
    call.parameters_bar = parameters_bar->typed_data();
    call.species_bar = species_bar->typed_data();
    call.jacobians = jacobians->typed_data();
    return launch(call);
}

}  // namespace ebax

// Arguments of the handlers, with the context of the backend.
#define EBAX_BIND_SCALAR_FIELD(CONTEXT) \
    ebax::ffi::Ffi::Bind() CONTEXT \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Ret<ebax::Input<double>>().Attr<double>("start").Attr<double>("spacing")
#define EBAX_BIND_SCALAR_FIELD_ADJOINT(CONTEXT) \
    ebax::ffi::Ffi::Bind() CONTEXT \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>() \
        .Ret<ebax::Input<double>>().Ret<ebax::Input<double>>().Ret<ebax::Input<double>>().Attr<double>("start").Attr<double>("spacing")
#define EBAX_BIND_SCALAR_FIELD_TANGENT(CONTEXT) \
    ebax::ffi::Ffi::Bind() CONTEXT \
        .Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>().Arg<ebax::Input<double>>() \
        .Ret<ebax::Input<double>>().Attr<double>("start").Attr<double>("spacing")
