#pragma once
// Calls from JAX: the arrays of a batch of cosmologies, and the work of one thread. The handlers of cpu/ and cuda/ only differ in the way
// they loop over threads.
#include <stdexcept>
#include "xla/ffi/api/ffi.h"
#include "integrate.h"
#include "recombination.h"

namespace ebax {

namespace ffi = xla::ffi;
template <typename Real> constexpr ffi::DataType DTYPE = std::is_same<Real, float>::value ? ffi::DataType::F32 : ffi::DataType::F64;

// All arrays have the batch dimensions first.
template <typename Stored>
struct PerturbationsCall {
    int nbatch, nmodes, max_steps, table_size;
    double start, spacing;
    const double *k, *x_start, *initial, *step_ends;
    const Stored *values, *slopes;
    const int *phase_ends;
    Stored *output;

    HOSTDEVICE size_t size() const {return (size_t) nbatch * nmodes;}

    // Work items are sorted by wavenumber, from the largest, which takes the most steps: threads next to each other take the same steps.
    template <int DOUBLE_PHASES>
    HOSTDEVICE void run(size_t item) const {
        const size_t ibatch = item % nbatch, imode = nmodes - 1 - item / nbatch, row = ibatch * nmodes + imode;
        const Table<Stored> table = {values + ibatch * table_size * NCOLUMNS, slopes + ibatch * table_size * NCOLUMNS, start, spacing, table_size};
        integrate_mode<DOUBLE_PHASES>(k[row], table, x_start[row], initial + row * STATE_SIZE, step_ends + row * max_steps,
                                      phase_ends + row * NPHASES, output + row * (max_steps + 1) * NOUTPUTS);
    }
};

template <typename Stored>
ffi::Error make_call(ffi::Buffer<ffi::F64> k, ffi::Buffer<DTYPE<Stored>> values, ffi::Buffer<DTYPE<Stored>> slopes, ffi::Buffer<ffi::F64> x_start,
                     ffi::Buffer<ffi::F64> initial, ffi::Buffer<ffi::F64> step_ends, ffi::Buffer<ffi::S32> phase_ends,
                     ffi::ResultBuffer<DTYPE<Stored>> output, double start, double spacing, PerturbationsCall<Stored> &call) {
    const auto k_shape = k.dimensions(), table_shape = values.dimensions(), steps_shape = step_ends.dimensions();
    if (k_shape.size() < 1 || table_shape.size() < 2 || steps_shape.size() < 2 || table_shape.back() != NCOLUMNS)
        return ffi::Error::InvalidArgument("unexpected shapes");
    call.nmodes = k_shape.back();
    call.nbatch = k.element_count() / call.nmodes;
    call.max_steps = steps_shape.back();
    call.table_size = table_shape[table_shape.size() - 2];
    const size_t size = call.size();
    if (values.element_count() != (size_t) call.nbatch * call.table_size * NCOLUMNS || slopes.element_count() != values.element_count()
        || x_start.element_count() != size || initial.element_count() != size * STATE_SIZE || step_ends.element_count() != size * call.max_steps
        || phase_ends.element_count() != size * NPHASES || output->element_count() != size * (call.max_steps + 1) * NOUTPUTS)
        return ffi::Error::InvalidArgument("arrays of different batch sizes");
    call.start = start;
    call.spacing = spacing;
    call.k = k.typed_data();
    call.values = values.typed_data();
    call.slopes = slopes.typed_data();
    call.x_start = x_start.typed_data();
    call.initial = initial.typed_data();
    call.step_ends = step_ends.typed_data();
    call.phase_ends = phase_ends.typed_data();
    call.output = output->typed_data();
    return ffi::Error::Success();
}

struct RecombinationCall {
    int nbatch, nsteps, table_size;
    double start, spacing;
    const double *parameters, *aH, *step_ends;  // step_ends starts with the beginning of the first step
    double *output;

    HOSTDEVICE size_t size() const {return nbatch;}

    HOSTDEVICE void run(size_t item) const {
        const double *row = parameters + 3 * item, *ends = step_ends + item * (nsteps + 1);
        const recombination::Expansion expansion = {aH + item * table_size, start, spacing, table_size};
        recombination::integrate({row[0], row[1], row[2]}, expansion, ends + 1, nsteps, ends[0], output + item * (nsteps + 1) * recombination::NOUTPUTS);
    }
};

inline ffi::Error make_call(ffi::Buffer<ffi::F64> parameters, ffi::Buffer<ffi::F64> aH, ffi::Buffer<ffi::F64> step_ends, ffi::ResultBuffer<ffi::F64> output,
                            double start, double spacing, RecombinationCall &call) {
    if (parameters.dimensions().size() < 1 || parameters.dimensions().back() != 3 || aH.dimensions().size() < 1 || step_ends.dimensions().size() < 1)
        return ffi::Error::InvalidArgument("unexpected shapes");
    call.nbatch = parameters.element_count() / 3;
    call.nsteps = step_ends.dimensions().back() - 1;
    call.table_size = aH.dimensions().back();
    if (aH.element_count() != (size_t) call.nbatch * call.table_size || step_ends.element_count() != (size_t) call.nbatch * (call.nsteps + 1)
        || output->element_count() != (size_t) call.nbatch * (call.nsteps + 1) * recombination::NOUTPUTS)
        return ffi::Error::InvalidArgument("arrays of different batch sizes");
    call.start = start;
    call.spacing = spacing;
    call.parameters = parameters.typed_data();
    call.aH = aH.typed_data();
    call.step_ends = step_ends.typed_data();
    call.output = output->typed_data();
    return ffi::Error::Success();
}

}  // namespace ebax

// Arguments of the handlers, with the context of the backend.
#define EBAX_BIND_PERTURBATIONS(STORED, CONTEXT) \
    ebax::ffi::Ffi::Bind() CONTEXT \
        .Arg<ebax::ffi::Buffer<ebax::ffi::F64>>().Arg<ebax::ffi::Buffer<ebax::DTYPE<STORED>>>().Arg<ebax::ffi::Buffer<ebax::DTYPE<STORED>>>() \
        .Arg<ebax::ffi::Buffer<ebax::ffi::F64>>().Arg<ebax::ffi::Buffer<ebax::ffi::F64>>().Arg<ebax::ffi::Buffer<ebax::ffi::F64>>() \
        .Arg<ebax::ffi::Buffer<ebax::ffi::S32>>().Ret<ebax::ffi::Buffer<ebax::DTYPE<STORED>>>().Attr<double>("start").Attr<double>("spacing")
#define EBAX_BIND_RECOMBINATION(CONTEXT) \
    ebax::ffi::Ffi::Bind() CONTEXT \
        .Arg<ebax::ffi::Buffer<ebax::ffi::F64>>().Arg<ebax::ffi::Buffer<ebax::ffi::F64>>().Arg<ebax::ffi::Buffer<ebax::ffi::F64>>() \
        .Ret<ebax::ffi::Buffer<ebax::ffi::F64>>().Attr<double>("start").Attr<double>("spacing")
