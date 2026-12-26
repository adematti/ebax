// CPU backend: the solvers shared with CUDA, and the adaptive integrations that choose their steps.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "ebax/calls.h"

namespace py = pybind11;
using namespace ebax;

template <typename T> using Array = py::array_t<T, py::array::c_style>;

template <typename Real>
static Table<Real> as_table(const Array<Real> &values, const Array<Real> &slopes, double start, double spacing) {
    if (values.ndim() != 2 || values.shape(1) != NCOLUMNS || slopes.ndim() != 2 || slopes.shape(0) != values.shape(0) || slopes.shape(1) != NCOLUMNS)
        throw std::invalid_argument("values and slopes must have shape (number of points, NCOLUMNS)");
    return {values.data(), slopes.data(), start, spacing, (int) values.shape(0)};
}

template <typename Stored, int DOUBLE_PHASES>
static ffi::Error perturbations(ffi::Buffer<ffi::F64> k, ffi::Buffer<DTYPE<Stored>> values, ffi::Buffer<DTYPE<Stored>> slopes, ffi::Buffer<ffi::F64> x_start,
                                ffi::Buffer<ffi::F64> initial, ffi::Buffer<ffi::F64> step_ends, ffi::Buffer<ffi::S32> phase_ends,
                                ffi::ResultBuffer<DTYPE<Stored>> output, double start, double spacing) {
    PerturbationsCall<Stored> call;
    const ffi::Error error = make_call<Stored>(k, values, slopes, x_start, initial, step_ends, phase_ends, output, start, spacing, call);
    if (error.failure()) return error;
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t item = 0; item < call.size(); item++) call.template run<DOUBLE_PHASES>(item);
    return ffi::Error::Success();
}

static ffi::Error recombination_history(ffi::Buffer<ffi::F64> parameters, ffi::Buffer<ffi::F64> aH, ffi::Buffer<ffi::F64> step_ends,
                                        ffi::ResultBuffer<ffi::F64> output, double start, double spacing) {
    RecombinationCall call;
    const ffi::Error error = make_call(parameters, aH, step_ends, output, start, spacing, call);
    if (error.failure()) return error;
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t item = 0; item < call.size(); item++) call.run(item);
    return ffi::Error::Success();
}

constexpr auto perturbations_standard = &perturbations<float, 1>;  // double precision in the first phase, tight coupling
constexpr auto perturbations_double = &perturbations<double, 0>;

XLA_FFI_DEFINE_HANDLER_SYMBOL(perturbations_standard_handler, perturbations_standard, EBAX_BIND_PERTURBATIONS(float, ));
XLA_FFI_DEFINE_HANDLER_SYMBOL(perturbations_double_handler, perturbations_double, EBAX_BIND_PERTURBATIONS(double, ));
XLA_FFI_DEFINE_HANDLER_SYMBOL(recombination_handler, recombination_history, EBAX_BIND_RECOMBINATION());

// Step size control, with a proportional-integral controller.
struct Controller {
    double step, previous = 1.;

    // Returns whether a step of the given size is accepted, and changes the size of the next one.
    bool accept(double error, double used) {
        if (!std::isfinite(error)) throw std::runtime_error("the integration diverged");
        error = std::max(error, 1e-12);
        const double change = std::min(std::max(0.9 * std::pow(error, -0.7 / 6.) * std::pow(previous, 0.3 / 6.), 0.2), 6.);
        const bool accepted = error <= 1.;
        if (accepted) previous = error;
        if (!accepted || used == step || change < 1.) step = used * change;
        return accepted;
    }
};

// Steps of one phase. All variables count equally, with relative and absolute tolerances equal to tolerance, as in DISCO-EB.
template <int PHASE>
static void adapt_phase(double k, const Table<double> &table, double end, double tolerance, double &x, double &step, double *full, std::vector<double> &step_ends) {
    using System = typename Phase<double, PHASE>::System;
    if (!(end > x)) return;
    double y[System::SIZE], output[NOUTPUTS];
    Workspace<System> work;
    Controller controller{step};
    load_state<System>(full, y);
    while (x < end - 1e-12) {
        const double used = std::min(controller.step, end - x);
        take_step<System>(k, table, x, used, y, work, output);
        double error = 0.;
        for (int i = 0; i < System::SIZE; i++) {
            const double updated = work.u[i] + work.stages[i][7];
            error += std::pow(work.stages[i][7] / (tolerance * (1. + std::max(std::abs(y[i]), std::abs(updated)))), 2);
        }
        if (controller.accept(std::sqrt(error / System::SIZE), used)) {
            for (int i = 0; i < System::SIZE; i++) y[i] = work.u[i] + work.stages[i][7];
            x += used;
            step_ends.push_back(x);
        }
        if (step_ends.size() > 100000) throw std::runtime_error("too many steps");
    }
    x = end;
    step_ends.back() = end;
    step = std::min(controller.step, 0.05);  // the next phase starts from a slightly inconsistent state
    store_state<System>(y, full);
}

static py::tuple adapt_perturbations(const Array<double> &k, const Array<double> &values, const Array<double> &slopes, double start, double spacing,
                       const Array<double> &x_start, const Array<double> &initial, const Array<double> &phase_bounds, double tolerance) {
    const Table<double> table = as_table(values, slopes, start, spacing);
    const int nmodes = k.shape(0);
    std::vector<std::vector<double>> all_ends(nmodes);
    Array<int> phase_ends({nmodes, NPHASES});
    const double *k_data = k.data(), *x_data = x_start.data(), *initial_data = initial.data(), *bounds_data = phase_bounds.data();
    int *phase_data = phase_ends.mutable_data();
    bool failed = false;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int imode = nmodes - 1; imode >= 0; imode--) {
            double full[STATE_SIZE], x = x_data[imode], step = 1e-3;
            std::copy_n(initial_data + imode * STATE_SIZE, STATE_SIZE, full);
            const double *bounds = bounds_data + imode * NPHASES;
            int *ends = phase_data + imode * NPHASES;
            std::vector<double> &step_ends = all_ends[imode];
            try {
                adapt_phase<0>(k_data[imode], table, bounds[0], tolerance, x, step, full, step_ends);
                ends[0] = step_ends.size();
                adapt_phase<1>(k_data[imode], table, bounds[1], tolerance, x, step, full, step_ends);
                ends[1] = step_ends.size();
                adapt_phase<2>(k_data[imode], table, bounds[2], tolerance, x, step, full, step_ends);
                ends[2] = step_ends.size();
                adapt_phase<3>(k_data[imode], table, bounds[3], tolerance, x, step, full, step_ends);
                ends[3] = step_ends.size();
                adapt_phase<4>(k_data[imode], table, bounds[4], tolerance, x, step, full, step_ends);
                ends[4] = step_ends.size();
            }
            catch (const std::exception &) {
                #pragma omp atomic write
                failed = true;
            }
        }
    }
    if (failed) throw std::runtime_error("the adaptive integration failed for at least one wavenumber");
    size_t max_steps = 0;
    for (const auto &ends : all_ends) max_steps = std::max(max_steps, ends.size());
    Array<double> step_ends({(size_t) nmodes, max_steps});
    double *ends_data = step_ends.mutable_data();
    std::fill(ends_data, ends_data + nmodes * max_steps, 0.);
    for (int imode = 0; imode < nmodes; imode++) std::copy(all_ends[imode].begin(), all_ends[imode].end(), ends_data + imode * max_steps);
    return py::make_tuple(step_ends, phase_ends);
}

// Steps of the recombination history from x to 0, in ln(a), starting with x. The tolerance is relative, with a floor of 1e-3 on the variables.
static Array<double> adapt_recombination(const Array<double> &parameters, const Array<double> &aH, double start, double spacing, double x, double tolerance) {
    using namespace recombination;
    if (parameters.size() != 3 || aH.ndim() != 1) throw std::invalid_argument("expected 3 parameters and a 1D array for aH");
    const Parameters values = {parameters.data()[0], parameters.data()[1], parameters.data()[2]};
    const Expansion expansion = {aH.data(), start, spacing, (int) aH.size()};
    double y[NVARIABLES];
    recombination::Workspace work;
    Controller controller{1e-4};
    std::vector<double> steps = {x};
    initial_state(values, x, y);
    while (x < -1e-12) {
        const double used = std::min(controller.step, -x);
        recombination::take_step(values, expansion, x, used, y, work);
        double error = 0.;
        for (int i = 0; i < NVARIABLES; i++) error += std::pow(work.stages[i][7] / (tolerance * (1e-3 + std::abs(y[i]))), 2);
        if (controller.accept(std::sqrt(error / NVARIABLES), used)) {
            for (int i = 0; i < NVARIABLES; i++) y[i] = work.u[i] + work.stages[i][7];
            x += used;
            steps.push_back(x);
        }
        if (steps.size() > 100000) throw std::runtime_error("too many steps");
    }
    steps.back() = 0.;
    return Array<double>(steps.size(), steps.data());
}

PYBIND11_MODULE(cpu, module) {
    module.attr("NCOLUMNS") = (int) NCOLUMNS;
    module.attr("NPHASES") = NPHASES;
    module.attr("STATE_SIZE") = STATE_SIZE;
    module.def("adapt_perturbations", &adapt_perturbations,
               "Choose the steps of each wavenumber with error control: returns the end of each step, and the last step of each phase.");
    module.def("adapt_recombination", &adapt_recombination, "Choose the steps of the recombination history with error control.");
    module.def("perturbations_standard", []() {return py::capsule(reinterpret_cast<void *>(perturbations_standard_handler));});
    module.def("perturbations_double", []() {return py::capsule(reinterpret_cast<void *>(perturbations_double_handler));});
    module.def("recombination", []() {return py::capsule(reinterpret_cast<void *>(recombination_handler));});
}
