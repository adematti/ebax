// CPU backend: the integrator shared with CUDA, and the adaptive integration that chooses the steps.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "boltzax/integrate.h"

namespace py = pybind11;
using namespace boltzax;

template <typename T> using Array = py::array_t<T, py::array::c_style>;

template <typename Real>
static Table<Real> as_table(const Array<Real> &values, const Array<Real> &slopes, double start, double spacing) {
    if (values.ndim() != 2 || values.shape(1) != NCOLUMNS || slopes.ndim() != 2 || slopes.shape(0) != values.shape(0) || slopes.shape(1) != NCOLUMNS)
        throw std::invalid_argument("values and slopes must have shape (number of points, NCOLUMNS)");
    return {values.data(), slopes.data(), start, spacing, (int) values.shape(0)};
}

template <typename Real, int DOUBLE_PHASES>
static Array<Real> integrate(const Array<double> &k, const Array<Real> &values, const Array<Real> &slopes, double start, double spacing,
                             const Array<double> &x_start, const Array<double> &initial, const Array<double> &step_ends, const Array<int> &phase_ends) {
    const Table<Real> table = as_table(values, slopes, start, spacing);
    const py::ssize_t nmodes = k.shape(0), max_steps = step_ends.shape(1);
    Array<Real> output({nmodes, max_steps + 1, (py::ssize_t) NOUTPUTS});
    std::fill(output.mutable_data(), output.mutable_data() + output.size(), Real(0));
    const double *k_data = k.data(), *initial_data = initial.data(), *x_data = x_start.data(), *ends_data = step_ends.data();
    const int *phase_data = phase_ends.data();
    Real *output_data = output.mutable_data();
    py::gil_scoped_release release;
    #pragma omp parallel for schedule(dynamic, 1)
    for (py::ssize_t imode = nmodes - 1; imode >= 0; imode--)
        integrate_mode<DOUBLE_PHASES>(k_data[imode], table, x_data[imode], initial_data + imode * STATE_SIZE, ends_data + imode * max_steps,
                             phase_data + imode * NPHASES, output_data + imode * (max_steps + 1) * NOUTPUTS);
    return output;
}

// Steps of one phase, with the error control of DISCO-EB: all variables count equally, relative and absolute tolerance rtol.
template <class System>
static void adapt_phase(double k, const Table<double> &table, double end, double tolerance, double &x, double &step, double *full, std::vector<double> &step_ends) {
    if (!(end > x)) return;
    double y[System::SIZE], output[NOUTPUTS], previous = 1.;
    Workspace<System> work;
    load_state<System>(full, y);
    while (x < end - 1e-12) {
        const double used = std::min(step, end - x);
        take_step<System>(k, table, x, used, y, work, output);
        double error = 0.;
        for (int i = 0; i < System::SIZE; i++) {
            const double updated = work.u[i] + work.stages[i][7];
            error += std::pow(work.stages[i][7] / (tolerance * (1. + std::max(std::abs(y[i]), std::abs(updated)))), 2);
        }
        error = std::max(std::sqrt(error / System::SIZE), 1e-12);
        if (!std::isfinite(error)) throw std::runtime_error("the integration diverged");
        const double change = std::min(std::max(0.9 * std::pow(error, -0.7 / 6.) * std::pow(previous, 0.3 / 6.), 0.2), 6.);
        if (error <= 1.) {
            for (int i = 0; i < System::SIZE; i++) y[i] = work.u[i] + work.stages[i][7];
            x += used;
            step_ends.push_back(x);
            previous = error;
            if (used == step || change < 1.) step = used * change;
        }
        else step = used * change;
        if (step_ends.size() > 100000) throw std::runtime_error("too many steps");
    }
    x = end;
    step_ends.back() = end;
    store_state<System>(y, full);
}

static py::tuple adapt(const Array<double> &k, const Array<double> &values, const Array<double> &slopes, double start, double spacing,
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
                adapt_phase<Phase<double, 0>::System>(k_data[imode], table, bounds[0], tolerance, x, step, full, step_ends);
                ends[0] = step_ends.size();
                step = std::min(step, 0.05);
                adapt_phase<Phase<double, 1>::System>(k_data[imode], table, bounds[1], tolerance, x, step, full, step_ends);
                ends[1] = step_ends.size();
                step = std::min(step, 0.05);
                adapt_phase<Phase<double, 2>::System>(k_data[imode], table, bounds[2], tolerance, x, step, full, step_ends);
                ends[2] = step_ends.size();
                step = std::min(step, 0.05);
                adapt_phase<Phase<double, 3>::System>(k_data[imode], table, bounds[3], tolerance, x, step, full, step_ends);
                ends[3] = step_ends.size();
                step = std::min(step, 0.05);
                adapt_phase<Phase<double, 4>::System>(k_data[imode], table, bounds[4], tolerance, x, step, full, step_ends);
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

PYBIND11_MODULE(cpu, module) {
    module.attr("NCOLUMNS") = (int) NCOLUMNS;
    module.attr("NPHASES") = NPHASES;
    module.attr("STATE_SIZE") = STATE_SIZE;
    module.def("adapt", &adapt, "Choose the steps of each wavenumber with error control: returns the end of each step and the last step of each phase.");
    module.def("integrate_double", &integrate<double, 0>, "Integrate on given steps, in double precision.");
    module.def("integrate_float", &integrate<float, 1>, "Integrate on given steps, in single precision except for the first phase, tight coupling.");
}
