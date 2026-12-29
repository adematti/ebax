// Python module of the CPU backend: the solvers for JAX, and the adaptive integrations that choose their steps.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "ebax/handlers.h"
#include "ebax/integrate.h"
#include "ebax/recombination.h"
#include "ebax/scalar_field.h"
#include "bessel.h"

namespace py = pybind11;
using namespace ebax;

template <typename T> using Array = py::array_t<T, py::array::c_style>;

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

// Scale of the error on each variable, for one step of one wavenumber: the error is in units of the tolerance times this scale.
//
// All variables count equally. Their scale is their size plus 1, or plus the largest perturbation when they are all smaller, before the wavenumber enters the
// horizon: errors made at that time grow like the perturbations. There are two exceptions.
// - Neutrinos only matter through gravity: what counts is the density contrast of cdm, if it is larger. For massive ones, this is only valid deep inside the
//   horizon. Otherwise, most steps would follow their oscillations.
// - Photons also matter through gravity, and for the anisotropies of the CMB, which need a constant precision on their oscillations, that are damped, as long as
//   they scatter. This does not count for wavenumbers that only contribute to multipoles larger than 5000, where lensing dominates.
// - The scalar field of Horndeski gravity matters through its effect on the metric: what counts is this effect, compared with a tenth of that of the density contrast. Otherwise, most
//   steps would follow its fast oscillations, even when it has almost no effect.
template <class System>
struct ErrorScale {
    double least, least_photon, weight, weight_photon, scattering, contrast, field = 0., field_rate = 0.;

    ErrorScale(double k, const double *y, const Workspace<System> &work) {
        double largest = 0., largest_photon = 0.;
        for (int i = DELTA_CDM; i < System::SIZE; i++) largest = std::max(largest, std::abs(work.end[i]));
        for (int i = System::PHOTON; i < System::UR; i++) largest_photon = std::max(largest_photon, std::abs(work.end[i]));
        // errors made when the wavenumber enters the horizon, k tau = 1 to 16, make almost all the error on the matter power spectrum
        const double ktau = work.rates[0][INVERSE_AH] / work.rates[0][INVERSE_TAU], ratio = ktau / 4.;
        const double anisotropies = 1. / (1. + std::pow(k / 0.35, 4));
        scattering = std::min(1., std::max(0.02, (double) work.rates[0][SCATTERING]));
        weight = 1. + 300. / (ratio * ratio + 1. / (ratio * ratio));
        weight_photon = ktau > 4. ? std::max(weight, 60. * anisotropies * scattering) : weight;
        least = std::min(largest, 1.);
        least_photon = least + anisotropies * (std::min(0.3 * largest_photon, least) - least);
        contrast = std::abs(y[DELTA_CDM]);
        if constexpr (System::has(HORNDESKI)) {
            const auto &rates = work.rates[0];
            field = std::abs(rates[H_FIELD]) + std::abs(rates[H_FIELD_GRADIENT]) + std::abs(rates[ETA_FIELD]) * (1. + rates[INVERSE_AH2]);
            // when the field oscillates, its rate of change is k / aH times larger, which leaves one of the two factors k / aH
            field_rate = std::abs(rates[H_FIELD_RATE]) + std::abs(rates[ETA_FIELD_RATE]) * std::sqrt(1. + rates[INVERSE_AH2]);
        }
    }

    double operator()(int i, double size) const {
        const double gravity = least + std::max(size, contrast);
        if (System::has(HORNDESKI) && (i == System::FIELD || i == System::FIELD_RATE)) return (size + 0.1 * (least + contrast) / (1e-10 + (i == System::FIELD ? field : field_rate))) / weight;
        if (i >= System::PHOTON && i < System::UR) return std::min((least_photon + size) / scattering, gravity) / weight_photon;
        const bool neutrino = i >= System::UR && (i < System::NCDM || System::INSIDE_HORIZON);
        return (neutrino ? gravity : least + size) / weight;
    }
};

// Steps of one phase. Massive neutrinos do not count in the number of variables, to not hide the errors of the others.
template <class Content, int PHASE>
static void adapt_phase(double k, const Table<double, Content> &table, double end, double tolerance, double max_step, double &x, double &step, double *full, std::vector<double> &step_ends) {
    using System = typename Phase<double, Content, PHASE>::System;
    if (!(end > x)) return;
    const Wavenumber<double> wavenumber(k);
    double y[System::SIZE];
    Workspace<System> work;
    Controller controller{step};
    load_state<System>(full, y);
    while (x < end - 1e-12) {
        const double used = std::min({controller.step, max_step, end - x});
        prepare_step(table, wavenumber, x, used, work);
        take_step(used, y, work);
        const ErrorScale<System> scale(k, y, work);
        double error = 0.;
        for (int i = 0; i < System::SIZE; i++) error += std::pow(work.stages[7][i] / (tolerance * scale(i, std::max(std::abs(y[i]), std::abs(work.end[i])))), 2);
        if (controller.accept(std::sqrt(error / System::NCDM), used)) {
            for (int i = 0; i < System::SIZE; i++) y[i] = work.end[i];
            x += used;
            step_ends.push_back(x);
        }
        if (step_ends.size() > 100000) throw std::runtime_error("too many steps");
    }
    x = end;
    step_ends.back() = end;
    step = std::min(controller.step, 0.05);  // the next phase starts from a slightly inconsistent state
    store_state<System>(y, full);
    set_other_multipoles<System>(y, full);
}

template <class Content>
struct AdaptPhases {
    double k;
    const Table<double, Content> &table;
    const double *bounds;
    double tolerance, max_step, *full;
    std::vector<double> &step_ends;
    int *phase_ends;
    double &x, &step;

    template <int PHASE>
    void run() const {
        const bool tight = Phase<double, Content, PHASE>::System::PHOTONS_TIGHTLY_COUPLED;
        if constexpr (phase_exists<Content>(PHASE)) adapt_phase<Content, PHASE>(k, table, bounds[PHASE], tolerance, tight ? INFINITY : max_step, x, step, full, step_ends);
        phase_ends[PHASE] = step_ends.size();
    }
};

template <class Content>
static py::tuple adapt_perturbations(const Array<double> &k, const Array<double> &values, const Array<double> &slopes, double start, double spacing,
                       const Array<double> &x_start, const Array<double> &initial, const Array<double> &phase_bounds, const Array<double> &tolerance,
                       double max_step) {
    if (values.ndim() != 2 || values.shape(1) != Content::NCOEFFICIENTS || slopes.ndim() != 2 || slopes.shape(0) != values.shape(0) || slopes.shape(1) != Content::NCOEFFICIENTS)
        throw std::invalid_argument("values and slopes must have shape (number of points, number of coefficients)");
    const Table<double, Content> table = {values.data(), slopes.data(), start, spacing, (int) values.shape(0)};
    constexpr int STATE_SIZE = Layout<Content>::SIZE;
    const int nmodes = k.shape(0);
    std::vector<std::vector<double>> all_ends(nmodes);
    Array<int> phase_ends({nmodes, NPHASES});
    const double *k_data = k.data(), *x_data = x_start.data(), *initial_data = initial.data(), *bounds_data = phase_bounds.data(), *tolerance_data = tolerance.data();
    int *phase_data = phase_ends.mutable_data();
    bool failed = false;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int imode = nmodes - 1; imode >= 0; imode--) {
            double full[STATE_SIZE], x = x_data[imode], step = 1e-3;
            std::copy_n(initial_data + imode * STATE_SIZE, STATE_SIZE, full);
            try {
                repeat<0, NPHASES>(AdaptPhases<Content>{k_data[imode], table, bounds_data + imode * NPHASES, tolerance_data[imode], max_step, full, all_ends[imode],
                                                        phase_data + imode * NPHASES, x, step});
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
    const Parameters<double> values = {parameters.data()[0], parameters.data()[1], parameters.data()[2]};
    const Expansion expansion = {aH.data(), start, spacing, (int) aH.size()};
    double y[NVARIABLES];
    recombination::Workspace<double> work;
    Controller controller{1e-4};
    std::vector<double> steps = {x};
    initial_state(values, x, y);
    while (x < -1e-12) {
        const double used = std::min(controller.step, -x);
        recombination::take_step(values, expansion.hubble(x, used), x, used, y, work);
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

// j_l(x), of shape (number of orders, *shape of x), for increasing orders
static py::array_t<float> spherical_bessel(const Array<int> &orders, const Array<double> &x) {
    if (orders.ndim() != 1 || orders.size() == 0 || !std::is_sorted(orders.data(), orders.data() + orders.size()) || orders.data()[0] < 0)
        throw std::invalid_argument("orders must be a 1D array of increasing integers");
    std::vector<py::ssize_t> shape = {orders.size()};
    shape.insert(shape.end(), x.shape(), x.shape() + x.ndim());
    py::array_t<float> values(shape);
    constexpr int NLANES = 16;
    const py::ssize_t size = x.size();
    const int norders = orders.size(), *orders_data = orders.data();
    const double *x_data = x.data();
    float *values_data = values.mutable_data();
    py::gil_scoped_release release;
    #pragma omp parallel
    {
        SphericalBessel<NLANES> bessel;
        std::vector<float> chunk(norders * NLANES);
        double arguments[NLANES];
        #pragma omp for schedule(dynamic, 64)
        for (py::ssize_t begin = 0; begin < size; begin += NLANES) {
            const int count = std::min((py::ssize_t) NLANES, size - begin);
            for (int lane = 0; lane < NLANES; lane++) arguments[lane] = x_data[begin + std::min(lane, count - 1)];
            bessel(orders_data, norders, arguments, chunk.data(), NLANES);
            for (int order = 0; order < norders; order++) std::copy_n(&chunk[order * NLANES], count, values_data + order * size + begin);
        }
    }
    return values;
}

// What Python needs to know about a content of the universe, as attributes of a submodule
template <class Content>
static void add_content(py::dict contents, py::module_ &module, const char *name) {
    using Full = typename Layout<Content>::Full;
    py::module_ content = module.def_submodule(name);
    contents[name] = content;
    py::list coefficients;
    for (int index = 0; index < Content::NCOEFFICIENTS; index++) coefficients.append(coefficient_info(Content::coefficient(index)).name);
    content.attr("COEFFICIENTS") = coefficients;
    content.attr("STATE_SIZE") = Layout<Content>::SIZE;
    content.attr("NOUTPUTS") = (int) Content::NOUTPUTS;
    // position of the first multipole of each hierarchy in the state
    content.attr("PHOTON") = Full::PHOTON;
    py::list neutrinos, nodes, weights;
    neutrinos.append(Full::UR);
    if constexpr (Content::NBINS > 0) {
        for (int bin = 0; bin < Content::NBINS; bin++) {
            neutrinos.append(Full::NCDM + bin * Full::BIN_SIZE);
            nodes.append(Content::node(bin));
            weights.append(Content::weight(bin));
        }
    }
    content.attr("NEUTRINOS") = neutrinos;
    content.attr("MOMENTUM_NODES") = nodes;
    content.attr("MOMENTUM_WEIGHTS") = weights;
    content.def("adapt_perturbations", &adapt_perturbations<Content>,
                "Choose the steps of each wavenumber with error control, and at most max_step after tight coupling: returns the end of each step, and the index of "
                "the first step after each phase.");
}

PYBIND11_MODULE(cpu, module) {
    module.attr("NPHASES") = NPHASES;
    module.attr("SCALAR_FIELD_STRIDE") = (int) scalar_field::STRIDE;
    module.attr("SCALAR_FIELD_NINPUTS") = (int) scalar_field::NINPUTS;
    py::list nodes;
    for (int node = 0; node < rodas5p::NNODES; node++) nodes.append(rodas5p::stage_time(rodas5p::node_stage(node)));
    module.attr("STEP_NODES") = nodes;
    py::dict contents;
#define EBAX_ADD_CONTENT(CONTENT, SUFFIX) add_content<CONTENT>(contents, module, #SUFFIX);
    EBAX_FOR_EACH_CONTENT(EBAX_ADD_CONTENT)
    module.attr("CONTENTS") = contents;
    module.def("adapt_recombination", &adapt_recombination, "Choose the steps of the recombination history with error control.");
    module.def("spherical_bessel", &spherical_bessel, "Spherical Bessel functions of increasing orders, of shape (number of orders, *shape of the argument).");
    module.def("handlers", &handlers, "Solvers to register with jax.ffi.register_ffi_target.");
}
