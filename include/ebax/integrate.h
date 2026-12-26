#pragma once
// Integration of one wavenumber. The time axis is cut in phases, each with its own set of variables; a phase without steps is skipped.
#include <type_traits>
#include "rodas5p.h"
#include "synchronous.h"

namespace ebax {

// Tight coupling: 0, with relativistic massive neutrinos, 1, and 2 well inside the horizon. Photon hierarchies: 3, and 4 well inside the horizon.
// Radiation streaming: 5, and 6 for the smallest scales, much smaller than what massive neutrinos travel.
constexpr int NPHASES = 7;
constexpr int DOUBLE_IN_TIGHT_COUPLING = 3;  // phases in double precision, see Mode

// Set of variables of each phase
template <typename Real, class Content, int PHASE> struct Phase;
template <typename Real, class Content> struct Phase<Real, Content, 0> {using System = Synchronous<Real, Content, 4, 3, LONG, -1>;};
template <typename Real, class Content> struct Phase<Real, Content, 1> {using System = Synchronous<Real, Content, 4, 3, LONG, LONG>;};
template <typename Real, class Content> struct Phase<Real, Content, 2> {using System = Synchronous<Real, Content, 4, 3, SHORT, SHORT>;};
template <typename Real, class Content> struct Phase<Real, Content, 3> {using System = Synchronous<Real, Content, 12, 10, LONG, LONG>;};
template <typename Real, class Content> struct Phase<Real, Content, 4> {using System = Synchronous<Real, Content, 12, 10, SHORT, SHORT>;};
template <typename Real, class Content> struct Phase<Real, Content, 5> {using System = Synchronous<Real, Content, -1, -1, -1, LONG>;};
template <typename Real, class Content> struct Phase<Real, Content, 6> {using System = Synchronous<Real, Content, -1, -1, -1, SHORT>;};

// Phases 1 and 6 only differ from 0 and 5 by their massive neutrinos.
template <class Content>
HOSTDEVICE constexpr bool phase_exists(int phase) {return Content::NBINS > 0 || (phase != 1 && phase != 6);}

// Layout of the state between phases: the variables of the largest system
template <class Content>
struct Layout {
    using Full = typename Phase<double, Content, 3>::System;
    static constexpr int SIZE = Full::SIZE;

    // Position of a variable of a system
    template <class System>
    HOSTDEVICE static constexpr int position(int variable) {
        if (variable < System::PHOTON) return variable;
        if (variable < System::POLARIZATION) return Full::PHOTON + variable - System::PHOTON;
        if (variable < System::NEUTRINO) return Full::POLARIZATION + variable - System::POLARIZATION;
        if (variable < System::MASSIVE) return Full::NEUTRINO + variable - System::NEUTRINO;
        const int bin_size = System::RELATIVISTIC ? 1 : System::BIN_SIZE;
        return Full::momentum((variable - System::MASSIVE) / bin_size) + (variable - System::MASSIVE) % bin_size;
    }
};

template <class System, typename Real>
HOSTDEVICE void load_state(const double *full, Real *y) {
    UNROLL
    for (int i = 0; i < System::SIZE; i++) y[i] = (Real) full[Layout<typename System::Content>::template position<System>(i)];
}

// Variables that the system does not follow are not changed.
template <class System, typename Real>
HOSTDEVICE void store_state(const Real *y, double *full) {
    UNROLL
    for (int i = 0; i < System::SIZE; i++) full[Layout<typename System::Content>::template position<System>(i)] = y[i];
}

// At the end of a phase, the multipoles of massive neutrinos that it did not follow are those of massless ones if they are relativistic, and 0 otherwise.
template <class System, typename Real>
HOSTDEVICE void set_other_multipoles(const Real *y, double *full) {
    using Full = typename Layout<typename System::Content>::Full;
    UNROLL
    for (int bin = 0; bin < System::Content::NBINS; bin++) {
        UNROLL
        for (int l = System::BIN_SIZE; l <= LONG; l++) full[Full::momentum(bin) + l] = System::RELATIVISTIC ? (double) y[System::NEUTRINO + l] : 0.;
    }
}

// Its transpose. The derivatives with respect to the values that these multipoles had before the phase are 0.
template <class System, typename Real>
HOSTDEVICE void set_other_multipoles_adjoint(double *full_bar, Real *y_bar) {
    using Full = typename Layout<typename System::Content>::Full;
    UNROLL
    for (int bin = 0; bin < System::Content::NBINS; bin++) {
        UNROLL
        for (int l = System::BIN_SIZE; l <= LONG; l++) {
            if (System::RELATIVISTIC) y_bar[System::NEUTRINO + l] += (Real) full_bar[Full::momentum(bin) + l];
            full_bar[Full::momentum(bin) + l] = 0.;
        }
    }
}

// Work arrays of a step. The state at each stage is only kept for the adjoint.
template <class System, bool KEEP_STATES = false>
struct Workspace {
    using Real = typename System::Real;
    static constexpr int SIZE = System::SIZE, NEXTENDED = System::NEXTENDED, NRATES = System::Content::NRATES;
    Real start[NEXTENDED], start_slope[NEXTENDED], stages[rodas5p::NSTAGES][NEXTENDED], states[KEEP_STATES ? rodas5p::NSTAGES : 1][NEXTENDED], end[SIZE];
    Real rates[rodas5p::NTIMES][NRATES], slopes[NRATES], drift[SIZE];
    Factor<System, Real> factor;
};

// Everything in a step from x to x + step that does not depend on the state.
template <class System, bool KEEP_STATES, class Table, typename Real>
HOSTDEVICE void prepare_step(const Table &table, const Wavenumber<Real> &wavenumber, double x, double step, Workspace<System, KEEP_STATES> &work) {
    using namespace rodas5p;
    UNROLL_STAGES
    for (int time = 0; time < NTIMES; time++) table.rates(wavenumber, x + stage_time(time) * step, work.rates[time]);
    table.rate_slopes(wavenumber, x, work.rates[0], work.slopes);
    factorize<System>(work.rates[0], Real(1) / (Real(step) * Real(GAMMA)), work.factor);
}

// One step, after prepare_step. The new state is work.end, and the last stage estimates its error.
template <class System, bool KEEP_STATES, typename Real>
HOSTDEVICE void take_step(Real step, const Real *y, Workspace<System, KEEP_STATES> &work) {
    using namespace rodas5p;
    constexpr int SIZE = System::SIZE;
    const Real inverse_step = Real(1) / step;
    ELEMENTWISE
    for (int i = 0; i < SIZE; i++) work.start[i] = y[i];
    complete<System>(work.rates[0], work.start);
    drift<System>(work.rates[0], work.slopes, work.start, work.start_slope, work.drift);
    Real u[System::NEXTENDED], rhs[SIZE], slope[SIZE];
    UNROLL_STAGES
    for (int stage = 0; stage <= NSTAGES; stage++) {
        if (!extends_previous(stage)) {
            ELEMENTWISE
            for (int i = 0; i < SIZE; i++) u[i] = y[i];
        }
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) rhs[i] = Real(0);
        UNROLL_STAGES
        for (int previous = 0; previous < stage; previous++) {
            const Real in_state = Real(state_weight(stage, previous)), in_rhs = stage < NSTAGES ? Real(stage_weight(stage < NSTAGES ? stage : 0, previous)) : Real(0);
            const Real *values = work.stages[previous];
            if (previous == stage - 1 || !extends_previous(stage)) {
                ELEMENTWISE
                for (int i = 0; i < SIZE; i++) u[i] += in_state * values[i];
            }
            ELEMENTWISE
            for (int i = 0; i < SIZE; i++) rhs[i] += in_rhs * values[i];
        }
        if (stage == END) break;
        const Real *rate = work.rates[time_index(stage)];
        complete<System>(rate, u);
        derivative<System>(rate, u, slope);
        const Real in_drift = step * Real(drift_weight(stage));
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) rhs[i] = inverse_step * rhs[i] + slope[i] + in_drift * work.drift[i];
        if constexpr (KEEP_STATES) {
            ELEMENTWISE
            for (int i = 0; i < System::NEXTENDED; i++) work.states[stage][i] = u[i];
        }
        solve<System>(work.factor, rhs, work.stages[stage]);
    }
    ELEMENTWISE
    for (int i = 0; i < SIZE; i++) work.end[i] = u[i];
}

// What is kept of the extended vector y, see System::outputs.
template <class System, typename Real, typename Stored>
HOSTDEVICE void observe(const Real *rate, const Real *y, Stored *output) {
    Real values[System::NOUTPUTS];
    set_zero<System::NOUTPUTS>(values);
    for_each_term<Outputs<System>>(Product<Outputs<System>, Real>{rate, y, values});
    UNROLL
    for (int i = 0; i < System::NOUTPUTS; i++) output[i] = (Stored) values[i];
}

// Integration of one wavenumber. Rows of the arrays with one more row than there are steps are for the start of each step, then the end of the last one.
template <typename Stored, class Content, int DOUBLE_PHASES>
struct Mode {
    static constexpr int STATE_SIZE = Layout<Content>::SIZE, NOUTPUTS = 2 * Content::NOBSERVED;
    // Bit p of DOUBLE_PHASES selects double precision in phase p.
    template <int PHASE>
    using SystemOf = typename Phase<typename std::conditional<((DOUBLE_PHASES >> PHASE) & 1) != 0, double, Stored>::type, Content, PHASE>::System;

    double k;
    Table<Stored, Content> table;
    double x_start;
    const double *step_ends;
    const int *phase_ends;  // index of the first step after each phase

    HOSTDEVICE int nsteps() const {return phase_ends[NPHASES - 1];}
    HOSTDEVICE double step_start(int istep) const {return istep > 0 ? step_ends[istep - 1] : x_start;}

    // Steps first to last - 1. trajectory, if any, keeps the state itself, for the adjoint.
    template <class System>
    HOSTDEVICE void integrate_phase(int first, int last, double *full, Stored *output, double *trajectory) const {
        using Real = typename System::Real;
        if (first >= last) return;
        const Wavenumber<Real> wavenumber(k);
        Real y[System::NEXTENDED];
        Workspace<System> work;
        load_state<System>(full, y);
        for (int istep = first; istep < last; istep++) {
            const double x = step_start(istep), step = step_ends[istep] - x;
            if (trajectory != nullptr) store_state<System>(y, trajectory + istep * STATE_SIZE);
            prepare_step(table, wavenumber, x, step, work);
            take_step(Real(step), y, work);
            observe<System>(work.rates[0], work.start, output + istep * NOUTPUTS);
            UNROLL
            for (int i = 0; i < System::SIZE; i++) y[i] = work.end[i];
        }
        store_state<System>(y, full);
        set_other_multipoles<System>(y, full);
        if (last == nsteps()) {
            Real *rate = work.rates[0];
            table.rates(wavenumber, step_start(last), rate);
            complete<System>(rate, y);
            observe<System>(rate, y, output + last * NOUTPUTS);
            if (trajectory != nullptr) store_state<System>(y, trajectory + last * STATE_SIZE);
        }
    }

    HOSTDEVICE int phase_start(int phase) const {return phase > 0 ? phase_ends[phase - 1] : 0;}

    struct IntegratePhase {
        const Mode &mode;
        double *full;
        Stored *output;
        double *trajectory;
        template <int PHASE>
        HOSTDEVICE void run() const {
            if constexpr (phase_exists<Content>(PHASE))
                mode.template integrate_phase<SystemOf<PHASE>>(mode.phase_start(PHASE), mode.phase_ends[PHASE], full, output, trajectory);
        }
    };

    HOSTDEVICE void integrate(const double *initial, Stored *output, double *trajectory) const {
        double full[STATE_SIZE];
        for (int i = 0; i < STATE_SIZE; i++) full[i] = initial[i];
        repeat<0, NPHASES>(IntegratePhase{*this, full, output, trajectory});
    }
};

}  // namespace ebax
