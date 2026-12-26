#pragma once
// Integration of one wavenumber. The time axis is cut in phases, each with its own set of variables; a phase without steps is skipped.
#include <type_traits>
#include "rodas5p.h"
#include "synchronous.h"

namespace ebax {

constexpr int NPHASES = 5;

// Set of variables of each phase
template <typename Real, class Content, int PHASE> struct Phase;
template <typename Real, class Content> struct Phase<Real, Content, 0> {using System = Synchronous<Real, Content, 4, 3, 17>;};  // tight coupling
template <typename Real, class Content> struct Phase<Real, Content, 1> {using System = Synchronous<Real, Content, 4, 3, 2>;};  // the same, fluid of massless neutrinos
template <typename Real, class Content> struct Phase<Real, Content, 2> {using System = Synchronous<Real, Content, 12, 10, 17>;};
template <typename Real, class Content> struct Phase<Real, Content, 3> {using System = Synchronous<Real, Content, 12, 10, 2>;};  // the same, fluid of massless neutrinos
template <typename Real, class Content> struct Phase<Real, Content, 4> {using System = Synchronous<Real, Content, -1, -1, -1>;};  // streaming

// Layout of the state between phases: the variables of the largest system
template <class Content>
struct Layout {
    using Full = typename Phase<double, Content, 2>::System;
    static constexpr int SIZE = Full::SIZE;

    // Position of a variable of a system
    template <class System>
    HOSTDEVICE static constexpr int position(int variable) {
        if (variable < System::PHOTON) return variable;
        if (variable < System::POLARIZATION) return Full::PHOTON + variable - System::PHOTON;
        if (variable < System::NEUTRINO) return Full::POLARIZATION + variable - System::POLARIZATION;
        if (variable < System::MASSIVE) return Full::NEUTRINO + variable - System::NEUTRINO;
        return Full::MASSIVE + variable - System::MASSIVE;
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
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) {
            u[i] = y[i];
            rhs[i] = Real(0);
        }
        UNROLL_STAGES
        for (int previous = 0; previous < stage; previous++) {
            const Real in_state = Real(state_weight(stage, previous)), in_rhs = stage < NSTAGES ? Real(stage_weight(stage < NSTAGES ? stage : 0, previous)) : Real(0);
            const Real *values = work.stages[previous];
            ELEMENTWISE
            for (int i = 0; i < SIZE; i++) {
                u[i] += in_state * values[i];
                rhs[i] += in_rhs * values[i];
            }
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
        if (last == nsteps()) {
            Real *rate = work.rates[0];
            table.rates(wavenumber, step_start(last), rate);
            complete<System>(rate, y);
            observe<System>(rate, y, output + last * NOUTPUTS);
            if (trajectory != nullptr) store_state<System>(y, trajectory + last * STATE_SIZE);
        }
    }

    HOSTDEVICE void integrate(const double *initial, Stored *output, double *trajectory) const {
        double full[STATE_SIZE];
        for (int i = 0; i < STATE_SIZE; i++) full[i] = initial[i];
        integrate_phase<SystemOf<0>>(0, phase_ends[0], full, output, trajectory);
        integrate_phase<SystemOf<1>>(phase_ends[0], phase_ends[1], full, output, trajectory);
        integrate_phase<SystemOf<2>>(phase_ends[1], phase_ends[2], full, output, trajectory);
        integrate_phase<SystemOf<3>>(phase_ends[2], phase_ends[3], full, output, trajectory);
        integrate_phase<SystemOf<4>>(phase_ends[3], phase_ends[4], full, output, trajectory);
    }
};

}  // namespace ebax
