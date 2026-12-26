#pragma once
// Integration of one wavenumber. The time axis is cut in phases, each with its own set of variables; a phase without steps is skipped.
#include <type_traits>
#include "common.h"
#include "rodas5p.h"
#include "synchronous.h"

namespace ebax {

// Between phases, the state is kept in the layout of the largest system.
template <typename Real>
using Full = Hierarchies<Real, 12, 10, 17>;

constexpr int NPHASES = 5, STATE_SIZE = Full<double>::SIZE;
constexpr int NOUTPUTS = 4;  // delta_cdm, delta_baryon and their derivatives with respect to ln(a)

template <typename Real, int PHASE> struct Phase;
template <typename Real> struct Phase<Real, 0> {using System = Hierarchies<Real, 4, 3, 17>;};  // tight coupling
template <typename Real> struct Phase<Real, 1> {using System = Hierarchies<Real, 4, 3, 2>;};  // tight coupling, neutrino fluid
template <typename Real> struct Phase<Real, 2> {using System = Full<Real>;};
template <typename Real> struct Phase<Real, 3> {using System = Hierarchies<Real, 12, 10, 2>;};  // neutrino fluid
template <typename Real> struct Phase<Real, 4> {using System = Streaming<Real>;};

template <int SIZE_FROM, int SIZE_TO, typename From, typename To>
HOSTDEVICE void copy_chain(const From *from, To *to) {
    UNROLL
    for (int l = 0; l < SIZE_TO; l++) to[l] = l < SIZE_FROM ? To(from[l < SIZE_FROM ? l : 0]) : To(0);
}

template <class System, typename Real>
HOSTDEVICE void load_state(const double *full, Real *y) {
    copy_chain<NCORE, NCORE>(full, y);
    if constexpr (System::SIZE > NCORE) {
        copy_chain<Full<Real>::SIZE_PHOTON, System::SIZE_PHOTON>(full + Full<Real>::PHOTON, y + System::PHOTON);
        copy_chain<Full<Real>::SIZE_POLARIZATION, System::SIZE_POLARIZATION>(full + Full<Real>::POLARIZATION, y + System::POLARIZATION);
        copy_chain<Full<Real>::SIZE_NEUTRINO, System::SIZE_NEUTRINO>(full + Full<Real>::NEUTRINO, y + System::NEUTRINO);
    }
}

template <class System, typename Real>
HOSTDEVICE void store_state(const Real *y, double *full) {
    copy_chain<NCORE, NCORE>(y, full);
    if constexpr (System::SIZE > NCORE) {
        copy_chain<System::SIZE_PHOTON, Full<Real>::SIZE_PHOTON>(y + System::PHOTON, full + Full<Real>::PHOTON);
        copy_chain<System::SIZE_POLARIZATION, Full<Real>::SIZE_POLARIZATION>(y + System::POLARIZATION, full + Full<Real>::POLARIZATION);
        copy_chain<System::SIZE_NEUTRINO, Full<Real>::SIZE_NEUTRINO>(y + System::NEUTRINO, full + Full<Real>::NEUTRINO);
    }
}

// Work arrays of a step. The state at each stage is only kept for the adjoint.
template <class System, bool KEEP_STATES = false>
struct Workspace {
    using Real = typename System::Real;
    Real stages[rodas5p::NSTAGES][System::SIZE], states[KEEP_STATES ? rodas5p::NSTAGES : 1][System::SIZE], end[System::SIZE];
    Real rates[rodas5p::NTIMES][NCOLUMNS], slopes[NCOLUMNS], drift[System::SIZE];
    typename System::Factor factor;
};

// Everything in a step from x to x + step that does not depend on the state.
template <class System, bool KEEP_STATES, typename Real, typename Stored>
HOSTDEVICE void prepare_step(const Table<Stored> &table, const Wavenumber<Real> &wavenumber, double x, double step, Workspace<System, KEEP_STATES> &work) {
    using namespace rodas5p;
    interpolate(table.slopes, table, wavenumber, x, work.slopes);
    UNROLL_STAGES
    for (int time = 0; time < NTIMES; time++) interpolate(table.values, table, wavenumber, x + stage_time(time) * step, work.rates[time]);
    System::factorize(work.rates[0], Real(1) / (Real(step) * Real(GAMMA)), work.factor);
}

// One step, after prepare_step. The new state is work.end, and the last stage estimates its error.
template <class System, bool KEEP_STATES, typename Real>
HOSTDEVICE void take_step(Real step, const Real *y, Workspace<System, KEEP_STATES> &work) {
    using namespace rodas5p;
    constexpr int SIZE = System::SIZE;
    const Real inverse_step = Real(1) / step;
    drift<System>(work.rates[0], work.slopes, y, work.drift);
    Real u[SIZE], rhs[SIZE], slope[SIZE];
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
        derivative<System>(work.rates[time_index(stage)], u, slope);
        const Real in_drift = step * Real(drift_weight(stage));
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) rhs[i] = inverse_step * rhs[i] + slope[i] + in_drift * work.drift[i];
        if constexpr (KEEP_STATES) {
            ELEMENTWISE
            for (int i = 0; i < SIZE; i++) work.states[stage][i] = u[i];
        }
        System::solve(work.rates[0], work.factor, rhs, work.stages[stage]);
    }
    ELEMENTWISE
    for (int i = 0; i < SIZE; i++) work.end[i] = u[i];
}

// What is kept of the state y: delta_cdm, delta_baryon and their derivatives with respect to ln(a).
template <class System, typename Real, typename Stored>
HOSTDEVICE void observe(const Real *rate, const Real *y, Stored *output) {
    Real slopes[System::SIZE];
    derivative<System>(rate, y, slopes);
    output[0] = Stored(y[CDM]);
    output[1] = Stored(y[BARYON]);
    output[2] = Stored(slopes[CDM]);
    output[3] = Stored(slopes[BARYON]);
}

// Steps from step_ends[first - 1] (x for the first one) to step_ends[last - 1]. output has one row per step, for the state at its start.
// trajectory, if any, keeps the state itself, for the adjoint.
template <class System, typename Stored>
HOSTDEVICE void integrate_phase(double k, const Table<Stored> &table, const double *step_ends, int first, int last, double &x, double *full, Stored *output, double *trajectory) {
    using Real = typename System::Real;
    if (first >= last) return;
    const Wavenumber<Real> wavenumber(k);
    Real y[System::SIZE];
    Workspace<System> work;
    load_state<System>(full, y);
    for (int istep = first; istep < last; istep++) {
        const double end = step_ends[istep];
        if (trajectory != nullptr) {
            UNROLL
            for (int i = 0; i < System::SIZE; i++) trajectory[istep * STATE_SIZE + i] = y[i];
        }
        prepare_step(table, wavenumber, x, end - x, work);
        take_step(Real(end - x), y, work);
        observe<System>(work.rates[0], y, output + istep * NOUTPUTS);
        UNROLL
        for (int i = 0; i < System::SIZE; i++) y[i] = work.end[i];
        x = end;
    }
    store_state<System>(y, full);
}

// Precision of each phase: bit p of DOUBLE_PHASES selects double precision in phase p.
template <typename Stored, int DOUBLE_PHASES, int PHASE>
using SystemOf = typename Phase<typename std::conditional<((DOUBLE_PHASES >> PHASE) & 1) != 0, double, Stored>::type, PHASE>::System;

// phase_ends[p] is the index of the first step after phase p. output has one more row than there are steps, and trajectory, if any, as many.
template <int DOUBLE_PHASES, typename Stored>
HOSTDEVICE void integrate_mode(double k, const Table<Stored> &table, double x, const double *initial, const double *step_ends, const int *phase_ends,
                               Stored *output, double *trajectory) {
    double full[STATE_SIZE];
    for (int i = 0; i < STATE_SIZE; i++) full[i] = initial[i];
    integrate_phase<SystemOf<Stored, DOUBLE_PHASES, 0>>(k, table, step_ends, 0, phase_ends[0], x, full, output, trajectory);
    integrate_phase<SystemOf<Stored, DOUBLE_PHASES, 1>>(k, table, step_ends, phase_ends[0], phase_ends[1], x, full, output, trajectory);
    integrate_phase<SystemOf<Stored, DOUBLE_PHASES, 2>>(k, table, step_ends, phase_ends[1], phase_ends[2], x, full, output, trajectory);
    integrate_phase<SystemOf<Stored, DOUBLE_PHASES, 3>>(k, table, step_ends, phase_ends[2], phase_ends[3], x, full, output, trajectory);
    integrate_phase<SystemOf<Stored, DOUBLE_PHASES, 4>>(k, table, step_ends, phase_ends[3], phase_ends[4], x, full, output, trajectory);
    double rate[NCOLUMNS];
    interpolate(table.values, table, Wavenumber<double>(k), x, rate);
    Stored *last = output + phase_ends[4] * NOUTPUTS;
    if (phase_ends[4] > phase_ends[3]) observe<Streaming<double>>(rate, full, last);
    else observe<Full<double>>(rate, full, last);  // the derivatives of the first variables do not depend on the truncation
    if (trajectory != nullptr) {
        for (int i = 0; i < STATE_SIZE; i++) trajectory[phase_ends[4] * STATE_SIZE + i] = full[i];
    }
}

}  // namespace ebax
