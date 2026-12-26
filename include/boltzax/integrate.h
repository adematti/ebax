#pragma once
// Integration of one wavenumber. The time axis is cut in phases, each with its own set of variables; a phase without steps is skipped.
#include <type_traits>
#include "common.h"
#include "rodas5p.h"
#include "synchronous.h"

namespace boltzax {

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

// Work arrays of a step.
template <class System>
struct Workspace {
    using Real = typename System::Real;
    Real u[System::SIZE], rhs[System::SIZE], z[System::SIZE], drift[System::SIZE], stages[System::SIZE][rodas5p::NSTAGES];
    typename System::Factor factor;
};

template <int STAGE, class System, typename Real, typename Stored>
HOSTDEVICE void evaluate_stage(Real k, Real step, const Real *first_column, const Real *column, const Real *y, Workspace<System> &work, Stored *output) {
    constexpr int SIZE = System::SIZE;
    if constexpr (STAGE == 0) {
        System::derivative(k, column, Real(1), y, work.rhs);
        output[0] = y[CDM];
        output[1] = y[BARYON];
        output[2] = work.rhs[CDM];
        output[3] = work.rhs[BARYON];
    }
    else {
        UNROLL
        for (int i = 0; i < SIZE; i++) {
            if constexpr (STAGE < 6) {
                Real sum = y[i];
                UNROLL
                for (int r = 0; r < STAGE; r++) sum += Real(rodas5p::state_weight(STAGE, r)) * work.stages[i][r];
                work.u[i] = sum;
            }
            else work.u[i] += work.stages[i][STAGE - 1];
        }
        System::derivative(k, column, Real(1), work.u, work.rhs);
    }
    const Real inverse_step = Real(1) / step;
    UNROLL
    for (int i = 0; i < SIZE; i++) {
        Real sum = Real(0);
        UNROLL
        for (int r = 0; r < STAGE; r++) sum += Real(rodas5p::stage_weight(STAGE, r)) * work.stages[i][r];
        work.rhs[i] += inverse_step * sum;
        if constexpr (STAGE < 5) work.rhs[i] += step * Real(rodas5p::drift_weight(STAGE)) * work.drift[i];
    }
    System::solve(k, first_column, work.factor, work.rhs, work.z);
    UNROLL
    for (int i = 0; i < SIZE; i++) work.stages[i][STAGE] = work.z[i];
}

// One step from x to x + step. The new state is u + stages[7], and stages[7] estimates the error.
template <class System, typename Real, typename Stored>
HOSTDEVICE void take_step(Real k, const Table<Stored> &table, double x, double step, const Real *y, Workspace<System> &work, Stored *output) {
    Real columns[6][NCOLUMNS], slopes[NCOLUMNS];
    interpolate(table.slopes, table, x, slopes);
    UNROLL
    for (int s = 0; s < 6; s++) interpolate(table.values, table, x + rodas5p::stage_time(s) * step, columns[s]);
    const Real real_step = (Real) step;
    System::drift(k, columns[0], slopes, y, work.drift);
    System::factorize(k, columns[0], Real(1) / (real_step * Real(rodas5p::GAMMA)), work.factor);
    evaluate_stage<0>(k, real_step, columns[0], columns[0], y, work, output);
    evaluate_stage<1>(k, real_step, columns[0], columns[1], y, work, output);
    evaluate_stage<2>(k, real_step, columns[0], columns[2], y, work, output);
    evaluate_stage<3>(k, real_step, columns[0], columns[3], y, work, output);
    evaluate_stage<4>(k, real_step, columns[0], columns[4], y, work, output);
    evaluate_stage<5>(k, real_step, columns[0], columns[5], y, work, output);
    evaluate_stage<6>(k, real_step, columns[0], columns[5], y, work, output);
    evaluate_stage<7>(k, real_step, columns[0], columns[5], y, work, output);
}

// Steps from step_ends[first - 1] (x for the first one) to step_ends[last - 1]. output has one row per step, at its start.
template <class System, typename Stored>
HOSTDEVICE void integrate_phase(double wavenumber, const Table<Stored> &table, const double *step_ends, int first, int last, double &x, double *full, Stored *output) {
    using Real = typename System::Real;
    if (first >= last) return;
    const Real k = (Real) wavenumber;
    Real y[System::SIZE];
    Workspace<System> work;
    load_state<System>(full, y);
    for (int istep = first; istep < last; istep++) {
        const double end = step_ends[istep];
        take_step<System>(k, table, x, end - x, y, work, output + istep * NOUTPUTS);
        UNROLL
        for (int i = 0; i < System::SIZE; i++) y[i] = work.u[i] + work.stages[i][rodas5p::NSTAGES - 1];
        x = end;
    }
    store_state<System>(y, full);
}

// Precision of each phase: bit p of DOUBLE_PHASES selects double precision in phase p.
template <typename Stored, int DOUBLE_PHASES, int PHASE>
using SystemOf = typename Phase<typename std::conditional<((DOUBLE_PHASES >> PHASE) & 1) != 0, double, Stored>::type, PHASE>::System;

// phase_ends[p] is the index of the first step after phase p. output has one more row than there are steps.
template <int DOUBLE_PHASES, typename Stored>
HOSTDEVICE void integrate_mode(double k, const Table<Stored> &table, double x, const double *initial, const double *step_ends, const int *phase_ends, Stored *output) {
    double full[STATE_SIZE];
    for (int i = 0; i < STATE_SIZE; i++) full[i] = initial[i];
    integrate_phase<SystemOf<Stored, DOUBLE_PHASES, 0>>(k, table, step_ends, 0, phase_ends[0], x, full, output);
    integrate_phase<SystemOf<Stored, DOUBLE_PHASES, 1>>(k, table, step_ends, phase_ends[0], phase_ends[1], x, full, output);
    integrate_phase<SystemOf<Stored, DOUBLE_PHASES, 2>>(k, table, step_ends, phase_ends[1], phase_ends[2], x, full, output);
    integrate_phase<SystemOf<Stored, DOUBLE_PHASES, 3>>(k, table, step_ends, phase_ends[2], phase_ends[3], x, full, output);
    integrate_phase<SystemOf<Stored, DOUBLE_PHASES, 4>>(k, table, step_ends, phase_ends[3], phase_ends[4], x, full, output);
    double column[NCOLUMNS], derivative[STATE_SIZE];
    interpolate(table.values, table, x, column);
    if (phase_ends[4] > phase_ends[3]) Streaming<double>::derivative(k, column, 1., full, derivative);
    else Full<double>::derivative(k, column, 1., full, derivative);  // only used for the first variables, which do not depend on the truncation
    Stored *last = output + phase_ends[4] * NOUTPUTS;
    last[0] = (Stored) full[CDM];
    last[1] = (Stored) full[BARYON];
    last[2] = (Stored) derivative[CDM];
    last[3] = (Stored) derivative[BARYON];
}

}  // namespace boltzax
