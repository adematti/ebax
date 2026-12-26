#pragma once
// Derivatives of a function of the output of integrate_mode with respect to the table and to the initial state, given its derivatives with respect
// to the output. This is the transpose of each operation of the integration, from the last step to the first one: the result is the derivative of
// what integrate_mode computes, for fixed steps, and not a second approximation. Variables called x_bar are derivatives with respect to x.
#include "integrate.h"

namespace ebax {

template <class System>
struct AdjointWorkspace {
    using Real = typename System::Real;
    static constexpr int NSTAGES = rodas5p::NSTAGES;
    Workspace<System, true> forward;
    Real u[System::SIZE], z[System::SIZE], product[System::SIZE];
    Real rhs_bar[System::SIZE][NSTAGES], state_bar[System::SIZE][NSTAGES], drift_bar[System::SIZE];
    Real rates_bar[Workspace<System>::NTIMES][NCOLUMNS], slopes_bar[NCOLUMNS];
};

// Transpose of observe: z . (A y) is the part of the function that comes from the derivatives.
template <class System, typename Real, typename Stored>
HOSTDEVICE void observe_adjoint(const Real *rate, const Real *y, const Stored *output_bar, Real *y_bar, Real *rate_bar) {
    Real z[System::SIZE];
    set_zero<System::SIZE>(z);
    z[CDM] = Real(output_bar[2]);
    z[BARYON] = Real(output_bar[3]);
    derivative_adjoint<System>(rate, y, z, y_bar, rate_bar);
    y_bar[CDM] += Real(output_bar[0]);
    y_bar[BARYON] += Real(output_bar[1]);
}

// Transpose of evaluate_stage. end_bar is for the state at the end of the step, u + stages[7].
template <int STAGE, class System, typename Real>
HOSTDEVICE_STAGE void evaluate_stage_adjoint(Real step, const Real *end_bar, AdjointWorkspace<System> &work) {
    constexpr int SIZE = System::SIZE, NSTAGES = rodas5p::NSTAGES;
    const Workspace<System, true> &forward = work.forward;
    const Real inverse_step = Real(1) / step;
    UNROLL
    for (int i = 0; i < SIZE; i++) {
        // everything that uses this stage: the right-hand side and the state of the following ones
        Real sum = Real(0);
        UNROLL
        for (int s = STAGE + 1; s < NSTAGES; s++) sum += Real(rodas5p::stage_weight(s, STAGE)) * work.rhs_bar[i][s];
        sum *= inverse_step;
        UNROLL
        for (int s = STAGE + 1; s < 6; s++) sum += Real(rodas5p::state_weight(s, STAGE)) * work.state_bar[i][s];
        if constexpr (STAGE == 7) sum += end_bar[i];
        if constexpr (STAGE == 5 || STAGE == 6) sum += work.state_bar[i][STAGE + 1];
        work.u[i] = sum;
    }
    System::solve_adjoint(forward.rates[0], forward.factor, work.u, work.z);
    // shift - A also depends on the rates
    UNROLL
    for (int i = 0; i < SIZE; i++) {
        work.rhs_bar[i][STAGE] = work.z[i];
        work.u[i] = forward.stages[i][STAGE];
    }
    Real unused[SIZE];
    derivative_adjoint<System>(forward.rates[0], work.u, work.z, unused, work.rates_bar[0]);
    UNROLL
    for (int i = 0; i < SIZE; i++) work.u[i] = forward.states[i][STAGE];
    constexpr int time = Workspace<System>::time_index(STAGE);
    derivative_adjoint<System>(forward.rates[time], work.u, work.z, work.product, work.rates_bar[time]);
    UNROLL
    for (int i = 0; i < SIZE; i++) {
        if constexpr (STAGE == 7) work.product[i] += end_bar[i];
        if constexpr (STAGE == 5 || STAGE == 6) work.product[i] += work.state_bar[i][STAGE + 1];
        work.state_bar[i][STAGE] = work.product[i];
        if constexpr (STAGE < 5) work.drift_bar[i] += step * Real(rodas5p::drift_weight(STAGE)) * work.z[i];
    }
}

// Transpose of integrate_phase, with full_bar in place of full.
template <class System, typename Stored>
HOSTDEVICE void integrate_phase_adjoint(double k, const Table<Stored> &table, const double *step_ends, int first, int last, double x_start, const double *trajectory,
                                        const Stored *output_bar, double *full_bar, Stored *values_bar, Stored *slopes_bar) {
    using Real = typename System::Real;
    if (first >= last) return;
    const Wavenumber<Real> wavenumber(k);
    Real y[System::SIZE], y_bar[System::SIZE];
    AdjointWorkspace<System> work;
    load_state<System>(full_bar, y_bar);
    for (int istep = last - 1; istep >= first; istep--) {
        const double x = istep > 0 ? step_ends[istep - 1] : x_start, step = step_ends[istep] - x;
        const Real real_step = (Real) step;
        UNROLL
        for (int i = 0; i < System::SIZE; i++) y[i] = (Real) trajectory[istep * STATE_SIZE + i];
        take_step(table, wavenumber, x, step, y, work.forward);
        UNROLL
        for (int time = 0; time < work.forward.NTIMES; time++) set_zero<NCOLUMNS>(work.rates_bar[time]);
        set_zero<NCOLUMNS>(work.slopes_bar);
        set_zero<System::SIZE>(work.drift_bar);
        evaluate_stage_adjoint<7>(real_step, y_bar, work);
        evaluate_stage_adjoint<6>(real_step, y_bar, work);
        evaluate_stage_adjoint<5>(real_step, y_bar, work);
        evaluate_stage_adjoint<4>(real_step, y_bar, work);
        evaluate_stage_adjoint<3>(real_step, y_bar, work);
        evaluate_stage_adjoint<2>(real_step, y_bar, work);
        evaluate_stage_adjoint<1>(real_step, y_bar, work);
        evaluate_stage_adjoint<0>(real_step, y_bar, work);
        observe_adjoint<System>(work.forward.rates[0], y, output_bar + istep * NOUTPUTS, y_bar, work.rates_bar[0]);
        drift_adjoint<System>(work.forward.rates[0], work.forward.slopes, y, work.drift_bar, work.product, work.rates_bar[0], work.slopes_bar);
        UNROLL
        for (int i = 0; i < System::SIZE; i++) {
            y_bar[i] += work.product[i];
            UNROLL
            for (int s = 0; s < 6; s++) y_bar[i] += work.state_bar[i][s];
        }
        UNROLL
        for (int time = 0; time < work.forward.NTIMES; time++)
            interpolate_adjoint(values_bar, table, wavenumber, x + rodas5p::stage_time(time) * step, work.rates_bar[time]);
        interpolate_adjoint(slopes_bar, table, wavenumber, x, work.slopes_bar);
    }
    for (int i = 0; i < STATE_SIZE; i++) full_bar[i] = 0.;  // the variables that the phase does not follow have no effect
    store_state<System>(y_bar, full_bar);
}

// values_bar and slopes_bar are shared between wavenumbers: the derivatives are added to them. initial_bar is overwritten.
template <int DOUBLE_PHASES, typename Stored>
HOSTDEVICE void integrate_mode_adjoint(double k, const Table<Stored> &table, double x_start, const double *step_ends, const int *phase_ends, const double *trajectory,
                                       const Stored *output_bar, Stored *values_bar, Stored *slopes_bar, double *initial_bar) {
    double full[STATE_SIZE], full_bar[STATE_SIZE] = {0.}, rate[NCOLUMNS], rate_bar[NCOLUMNS] = {0.};
    const Wavenumber<double> wavenumber(k);
    const int nsteps = phase_ends[4];
    const double x_end = nsteps > 0 ? step_ends[nsteps - 1] : x_start;
    for (int i = 0; i < STATE_SIZE; i++) full[i] = trajectory[nsteps * STATE_SIZE + i];
    interpolate(table.values, table, wavenumber, x_end, rate);
    if (phase_ends[4] > phase_ends[3]) observe_adjoint<Streaming<double>>(rate, full, output_bar + nsteps * NOUTPUTS, full_bar, rate_bar);
    else observe_adjoint<Full<double>>(rate, full, output_bar + nsteps * NOUTPUTS, full_bar, rate_bar);
    interpolate_adjoint(values_bar, table, wavenumber, x_end, rate_bar);
    integrate_phase_adjoint<SystemOf<Stored, DOUBLE_PHASES, 4>>(k, table, step_ends, phase_ends[3], phase_ends[4], x_start, trajectory, output_bar, full_bar, values_bar, slopes_bar);
    integrate_phase_adjoint<SystemOf<Stored, DOUBLE_PHASES, 3>>(k, table, step_ends, phase_ends[2], phase_ends[3], x_start, trajectory, output_bar, full_bar, values_bar, slopes_bar);
    integrate_phase_adjoint<SystemOf<Stored, DOUBLE_PHASES, 2>>(k, table, step_ends, phase_ends[1], phase_ends[2], x_start, trajectory, output_bar, full_bar, values_bar, slopes_bar);
    integrate_phase_adjoint<SystemOf<Stored, DOUBLE_PHASES, 1>>(k, table, step_ends, phase_ends[0], phase_ends[1], x_start, trajectory, output_bar, full_bar, values_bar, slopes_bar);
    integrate_phase_adjoint<SystemOf<Stored, DOUBLE_PHASES, 0>>(k, table, step_ends, 0, phase_ends[0], x_start, trajectory, output_bar, full_bar, values_bar, slopes_bar);
    for (int i = 0; i < STATE_SIZE; i++) initial_bar[i] = full_bar[i];
}

}  // namespace ebax
