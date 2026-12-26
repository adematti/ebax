#pragma once
// Derivatives of a function of the output of integrate_mode with respect to the table and to the initial state, given its derivatives with respect
// to the output. This is the transpose of each operation of the integration, from the last step to the first one: the result is the derivative of
// what integrate_mode computes, for fixed steps, and not a second approximation. Variables called x_bar are derivatives with respect to x.
//
// The system is linear, so that the sweep from the last step to the first one does not involve the states of the integration. These only enter the
// derivatives with respect to the table, which are independent for each step once the sweep has recorded what it knows at the end of the step.
// On a GPU, they are computed in parallel. On a CPU, the sweep includes them, which saves operations.
#include "integrate.h"

namespace ebax {

// Transpose of observe: z . (A y) is the part of the function that comes from the derivatives.
template <class System, bool WITH_TABLE, typename Real, typename Stored>
HOSTDEVICE void observe_adjoint(const Real *rate, const Real *y, const Stored *output_bar, Real *y_bar, Real *rate_bar) {
    Real z[System::SIZE], sums_bar[System::NSUMS];
    set_zero<System::SIZE>(z);
    z[CDM] = Real(output_bar[2]);
    z[BARYON] = Real(output_bar[3]);
    if constexpr (WITH_TABLE) derivative_adjoint<System>(rate, y, z, y_bar, rate_bar);
    else derivative_transposed<System>(rate, z, y_bar, sums_bar);
    y_bar[CDM] += Real(output_bar[0]);
    y_bar[BARYON] += Real(output_bar[1]);
}

// Transpose of take_step: y_bar, for the state at the end of the step, becomes that at its start. WITH_TABLE adds the derivatives with respect to the
// table; this needs y, and a call of take_step before.
template <bool WITH_TABLE, class System, typename Real, typename Stored>
HOSTDEVICE void take_step_adjoint(const Table<Stored> &table, const Wavenumber<Real> &wavenumber, double x, double step, const Real *y,
                                  const Workspace<System, WITH_TABLE> &work, const Stored *output_bar, Real *y_bar, Stored *values_bar, Stored *slopes_bar) {
    using namespace rodas5p;
    constexpr int SIZE = System::SIZE;
    const Real real_step = (Real) step, inverse_step = Real(1) / real_step;
    Real rhs_bar[NSTAGES][SIZE], states_bar[NSTAGES][SIZE], stage_bar[SIZE], from_rhs[SIZE], product[SIZE], drift_bar[SIZE], start_bar[SIZE];
    Real rate_bar[NCOLUMNS], first_rate_bar[NCOLUMNS], slope_bar[NCOLUMNS], sums_bar[System::NSUMS], sum_slopes_bar[System::NSUMS];
    if constexpr (WITH_TABLE) {
        set_zero<NCOLUMNS>(rate_bar);
        set_zero<NCOLUMNS>(first_rate_bar);
        set_zero<NCOLUMNS>(slope_bar);
    }
    ELEMENTWISE
    for (int i = 0; i < SIZE; i++) {
        drift_bar[i] = Real(0);
        start_bar[i] = y_bar[i];
    }
    UNROLL_STAGES
    for (int stage = NSTAGES - 1; stage >= 0; stage--) {
        // a stage is used by the state at the end, and by the right-hand side and the state of the following ones
        const Real in_end = Real(state_weight(END, stage));
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) {
            stage_bar[i] = in_end * y_bar[i];
            from_rhs[i] = Real(0);
        }
        UNROLL_STAGES
        for (int next = stage + 1; next < NSTAGES; next++) {
            const Real in_state = Real(state_weight(next, stage)), in_rhs = Real(stage_weight(next, stage));
            ELEMENTWISE
            for (int i = 0; i < SIZE; i++) {
                stage_bar[i] += in_state * states_bar[next][i];
                from_rhs[i] += in_rhs * rhs_bar[next][i];
            }
        }
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) stage_bar[i] += inverse_step * from_rhs[i];
        Real *z = rhs_bar[stage];
        System::solve_adjoint(work.rates[0], work.factor, stage_bar, z);
        if constexpr (WITH_TABLE) {
            derivative_adjoint<System>(work.rates[0], work.stages[stage], z, product, first_rate_bar);  // shift - A also depends on the rates
            derivative_adjoint<System>(work.rates[time_index(stage)], work.states[stage], z, product, rate_bar);
            if (stage < NTIMES) {
                interpolate_adjoint(values_bar, table, wavenumber, x + stage_time(stage) * step, rate_bar);
                set_zero<NCOLUMNS>(rate_bar);
            }
        }
        else derivative_transposed<System>(work.rates[time_index(stage)], z, product, sums_bar);
        const Real in_drift = real_step * Real(drift_weight(stage));
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) {
            states_bar[stage][i] = product[i];
            start_bar[i] += product[i];
            drift_bar[i] += in_drift * z[i];
        }
    }
    if constexpr (WITH_TABLE) drift_adjoint<System>(work.rates[0], work.slopes, y, drift_bar, product, first_rate_bar, slope_bar);
    else drift_transposed<System>(work.rates[0], work.slopes, drift_bar, product, sums_bar, sum_slopes_bar);
    observe_adjoint<System, WITH_TABLE>(work.rates[0], y, output_bar, y_bar, first_rate_bar);
    ELEMENTWISE
    for (int i = 0; i < SIZE; i++) y_bar[i] += start_bar[i] + product[i];
    if constexpr (WITH_TABLE) {
        interpolate_adjoint(values_bar, table, wavenumber, x, first_rate_bar);
        interpolate_adjoint(slopes_bar, table, wavenumber, x, slope_bar);
    }
}

// Arguments of the adjoint of one wavenumber. values_bar and slopes_bar are shared between wavenumbers: the derivatives are added to them.
template <typename Stored>
struct AdjointMode {
    double k;
    Table<Stored> table;
    double x_start;
    const double *step_ends;
    const int *phase_ends;
    const double *trajectory;  // states recorded by integrate_mode
    const Stored *output_bar;
    Stored *values_bar, *slopes_bar;
    double *trajectory_bar;  // derivatives with respect to the state at the end of each step, recorded by the sweep

    HOSTDEVICE double step_start(int istep) const {return istep > 0 ? step_ends[istep - 1] : x_start;}

    // One step, with its derivatives with respect to the table: y_bar goes from the end of the step to its start.
    template <class System, typename Real>
    HOSTDEVICE void differentiate_step(const Wavenumber<Real> &wavenumber, int istep, Workspace<System, true> &work, Real *y_bar) const {
        const double x = step_start(istep), step = step_ends[istep] - x;
        Real y[System::SIZE];
        ELEMENTWISE
        for (int i = 0; i < System::SIZE; i++) y[i] = (Real) trajectory[istep * STATE_SIZE + i];
        prepare_step(table, wavenumber, x, step, work);
        take_step(Real(step), y, work);
        take_step_adjoint<true>(table, wavenumber, x, step, y, work, output_bar + istep * NOUTPUTS, y_bar, values_bar, slopes_bar);
    }

    // Transpose of integrate_phase, with full_bar in place of full. WITH_TABLE includes the derivatives with respect to the table; otherwise,
    // trajectory_bar is recorded for run_step.
    template <bool WITH_TABLE, class System>
    HOSTDEVICE void run_phase(int first, int last, double *full_bar) const {
        using Real = typename System::Real;
        if (first >= last) return;
        const Wavenumber<Real> wavenumber(k);
        Real y_bar[System::SIZE];
        Workspace<System, WITH_TABLE> work;
        load_state<System>(full_bar, y_bar);
        for (int istep = last - 1; istep >= first; istep--) {
            if constexpr (WITH_TABLE) differentiate_step(wavenumber, istep, work, y_bar);
            else {
                const double x = step_start(istep), step = step_ends[istep] - x;
                ELEMENTWISE
                for (int i = 0; i < System::SIZE; i++) trajectory_bar[istep * STATE_SIZE + i] = y_bar[i];
                prepare_step(table, wavenumber, x, step, work);
                take_step_adjoint<false>(table, wavenumber, x, step, (const Real *) nullptr, work, output_bar + istep * NOUTPUTS, y_bar, values_bar, slopes_bar);
            }
        }
        for (int i = 0; i < STATE_SIZE; i++) full_bar[i] = 0.;  // the variables that the phase does not follow have no effect
        store_state<System>(y_bar, full_bar);
    }

    // Sweep over all steps. initial_bar is overwritten.
    template <bool WITH_TABLE, int DOUBLE_PHASES>
    HOSTDEVICE void run(double *initial_bar) const {
        double full[STATE_SIZE], full_bar[STATE_SIZE] = {0.}, rate[NCOLUMNS], rate_bar[NCOLUMNS] = {0.};
        const Wavenumber<double> wavenumber(k);
        const int nsteps = phase_ends[4];
        const double x_end = step_start(nsteps);
        for (int i = 0; i < STATE_SIZE; i++) full[i] = trajectory[nsteps * STATE_SIZE + i];
        interpolate(table.values, table, wavenumber, x_end, rate);
        if (phase_ends[4] > phase_ends[3]) observe_adjoint<Streaming<double>, true>(rate, full, output_bar + nsteps * NOUTPUTS, full_bar, rate_bar);
        else observe_adjoint<Full<double>, true>(rate, full, output_bar + nsteps * NOUTPUTS, full_bar, rate_bar);
        interpolate_adjoint(values_bar, table, wavenumber, x_end, rate_bar);
        run_phase<WITH_TABLE, SystemOf<Stored, DOUBLE_PHASES, 4>>(phase_ends[3], phase_ends[4], full_bar);
        run_phase<WITH_TABLE, SystemOf<Stored, DOUBLE_PHASES, 3>>(phase_ends[2], phase_ends[3], full_bar);
        run_phase<WITH_TABLE, SystemOf<Stored, DOUBLE_PHASES, 2>>(phase_ends[1], phase_ends[2], full_bar);
        run_phase<WITH_TABLE, SystemOf<Stored, DOUBLE_PHASES, 1>>(phase_ends[0], phase_ends[1], full_bar);
        run_phase<WITH_TABLE, SystemOf<Stored, DOUBLE_PHASES, 0>>(0, phase_ends[0], full_bar);
        for (int i = 0; i < STATE_SIZE; i++) initial_bar[i] = full_bar[i];
    }

    template <class System>
    HOSTDEVICE void run_step_as(int istep) const {
        using Real = typename System::Real;
        Real y_bar[System::SIZE];
        ELEMENTWISE
        for (int i = 0; i < System::SIZE; i++) y_bar[i] = (Real) trajectory_bar[istep * STATE_SIZE + i];
        Workspace<System, true> work;
        differentiate_step(Wavenumber<Real>(k), istep, work, y_bar);
    }

    // Derivatives of one step with respect to the table, after the sweep.
    template <int DOUBLE_PHASES>
    HOSTDEVICE void run_step(int istep) const {
        if (istep >= phase_ends[4]) return;
        if (istep >= phase_ends[3]) run_step_as<SystemOf<Stored, DOUBLE_PHASES, 4>>(istep);
        else if (istep >= phase_ends[2]) run_step_as<SystemOf<Stored, DOUBLE_PHASES, 3>>(istep);
        else if (istep >= phase_ends[1]) run_step_as<SystemOf<Stored, DOUBLE_PHASES, 2>>(istep);
        else if (istep >= phase_ends[0]) run_step_as<SystemOf<Stored, DOUBLE_PHASES, 1>>(istep);
        else run_step_as<SystemOf<Stored, DOUBLE_PHASES, 0>>(istep);
    }
};

}  // namespace ebax
