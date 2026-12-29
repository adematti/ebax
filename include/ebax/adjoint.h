#pragma once
// Derivatives of a function of the output of Mode::integrate with respect to the table and to the initial state, given its derivatives with respect
// to the output. This is the transpose of each operation of the integration, from the last step to the first one: the result is the derivative of
// what the integration computes, for fixed steps, and not a second approximation. Variables called x_bar are derivatives with respect to x.
//
// The system is linear, so that the sweep from the last step to the first one does not involve the states of the integration. These only enter the
// derivatives with respect to the table, which are independent for each step once the sweep has recorded what it knows at the end of the step.
// On a GPU, they are computed in parallel. On a CPU, the sweep includes them, which saves operations.
#include "integrate.h"

namespace ebax {

// Transpose of observe_node, given the derivatives output_bar with respect to the outputs at all nodes: derivatives with respect to the variables at this node, in
// node_bar, and to those at the start of the step. WITH_TABLE adds those with respect to the rates at this node.
template <class System, bool WITH_TABLE, typename Stored>
struct ObserveAdjoint {
    using Real = typename System::Real;
    const Workspace<System, WITH_TABLE> &work;
    const Stored *output_bar;
    Real (*node_bar)[System::NOBSERVED], *start_bar, (*rate_bar)[System::Content::NRATES];

    template <int NODE>
    HOSTDEVICE void run() const {
        const Real *rate = work.rates[rodas5p::node_stage(NODE)];
        Real *y_bar = node_bar[NODE];
        set_zero<System::NOBSERVED>(y_bar);
        UNROLL
        for (int i = 0; i < System::NOUTPUTS; i++) y_bar[System::OUTPUT + i] = (Real) output_bar[NODE * System::NOUTPUTS + i];
        for_each_term<Outputs<System>>(TransposedProduct<Outputs<System>, Real>{rate, y_bar, y_bar});
        complete_adjoint<System>(rate, y_bar);
        if constexpr (WITH_TABLE) {
            Real y[System::NOBSERVED], *bar = rate_bar[NODE];
            observe_node<System, NODE>(work, y);
            set_zero<System::Content::NRATES>(bar);
            for_each_term<Outputs<System>>(Sensitivity<Outputs<System>, Real>{y, y_bar, bar});
            for_each_term<Sums<System>>(Sensitivity<Sums<System>, Real>{y, y_bar, bar});
        }
        if (NODE == rodas5p::NNODES - 1) return;
        ELEMENTWISE
        for (int i = 0; i < System::SIZE; i++) start_bar[i] += y_bar[i];
    }
};

// Transpose of take_step and of the outputs: y_bar, for the state at the end of the step, becomes that at its start. WITH_TABLE adds the derivatives with respect
// to the table; this needs a call of take_step before.
template <bool WITH_TABLE, class System, class Table, typename Real, typename Stored>
HOSTDEVICE void take_step_adjoint(const Table &table, const Wavenumber<Real> &wavenumber, double x, double step, const Workspace<System, WITH_TABLE> &work,
                                  const Stored *output_bar, Real *y_bar, Stored *values_bar, Stored *slopes_bar) {
    using namespace rodas5p;
    constexpr int SIZE = System::SIZE, NEXTENDED = System::NEXTENDED, NRATES = System::Content::NRATES;
    const Real real_step = (Real) step, inverse_step = Real(1) / real_step;
    Real rhs_bar[NSTAGES][NEXTENDED], states_bar[NSTAGES + 1][NEXTENDED], stage_bar[SIZE], from_rhs[SIZE], drift_bar[SIZE], start_bar[NEXTENDED];
    Real from_drift[NEXTENDED], slope_from_drift[NEXTENDED], rate_bar[NRATES], slope_bar[NRATES];
    Real node_bar[NNODES][System::NOBSERVED], node_rate_bar[WITH_TABLE ? NNODES : 1][NRATES], *first_rate_bar = node_rate_bar[0];
    if constexpr (WITH_TABLE) {
        set_zero<NRATES>(rate_bar);
        set_zero<NRATES>(slope_bar);
    }
    set_zero<SIZE>(start_bar);
    repeat<0, NNODES>(ObserveAdjoint<System, WITH_TABLE, Stored>{work, output_bar, node_bar, start_bar, node_rate_bar});
    ELEMENTWISE
    for (int i = 0; i < SIZE; i++) {
        drift_bar[i] = Real(0);
        states_bar[END][i] = y_bar[i] + node_bar[NNODES - 1][i];
    }
    UNROLL_STAGES
    for (int stage = NSTAGES - 1; stage >= 0; stage--) {
        // a stage is used by the state and the right-hand side of the following ones, and by the state at the end
        const Real in_state = Real(state_weight(stage + 1, stage));
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) {
            stage_bar[i] = in_state * states_bar[stage + 1][i];
            from_rhs[i] = Real(0);
        }
        UNROLL_STAGES
        for (int next = stage + 1; next < NSTAGES; next++) {
            const Real in_next = Real(state_weight(next, stage)), in_rhs = Real(stage_weight(next, stage));
            if (next > stage + 1 && !extends_previous(next)) {
                ELEMENTWISE
                for (int i = 0; i < SIZE; i++) stage_bar[i] += in_next * states_bar[next][i];
            }
            ELEMENTWISE
            for (int i = 0; i < SIZE; i++) from_rhs[i] += in_rhs * rhs_bar[next][i];
        }
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) stage_bar[i] += inverse_step * from_rhs[i];
        UNROLL_STAGES
        for (int node = 1; node < NNODES - 1; node++) {
            const Real in_node = Real(node_weight(node, stage));
            ELEMENTWISE
            for (int i = 0; i < SIZE; i++) stage_bar[i] += in_node * node_bar[node][i];
        }
        const Real *rate = work.rates[time_index(stage)];
        Real *z = rhs_bar[stage], *product = states_bar[stage];
        solve_transposed<System>(work.factor, stage_bar, z);
        if constexpr (WITH_TABLE) add_sensitivity<System>(work.stages[stage], z, first_rate_bar);  // shift - A also depends on the rates
        derivative_transposed<System>(rate, z, product);
        if constexpr (WITH_TABLE) {
            ELEMENTWISE
            for (int i = SIZE; i < NEXTENDED; i++) z[i] = product[i];
            add_sensitivity<System>(work.states[stage], z, rate_bar);
            UNROLL_STAGES
            for (int node = 1; node < NNODES; node++) {
                if (stage != node_stage(node)) continue;
                UNROLL
                for (int i = 0; i < NRATES; i++) rate_bar[i] += node_rate_bar[node][i];
            }
            if (stage < NTIMES) {
                table.rates_adjoint(values_bar, wavenumber, x + stage_time(stage) * step, rate, rate_bar);
                set_zero<NRATES>(rate_bar);
            }
        }
        const Real in_drift = real_step * Real(drift_weight(stage));
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) drift_bar[i] += in_drift * z[i];
        if (extends_previous(stage + 1)) {
            ELEMENTWISE
            for (int i = 0; i < SIZE; i++) product[i] += states_bar[stage + 1][i];
        }
        if (!extends_previous(stage)) {
            ELEMENTWISE
            for (int i = 0; i < SIZE; i++) start_bar[i] += product[i];
        }
    }
    drift_transposed<System>(work.rates[0], work.slopes, drift_bar, from_drift, slope_from_drift);
    ELEMENTWISE
    for (int i = 0; i < SIZE; i++) y_bar[i] = start_bar[i] + from_drift[i];
    if constexpr (WITH_TABLE) {
        add_drift_sensitivity<System>(work.start, work.start_slope, drift_bar, from_drift, slope_from_drift, first_rate_bar, slope_bar);
        table.template rate_slopes_adjoint<System>(slopes_bar, wavenumber, x, work.rates[0], work.slopes, slope_bar, first_rate_bar);
        table.rates_adjoint(values_bar, wavenumber, x, work.rates[0], first_rate_bar);
    }
}

// Adjoint of the integration of one wavenumber. values_bar and slopes_bar are shared between wavenumbers: the derivatives are added to them.
template <typename Stored, class Content, int DOUBLE_PHASES>
struct AdjointMode : Mode<Stored, Content, DOUBLE_PHASES> {
    using Base = Mode<Stored, Content, DOUBLE_PHASES>;
    using Base::STATE_SIZE, Base::STEP_NOUTPUTS, Base::k, Base::table, Base::step_ends, Base::phase_ends, Base::step_start, Base::phase_start;
    template <int PHASE> using SystemOf = typename Base::template SystemOf<PHASE>;

    const double *trajectory;  // states recorded by the integration
    const Stored *output_bar;
    Stored *values_bar, *slopes_bar;
    double *trajectory_bar;  // derivatives with respect to the state at the end of each step, recorded by the sweep

    HOSTDEVICE AdjointMode(const Base &mode, const double *trajectory, const Stored *output_bar, Stored *values_bar, Stored *slopes_bar, double *trajectory_bar)
        : Base(mode), trajectory(trajectory), output_bar(output_bar), values_bar(values_bar), slopes_bar(slopes_bar), trajectory_bar(trajectory_bar) {}

    // One step, with its derivatives with respect to the table: y_bar goes from the end of the step to its start.
    template <class System, typename Real>
    HOSTDEVICE void differentiate_step(const Wavenumber<Real> &wavenumber, int istep, Workspace<System, true> &work, Real *y_bar) const {
        const double x = step_start(istep), step = step_ends[istep] - x;
        Real y[System::SIZE];
        load_state<System>(trajectory + istep * STATE_SIZE, y);
        prepare_step(table, wavenumber, x, step, work);
        take_step(Real(step), y, work);
        take_step_adjoint<true>(table, wavenumber, x, step, work, output_bar + istep * STEP_NOUTPUTS, y_bar, values_bar, slopes_bar);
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
        set_other_multipoles_adjoint<System>(full_bar, y_bar);
        for (int istep = last - 1; istep >= first; istep--) {
            if constexpr (WITH_TABLE) differentiate_step(wavenumber, istep, work, y_bar);
            else {
                const double x = step_start(istep), step = step_ends[istep] - x;
                store_state<System>(y_bar, trajectory_bar + istep * STATE_SIZE);
                prepare_step(table, wavenumber, x, step, work);
                take_step_adjoint<false>(table, wavenumber, x, step, work, output_bar + istep * STEP_NOUTPUTS, y_bar, values_bar, slopes_bar);
            }
        }
        store_state<System>(y_bar, full_bar);
    }

    // From the last phase to the first one
    template <bool WITH_TABLE>
    struct RunPhase {
        const AdjointMode &mode;
        double *full_bar;
        template <int INDEX>
        HOSTDEVICE void run() const {
            constexpr int PHASE = NPHASES - 1 - INDEX;
            if constexpr (phase_exists<Content>(PHASE)) mode.template run_phase<WITH_TABLE, SystemOf<PHASE>>(mode.phase_start(PHASE), mode.phase_ends[PHASE], full_bar);
        }
    };

    // Sweep over all steps. initial_bar is overwritten.
    template <bool WITH_TABLE>
    HOSTDEVICE void run(double *initial_bar) const {
        double full_bar[STATE_SIZE];
        for (int i = 0; i < STATE_SIZE; i++) full_bar[i] = 0.;
        repeat<0, NPHASES>(RunPhase<WITH_TABLE>{*this, full_bar});
        for (int i = 0; i < STATE_SIZE; i++) initial_bar[i] = full_bar[i];
    }

    template <class System>
    HOSTDEVICE void run_step_as(int istep) const {
        using Real = typename System::Real;
        Real y_bar[System::SIZE];
        load_state<System>(trajectory_bar + istep * STATE_SIZE, y_bar);
        Workspace<System, true> work;
        differentiate_step(Wavenumber<Real>(k), istep, work, y_bar);
    }

    struct RunStep {
        const AdjointMode &mode;
        int istep;
        template <int PHASE>
        HOSTDEVICE void run() const {
            if constexpr (phase_exists<Content>(PHASE)) {
                if (istep >= mode.phase_start(PHASE) && istep < mode.phase_ends[PHASE]) mode.template run_step_as<SystemOf<PHASE>>(istep);
            }
        }
    };

    // Derivatives of one step with respect to the table, after the sweep.
    HOSTDEVICE void run_step(int istep) const {
        repeat<0, NPHASES>(RunStep{*this, istep});
    }
};

}  // namespace ebax
