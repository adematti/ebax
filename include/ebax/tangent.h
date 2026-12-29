#pragma once
// Derivative of the output of Mode::integrate in one direction, given those of the table and of the initial state. As for the adjoint, this is the derivative of each operation of
// the integration, for fixed steps. Variables called x_dot are derivatives of x. The states are integrated with their derivatives, which use the same factorized matrices.
#include "integrate.h"

namespace ebax {

// out += A_dot y + A y_dot, where A_dot comes from rate_dot
template <class Terms, typename Real>
struct ProductTangent {
    const Real *rate, *rate_dot, *y, *y_dot;
    Real *out;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr Term term = Terms::LIST.terms[INDEX];
        out[term.target] += weigh<term.coefficient>(rate, term.factor) * y_dot[term.source];
        if constexpr (term.coefficient != UNIT) out[term.target] += Real(term.factor) * rate_dot[term.coefficient] * y[term.source];
    }
};

template <class Terms, typename Real>
HOSTDEVICE void add_product_tangent(const Real *rate, const Real *rate_dot, const Real *y, const Real *y_dot, Real *out) {
    for_each_term<Terms>(ProductTangent<Terms, Real>{rate, rate_dot, y, y_dot, out});
}

// Derivatives of the sums, after complete(rate, y), from those of the variables
template <class System, typename Real>
HOSTDEVICE void complete_tangent(const Real *rate, const Real *rate_dot, const Real *y, Real *y_dot) {
    set_zero<System::NSUMS>(y_dot + System::SIZE);
    add_product_tangent<Sums<System>>(rate, rate_dot, y, y_dot, y_dot);
}

// Derivative of Drift, where terms with a constant coefficient have no slope
template <class System, class Terms, typename Real>
struct DriftTangent {
    const Real *rate, *rate_dot, *slope, *slope_dot, *y, *y_dot, *y_slope, *y_slope_dot;
    Real *out;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr Term term = Terms::LIST.terms[INDEX];
        if constexpr (term.coefficient != UNIT) out[term.target] += Real(term.factor) * (slope[term.coefficient] * y_dot[term.source] + slope_dot[term.coefficient] * y[term.source]);
        if constexpr (term.source >= System::SIZE) {
            out[term.target] += weigh<term.coefficient>(rate, term.factor) * y_slope_dot[term.source];
            if constexpr (term.coefficient != UNIT) out[term.target] += Real(term.factor) * rate_dot[term.coefficient] * y_slope[term.source];
        }
    }
};

// Derivatives of the results of drift, y_slope and out, after it
template <class System, typename Real>
HOSTDEVICE void drift_tangent(const Real *rate, const Real *rate_dot, const Real *slope, const Real *slope_dot, const Real *y, const Real *y_dot, const Real *y_slope, Real *y_slope_dot,
                              Real *out) {
    set_zero<System::NEXTENDED>(y_slope_dot);
    set_zero<System::SIZE>(out);
    for_each_term<Sums<System>>(DriftTangent<System, Sums<System>, Real>{rate, rate_dot, slope, slope_dot, y, y_dot, y_slope, y_slope_dot, y_slope_dot});
    for_each_term<Equations<System>>(DriftTangent<System, Equations<System>, Real>{rate, rate_dot, slope, slope_dot, y, y_dot, y_slope, y_slope_dot, out});
}

// Derivatives of the ratios of Table::rate_slopes
template <class Content, typename Real>
struct SetRatioSlopeTangent {
    const Real *rate, *rate_dot, *slope;
    Real *slope_dot;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr Ratio ratio = RatioAt<Content, INDEX>::VALUE;
        constexpr int POSITION = Content::NCOEFFICIENTS + INDEX;
        Real numerator = -Real(ratio.factor) * (rate_dot[POSITION] * slope[ratio.denominator] + rate[POSITION] * slope_dot[ratio.denominator] + slope[POSITION] * rate_dot[ratio.denominator]);
        if constexpr (ratio.numerator != UNIT) numerator += slope_dot[ratio.numerator];
        slope_dot[POSITION] = numerator / (Real(ratio.offset) + Real(ratio.factor) * rate[ratio.denominator]);
    }
};

// Derivatives of the rates and of their slopes, after prepare_step
template <class System, class Table, typename Real, typename Stored>
HOSTDEVICE void prepare_step_tangent(const Table &table, const Stored *values_dot, const Stored *slopes_dot, const Wavenumber<Real> &wavenumber, double x, double step,
                                     const Workspace<System, true> &work, Workspace<System> &tangent) {
    using Content = typename System::Content;
    UNROLL_STAGES
    for (int time = 0; time < rodas5p::NTIMES; time++) {
        table.interpolate_coefficients(values_dot, wavenumber, x + rodas5p::stage_time(time) * step, tangent.rates[time]);
        repeat<0, Content::NRATIOS>(SetRatioSlope<Content, Real>{work.rates[time], tangent.rates[time]});  // the derivative of a ratio, for any variable
    }
    table.interpolate_coefficients(slopes_dot, wavenumber, x, tangent.slopes);
    repeat<0, Content::NRATIOS>(SetRatioSlopeTangent<Content, Real>{work.rates[0], tangent.rates[0], work.slopes, tangent.slopes});
}

// Derivative of take_step, called before, from that of the state at the start of the step, y_dot. The result is in tangent.end.
template <class System, typename Real>
HOSTDEVICE void take_step_tangent(Real step, const Workspace<System, true> &work, const Real *y_dot, Workspace<System> &tangent) {
    using namespace rodas5p;
    constexpr int SIZE = System::SIZE, NEXTENDED = System::NEXTENDED;
    const Real inverse_step = Real(1) / step, *first_rate = work.rates[0], *first_rate_dot = tangent.rates[0];
    ELEMENTWISE
    for (int i = 0; i < SIZE; i++) tangent.start[i] = y_dot[i];
    complete_tangent<System>(first_rate, first_rate_dot, work.start, tangent.start);
    drift_tangent<System>(first_rate, first_rate_dot, work.slopes, tangent.slopes, work.start, tangent.start, work.start_slope, tangent.start_slope, tangent.drift);
    Real u_dot[NEXTENDED], rhs[SIZE], stage_dot[NEXTENDED];
    UNROLL_STAGES
    for (int stage = 0; stage <= NSTAGES; stage++) {
        if (!extends_previous(stage)) {
            ELEMENTWISE
            for (int i = 0; i < SIZE; i++) u_dot[i] = y_dot[i];
        }
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) rhs[i] = Real(0);
        UNROLL_STAGES
        for (int previous = 0; previous < stage; previous++) {
            const Real in_state = Real(state_weight(stage, previous)), in_rhs = stage < NSTAGES ? Real(stage_weight(stage < NSTAGES ? stage : 0, previous)) : Real(0);
            const Real *values = tangent.stages[previous];
            if (previous == stage - 1 || !extends_previous(stage)) {
                ELEMENTWISE
                for (int i = 0; i < SIZE; i++) u_dot[i] += in_state * values[i];
            }
            ELEMENTWISE
            for (int i = 0; i < SIZE; i++) rhs[i] += in_rhs * values[i];
        }
        if (stage == END) break;
        const Real *rate = work.rates[time_index(stage)], *rate_dot = tangent.rates[time_index(stage)], in_drift = step * Real(drift_weight(stage));
        ELEMENTWISE
        for (int i = 0; i < SIZE; i++) rhs[i] = inverse_step * rhs[i] + in_drift * tangent.drift[i];
        complete_tangent<System>(rate, rate_dot, work.states[stage], u_dot);
        add_product_tangent<Equations<System>>(rate, rate_dot, work.states[stage], u_dot, rhs);
        // the matrix, shift - A, also depends on the rates
        set_zero<SIZE>(stage_dot);
        complete_tangent<System>(first_rate, first_rate_dot, work.stages[stage], stage_dot);
        add_product_tangent<Equations<System>>(first_rate, first_rate_dot, work.stages[stage], stage_dot, rhs);
        solve<System>(work.factor, rhs, tangent.stages[stage]);
    }
    ELEMENTWISE
    for (int i = 0; i < SIZE; i++) tangent.end[i] = u_dot[i];
}

// Derivatives of the outputs at all nodes of a step, after take_step_tangent
template <class System, typename Stored>
struct ObserveTangent {
    using Real = typename System::Real;
    const Workspace<System, true> &work;
    const Workspace<System> &tangent;
    Stored *output_dot;
    template <int NODE>
    HOSTDEVICE void run() const {
        const Real *rate = work.rates[rodas5p::node_stage(NODE)], *rate_dot = tangent.rates[rodas5p::node_stage(NODE)];
        Real y[System::NOBSERVED], y_dot[System::NOBSERVED];
        observe_node<System, NODE>(work, y);
        if constexpr (NODE == 0) {
            UNROLL
            for (int i = 0; i < System::NEXTENDED; i++) y_dot[i] = tangent.start[i];
        }
        else {
            repeat<0, System::SIZE>(SetNode<System, NODE, false>{tangent, y_dot});
            complete_tangent<System>(rate, rate_dot, y, y_dot);
        }
        set_zero<System::NOBSERVED - System::OUTPUT>(y_dot + System::OUTPUT);
        add_product_tangent<Outputs<System>>(rate, rate_dot, y, y_dot, y_dot);
        UNROLL
        for (int i = 0; i < System::NOUTPUTS; i++) output_dot[NODE * System::NOUTPUTS + i] = (Stored) y_dot[System::OUTPUT + i];
    }
};

// Integration of one wavenumber, with its derivative
template <typename Stored, class Content, int DOUBLE_PHASES>
struct TangentMode : Mode<Stored, Content, DOUBLE_PHASES> {
    using Base = Mode<Stored, Content, DOUBLE_PHASES>;
    using Base::STATE_SIZE, Base::STEP_NOUTPUTS, Base::k, Base::table, Base::step_ends, Base::phase_ends, Base::step_start, Base::phase_start;

    const Stored *values_dot, *slopes_dot;
    Stored *output_dot;

    HOSTDEVICE TangentMode(const Base &mode, const Stored *values_dot, const Stored *slopes_dot, Stored *output_dot)
        : Base(mode), values_dot(values_dot), slopes_dot(slopes_dot), output_dot(output_dot) {}

    template <class System>
    HOSTDEVICE void run_phase(int first, int last, double *full, double *full_dot) const {
        using Real = typename System::Real;
        if (first >= last) return;
        const Wavenumber<Real> wavenumber(k);
        Real y[System::SIZE], y_dot[System::SIZE];
        Workspace<System, true> work;
        Workspace<System> tangent;
        load_state<System>(full, y);
        load_state<System>(full_dot, y_dot);
        for (int istep = first; istep < last; istep++) {
            const double x = step_start(istep), step = step_ends[istep] - x;
            prepare_step(table, wavenumber, x, step, work);
            take_step(Real(step), y, work);
            prepare_step_tangent(table, values_dot, slopes_dot, wavenumber, x, step, work, tangent);
            take_step_tangent(Real(step), work, y_dot, tangent);
            repeat<0, rodas5p::NNODES>(ObserveTangent<System, Stored>{work, tangent, output_dot + istep * STEP_NOUTPUTS});
            UNROLL
            for (int i = 0; i < System::SIZE; i++) {
                y[i] = work.end[i];
                y_dot[i] = tangent.end[i];
            }
        }
        // the state between phases is a linear function of that at the end of each
        store_state<System>(y, full);
        set_other_multipoles<System>(y, full);
        store_state<System>(y_dot, full_dot);
        set_other_multipoles<System>(y_dot, full_dot);
    }

    struct RunPhase {
        const TangentMode &mode;
        double *full, *full_dot;
        template <int PHASE>
        HOSTDEVICE void run() const {
            if constexpr (phase_exists<Content>(PHASE))
                mode.template run_phase<typename Base::template SystemOf<PHASE>>(mode.phase_start(PHASE), mode.phase_ends[PHASE], full, full_dot);
        }
    };

    HOSTDEVICE void run(const double *initial, const double *initial_dot) const {
        double full[STATE_SIZE], full_dot[STATE_SIZE];
        for (int i = 0; i < STATE_SIZE; i++) {
            full[i] = initial[i];
            full_dot[i] = initial_dot[i];
        }
        repeat<0, NPHASES>(RunPhase{*this, full, full_dot});
    }
};

}  // namespace ebax
