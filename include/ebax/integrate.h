#pragma once
// Integration of one wavenumber. The time axis is cut in phases, each with its own set of variables; a phase without steps is skipped.
#include <type_traits>
#include "rodas5p.h"
#include "synchronous.h"

namespace ebax {

// Phases, by order in time, see also steps.py
enum PhaseIndex {
    TIGHT_RELATIVISTIC,     // tight coupling of photons and baryons, while massive neutrinos are relativistic
    TIGHT,                  // tight coupling, afterwards
    TIGHT_INSIDE_HORIZON,   // the same, well inside the horizon: hierarchies of neutrinos are shorter
    FULL,                   // full hierarchies of photons
    FULL_INSIDE_HORIZON,    // the same, well inside the horizon
    WITHOUT_RADIATION,      // photons and massless neutrinos stream: they are dropped
    WITHOUT_RADIATION_SHORT // the same, for the smallest scales, much smaller than what massive neutrinos travel
};
constexpr int NPHASES = 7;

// Phases in double precision, as bits, when the others are in single precision: tight coupling, and for the scalar field of Horndeski gravity, the last ones, where it matters
template <class Content>
constexpr int PHASES_IN_DOUBLE = 1 << TIGHT_RELATIVISTIC | 1 << TIGHT | (Content::has(HORNDESKI) ? 1 << WITHOUT_RADIATION | 1 << WITHOUT_RADIATION_SHORT : 0);

// Set of variables of each phase: largest multipoles of the temperature and polarization of photons, of massless and of massive neutrinos, see Synchronous
template <typename Real, class Content, int PHASE> struct Phase;
template <typename Real, class Content> struct Phase<Real, Content, TIGHT_RELATIVISTIC> {using System = Synchronous<Real, Content, 4, 3, LONG, -1>;};
template <typename Real, class Content> struct Phase<Real, Content, TIGHT> {using System = Synchronous<Real, Content, 4, 3, LONG, LONG>;};
template <typename Real, class Content> struct Phase<Real, Content, TIGHT_INSIDE_HORIZON> {using System = Synchronous<Real, Content, 4, 3, SHORT, SHORT>;};
template <typename Real, class Content> struct Phase<Real, Content, FULL> {using System = Synchronous<Real, Content, PHOTONS, PHOTONS_POLARIZATION, LONG, LONG>;};
template <typename Real, class Content> struct Phase<Real, Content, FULL_INSIDE_HORIZON> {using System = Synchronous<Real, Content, PHOTONS, PHOTONS_POLARIZATION, SHORT, SHORT>;};
template <typename Real, class Content> struct Phase<Real, Content, WITHOUT_RADIATION> {using System = Synchronous<Real, Content, -1, -1, -1, LONG>;};
template <typename Real, class Content> struct Phase<Real, Content, WITHOUT_RADIATION_SHORT> {using System = Synchronous<Real, Content, -1, -1, -1, SHORT>;};

// Two phases only differ from the previous ones by their massive neutrinos.
template <class Content>
HOSTDEVICE constexpr bool phase_exists(int phase) {return Content::NBINS > 0 || (phase != TIGHT && phase != WITHOUT_RADIATION_SHORT);}

// Layout of the state between phases: the variables of the largest system
template <class Content>
struct Layout {
    using Full = typename Phase<double, Content, FULL>::System;
    static constexpr int SIZE = Full::SIZE;

    // Position of a variable of a system
    template <class System>
    HOSTDEVICE static constexpr int position(int variable) {
        if (variable < System::PHOTON) return variable;
        if (variable < System::POLARIZATION) return Full::PHOTON + variable - System::PHOTON;
        if (variable < System::UR) return Full::POLARIZATION + variable - System::POLARIZATION;
        if (variable < System::NCDM) return Full::UR + variable - System::UR;
        if (variable >= System::DR) return Full::DR + variable - System::DR;
        const int bin_size = System::RELATIVISTIC ? 1 : System::BIN_SIZE;
        return Full::momentum((variable - System::NCDM) / bin_size) + (variable - System::NCDM) % bin_size;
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

// At the end of a phase, the multipoles of massive neutrinos that it did not follow are those of massless ones if they are relativistic, and 0 otherwise. Those of dark radiation are 0.
template <class System, typename Real>
HOSTDEVICE void set_other_multipoles(const Real *y, double *full) {
    using Full = typename Layout<typename System::Content>::Full;
    UNROLL
    for (int bin = 0; bin < System::Content::NBINS; bin++) {
        UNROLL
        for (int l = System::BIN_SIZE; l <= LONG; l++) full[Full::momentum(bin) + l] = System::RELATIVISTIC ? (double) y[System::UR + l] : 0.;
    }
    UNROLL
    for (int l = System::LDR + 1; l <= Full::LDR; l++) full[Full::DR + l] = 0.;
}

// Its transpose. The derivatives with respect to the values that these multipoles had before the phase are 0.
template <class System, typename Real>
HOSTDEVICE void set_other_multipoles_adjoint(double *full_bar, Real *y_bar) {
    using Full = typename Layout<typename System::Content>::Full;
    UNROLL
    for (int bin = 0; bin < System::Content::NBINS; bin++) {
        UNROLL
        for (int l = System::BIN_SIZE; l <= LONG; l++) {
            if (System::RELATIVISTIC) y_bar[System::UR + l] += (Real) full_bar[Full::momentum(bin) + l];
            full_bar[Full::momentum(bin) + l] = 0.;
        }
    }
    UNROLL
    for (int l = System::LDR + 1; l <= Full::LDR; l++) full_bar[Full::DR + l] = 0.;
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

// Whether the sums or the outputs depend on a variable
template <class System>
HOSTDEVICE constexpr bool is_observed(int variable) {
    for (int i = 0; i < Sums<System>::LIST.size; i++) if (Sums<System>::LIST.terms[i].source == variable) return true;
    for (int i = 0; i < Outputs<System>::LIST.size; i++) if (Outputs<System>::LIST.terms[i].source == variable) return true;
    return false;
}

// A variable at a node of a step, after take_step
template <class System, int NODE, bool KEEP_STATES>
struct SetNode {
    using Real = typename System::Real;
    const Workspace<System, KEEP_STATES> &work;
    Real *y;
    template <int INDEX>
    HOSTDEVICE void run() const {
        using namespace rodas5p;
        if constexpr (is_observed<System>(INDEX)) {
            if (NODE == NNODES - 1) y[INDEX] = work.end[INDEX];
            else {
                y[INDEX] = work.start[INDEX];
                UNROLL_STAGES
                for (int stage = 0; stage < NSTAGES; stage++) y[INDEX] += Real(node_weight(NODE, stage)) * work.stages[stage][INDEX];
            }
        }
    }
};

// Variables that matter, sums and outputs at a node of a step, after take_step. y has System::NOBSERVED elements.
template <class System, int NODE, bool KEEP_STATES>
HOSTDEVICE void observe_node(const Workspace<System, KEEP_STATES> &work, typename System::Real *y) {
    using Real = typename System::Real;
    const Real *rate = work.rates[rodas5p::node_stage(NODE)];
    if constexpr (NODE == 0) {
        UNROLL
        for (int i = 0; i < System::NEXTENDED; i++) y[i] = work.start[i];
    }
    else {
        repeat<0, System::SIZE>(SetNode<System, NODE, KEEP_STATES>{work, y});
        complete<System>(rate, y);
    }
    set_zero<System::NOBSERVED - System::OUTPUT>(y + System::OUTPUT);
    for_each_term<Outputs<System>>(Product<Outputs<System>, Real>{rate, y, y});
}

// Outputs at all nodes of a step, after take_step
template <class System, typename Stored>
struct Observe {
    const Workspace<System> &work;
    Stored *output;
    template <int NODE>
    HOSTDEVICE void run() const {
        typename System::Real y[System::NOBSERVED];
        observe_node<System, NODE>(work, y);
        UNROLL
        for (int i = 0; i < System::NOUTPUTS; i++) output[NODE * System::NOUTPUTS + i] = (Stored) y[System::OUTPUT + i];
    }
};

// Integration of one wavenumber. The output has NNODES rows for each step.
template <typename Stored, class Content, int DOUBLE_PHASES>
struct Mode {
    static constexpr int STATE_SIZE = Layout<Content>::SIZE, STEP_NOUTPUTS = rodas5p::NNODES * Content::NOUTPUTS;
    // Bit p of DOUBLE_PHASES selects double precision in phase p.
    template <int PHASE>
    using SystemOf = typename Phase<typename std::conditional<((DOUBLE_PHASES >> PHASE) & 1) != 0, double, Stored>::type, Content, PHASE>::System;

    double k;
    Table<Stored, Content> table;
    double x_start;
    const double *step_ends;
    const int *phase_ends;  // index of the first step after each phase

    HOSTDEVICE double step_start(int istep) const {return istep > 0 ? step_ends[istep - 1] : x_start;}

    // Steps first to last - 1. trajectory, if any, keeps the state at the start of each step, for the adjoint.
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
            repeat<0, rodas5p::NNODES>(Observe<System, Stored>{work, output + istep * STEP_NOUTPUTS});
            UNROLL
            for (int i = 0; i < System::SIZE; i++) y[i] = work.end[i];
        }
        store_state<System>(y, full);
        set_other_multipoles<System>(y, full);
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
