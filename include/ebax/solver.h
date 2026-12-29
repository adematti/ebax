#pragma once
// Solution of (shift - A) z = r and of its transpose, for a system declared by its terms, see linear.h.
//
// The unknowns are the variables and the sums, so that the matrix is sparse. It is factorized as a product of triangular matrices without pivoting. Unknowns
// are eliminated in a fixed order: the variables from the last one to the first one, which follows each hierarchy of multipoles from its end, then the sums.
// The compiler finds which elements are not zero, and generates the arithmetic for these alone.
#include "linear.h"

namespace ebax {

template <class System>
struct Elimination {
    static constexpr int SIZE = System::NEXTENDED, CAPACITY = 24 * SIZE;

    struct Element {
        int row = 0, column = 0, entry = 0;
    };
    // entry[target] = 1 / entry[target] for left < 0, entry[target] *= entry[left] for right < 0, otherwise entry[target] -= entry[left] * entry[right]
    struct Operation {
        int target = 0, left = -1, right = -1;
    };
    struct Plan {
        int entry[SIZE][SIZE] = {};  // position of each element in the array of those that are not zero, -1 for zeros
        Element lower[CAPACITY], upper[CAPACITY];  // elements of the triangular matrices, by order of elimination; the diagonal is in the upper one
        Operation operations[CAPACITY];
        int nentries = 0, nlower = 0, nupper = 0, noperations = 0;
    };

    static constexpr int pivot(int step) {return step < System::SIZE ? System::SIZE - 1 - step : step;}

    static constexpr Plan make_plan() {
        Plan plan;
        bool filled[SIZE][SIZE] = {};
        for (int i = 0; i < SIZE; i++) filled[i][i] = true;
        for (int i = 0; i < Equations<System>::LIST.size; i++) filled[Equations<System>::LIST.terms[i].target][Equations<System>::LIST.terms[i].source] = true;
        for (int i = 0; i < Sums<System>::LIST.size; i++) filled[Sums<System>::LIST.terms[i].target][Sums<System>::LIST.terms[i].source] = true;
        // the elimination of an unknown couples those it was coupled to
        for (int step = 0; step < SIZE; step++) {
            for (int next = step + 1; next < SIZE; next++) {
                if (!filled[pivot(next)][pivot(step)]) continue;
                for (int other = step + 1; other < SIZE; other++) {
                    if (filled[pivot(step)][pivot(other)]) filled[pivot(next)][pivot(other)] = true;
                }
            }
        }
        for (int row = 0; row < SIZE; row++) {
            for (int column = 0; column < SIZE; column++) plan.entry[row][column] = filled[row][column] ? plan.nentries++ : -1;
        }
        for (int step = 0; step < SIZE; step++) {
            const int p = pivot(step), diagonal = plan.entry[p][p], first_upper = plan.nupper;
            plan.upper[plan.nupper++] = {p, p, diagonal};
            plan.operations[plan.noperations++] = {diagonal, -1, -1};
            for (int next = step + 1; next < SIZE; next++) {
                const int column = pivot(next);
                if (filled[p][column]) plan.upper[plan.nupper++] = {p, column, plan.entry[p][column]};
            }
            for (int next = step + 1; next < SIZE; next++) {
                const int row = pivot(next), left = plan.entry[row][p];
                if (!filled[row][p]) continue;
                plan.lower[plan.nlower++] = {row, p, left};
                plan.operations[plan.noperations++] = {left, diagonal, -1};
                for (int i = first_upper + 1; i < plan.nupper; i++)
                    plan.operations[plan.noperations++] = {plan.entry[row][plan.upper[i].column], left, plan.upper[i].entry};
            }
        }
        return plan;
    }
};

template <class System> struct PlanOf {static constexpr typename Elimination<System>::Plan PLAN = Elimination<System>::make_plan();};

template <class System, typename Real>
struct Factor {
    Real entry[PlanOf<System>::PLAN.nentries];
};

template <class System, class Terms, typename Real>
struct SubtractTerm {
    const Real *rate;
    Real *entry;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr Term term = Terms::LIST.terms[INDEX];
        constexpr int position = PlanOf<System>::PLAN.entry[term.target][term.source];
        entry[position] -= weigh<term.coefficient>(rate, term.factor);
    }
};

template <class System, typename Real>
struct SetDiagonal {
    Real shift, *entry;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr int position = PlanOf<System>::PLAN.entry[INDEX][INDEX];
        entry[position] = INDEX < System::SIZE ? shift : Real(1);
    }
};

template <class System, typename Real>
struct Eliminate {
    Real *entry;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr typename Elimination<System>::Operation operation = PlanOf<System>::PLAN.operations[INDEX];
        if constexpr (operation.left < 0) entry[operation.target] = Real(1) / entry[operation.target];
        else if constexpr (operation.right < 0) entry[operation.target] *= entry[operation.left];
        else entry[operation.target] -= entry[operation.left] * entry[operation.right];
    }
};

// Triangular solves, in place
template <class System, bool TRANSPOSED, typename Real>
struct SolveLower {
    const Real *entry;
    Real *z;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr typename Elimination<System>::Element element = PlanOf<System>::PLAN.lower[TRANSPOSED ? PlanOf<System>::PLAN.nlower - 1 - INDEX : INDEX];
        if constexpr (TRANSPOSED) z[element.column] -= entry[element.entry] * z[element.row];
        else z[element.row] -= entry[element.entry] * z[element.column];
    }
};

template <class System, bool TRANSPOSED, typename Real>
struct SolveUpper {
    const Real *entry;
    Real *z;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr typename Elimination<System>::Element element = PlanOf<System>::PLAN.upper[TRANSPOSED ? INDEX : PlanOf<System>::PLAN.nupper - 1 - INDEX];
        if constexpr (element.row == element.column) z[element.row] *= entry[element.entry];
        else if constexpr (TRANSPOSED) z[element.column] -= entry[element.entry] * z[element.row];
        else z[element.row] -= entry[element.entry] * z[element.column];
    }
};

template <class System, typename Real>
HOSTDEVICE void factorize(const Real *rate, Real shift, Factor<System, Real> &factor) {
    set_zero<PlanOf<System>::PLAN.nentries>(factor.entry);
    repeat<0, System::NEXTENDED>(SetDiagonal<System, Real>{shift, factor.entry});
    for_each_term<Equations<System>>(SubtractTerm<System, Equations<System>, Real>{rate, factor.entry});
    for_each_term<Sums<System>>(SubtractTerm<System, Sums<System>, Real>{rate, factor.entry});
    repeat<0, PlanOf<System>::PLAN.noperations>(Eliminate<System, Real>{factor.entry});
}

// (shift - A) z = rhs. z is extended, and comes with its sums.
template <class System, typename Real>
HOSTDEVICE void solve(const Factor<System, Real> &factor, const Real *rhs, Real *z) {
    UNROLL
    for (int i = 0; i < System::NEXTENDED; i++) z[i] = i < System::SIZE ? rhs[i < System::SIZE ? i : 0] : Real(0);
    repeat<0, PlanOf<System>::PLAN.nlower>(SolveLower<System, false, Real>{factor.entry, z});
    repeat<0, PlanOf<System>::PLAN.nupper>(SolveUpper<System, false, Real>{factor.entry, z});
}

// transpose(shift - A) z = rhs. z is extended: its sums are the derivatives with respect to the sums of the solution of solve.
template <class System, typename Real>
HOSTDEVICE void solve_transposed(const Factor<System, Real> &factor, const Real *rhs, Real *z) {
    UNROLL
    for (int i = 0; i < System::NEXTENDED; i++) z[i] = i < System::SIZE ? rhs[i < System::SIZE ? i : 0] : Real(0);
    repeat<0, PlanOf<System>::PLAN.nupper>(SolveUpper<System, true, Real>{factor.entry, z});
    repeat<0, PlanOf<System>::PLAN.nlower>(SolveLower<System, true, Real>{factor.entry, z});
}

}  // namespace ebax
