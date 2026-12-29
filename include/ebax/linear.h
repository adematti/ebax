#pragma once
// Operations on a linear system dy / dln(a) = A y, and their transposes, from one declaration of its terms.
//
// A is a sum of constant sparse matrices times functions of time, the rates (see table.h). A system declares its terms in three functions:
//   sums(term), for a few global quantities, such as the metric, that are combinations of the variables and of the sums declared before,
//   equations(term), for the derivatives of the variables, from the variables and the sums,
//   outputs(term), for what is kept, from the variables, the sums and the outputs declared before.
// term(target, coefficient, factor, source) stands for target += factor * rate[coefficient] * source, and the coefficient UNIT for a rate of 1. Sums are numbered after
// the variables, and vectors called extended hold both; outputs are numbered after the sums. The lists of terms are known to the compiler, which sees plain
// arithmetic.
#include "table.h"

namespace ebax {

struct Term {
    int target = 0, coefficient = UNIT, source = 0;
    double factor = 0.;
};

struct TermList {
    Term terms[768];
    int size = 0;
    constexpr void operator()(int target, int coefficient, double factor, int source) {
        terms[size].target = target;
        terms[size].coefficient = coefficient;
        terms[size].source = source;
        terms[size].factor = factor;
        size++;
    }
};

// The same terms, with the position of their coefficient in the table of the content
template <class Content>
constexpr TermList locate_coefficients(TermList term) {
    for (int i = 0; i < term.size; i++) term.terms[i].coefficient = Content::position(term.terms[i].coefficient);
    return term;
}

template <class System> constexpr TermList list_sums() {TermList term; System::sums(term); return locate_coefficients<typename System::Content>(term);}
template <class System> constexpr TermList list_equations() {TermList term; System::equations(term); return locate_coefficients<typename System::Content>(term);}
template <class System> constexpr TermList list_outputs() {TermList term; System::outputs(term); return locate_coefficients<typename System::Content>(term);}
template <class System> struct Sums {static constexpr TermList LIST = list_sums<System>();};
template <class System> struct Equations {static constexpr TermList LIST = list_equations<System>();};
template <class System> struct Outputs {static constexpr TermList LIST = list_outputs<System>();};

constexpr bool has_coefficient(const TermList &term, int position) {
    for (int i = 0; i < term.size; i++) {
        if (term.terms[i].coefficient == position) return true;
    }
    return false;
}

// Whether the equations or the sums depend on the coefficient or the ratio at this position, directly or through a ratio
template <class System>
constexpr bool in_equations(int position) {
    using Content = typename System::Content;
    if (has_coefficient(Equations<System>::LIST, position) || has_coefficient(Sums<System>::LIST, position)) return true;
    for (int index = 0; index < Content::NRATIOS; index++) {
        const Ratio ratio = Content::ratio(index);
        if ((ratio.numerator == position || ratio.denominator == position) && in_equations<System>(Content::NCOEFFICIENTS + index)) return true;
    }
    return false;
}

template <class System, int INDEX> struct InEquations {static constexpr bool VALUE = in_equations<System>(INDEX);};

template <int COEFFICIENT, typename Real>
HOSTDEVICE Real weigh(const Real *rate, double factor) {
    if constexpr (COEFFICIENT == UNIT) return Real(factor);
    else return Real(factor) * rate[COEFFICIENT];
}

// out += A y
template <class Terms, typename Real>
struct Product {
    const Real *rate, *y;
    Real *out;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr Term term = Terms::LIST.terms[INDEX];
        out[term.target] += weigh<term.coefficient>(rate, term.factor) * y[term.source];
    }
};

// out += A^T z. The terms are taken backwards, for sums that depend on others.
template <class Terms, typename Real>
struct TransposedProduct {
    const Real *rate, *z;
    Real *out;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr Term term = Terms::LIST.terms[Terms::LIST.size - 1 - INDEX];
        out[term.source] += weigh<term.coefficient>(rate, term.factor) * z[term.target];
    }
};

// rate_bar += d(z . A y) / d(rate)
template <class Terms, typename Real>
struct Sensitivity {
    const Real *y, *z;
    Real *rate_bar;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr Term term = Terms::LIST.terms[INDEX];
        if constexpr (term.coefficient != UNIT) rate_bar[term.coefficient] += Real(term.factor) * z[term.target] * y[term.source];
    }
};

// out += (dA / dln(a)) y + A y_slope, where y_slope is the part of the derivative of y due to that of the rates: only the sums have one.
template <class System, class Terms, typename Real>
struct Drift {
    const Real *rate, *slope, *y, *y_slope;
    Real *out;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr Term term = Terms::LIST.terms[INDEX];
        if constexpr (term.coefficient != UNIT) out[term.target] += Real(term.factor) * slope[term.coefficient] * y[term.source];
        if constexpr (term.source >= System::SIZE) out[term.target] += weigh<term.coefficient>(rate, term.factor) * y_slope[term.source];
    }
};

// Its transpose: y_bar and y_slope_bar, from out_bar
template <class System, class Terms, typename Real>
struct TransposedDrift {
    const Real *rate, *slope, *out_bar;
    Real *y_bar, *y_slope_bar;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr Term term = Terms::LIST.terms[Terms::LIST.size - 1 - INDEX];
        if constexpr (term.coefficient != UNIT) y_bar[term.source] += Real(term.factor) * slope[term.coefficient] * out_bar[term.target];
        if constexpr (term.source >= System::SIZE) y_slope_bar[term.source] += weigh<term.coefficient>(rate, term.factor) * out_bar[term.target];
    }
};

template <class Terms, class Operation>
HOSTDEVICE void for_each_term(const Operation &operation) {repeat<0, Terms::LIST.size>(operation);}

// Sums of the extended vector y, from its variables
template <class System, typename Real>
HOSTDEVICE void complete(const Real *rate, Real *y) {
    set_zero<System::NSUMS>(y + System::SIZE);
    for_each_term<Sums<System>>(Product<Sums<System>, Real>{rate, y, y});
}

// Transpose of complete: the derivatives with respect to the sums are moved to the variables
template <class System, typename Real>
HOSTDEVICE void complete_adjoint(const Real *rate, Real *y_bar) {
    for_each_term<Sums<System>>(TransposedProduct<Sums<System>, Real>{rate, y_bar, y_bar});
}

// out = A y, given the extended vector y
template <class System, typename Real>
HOSTDEVICE void derivative(const Real *rate, const Real *y, Real *out) {
    set_zero<System::SIZE>(out);
    for_each_term<Equations<System>>(Product<Equations<System>, Real>{rate, y, out});
}

// out = A^T z. out is extended: its sums are derivatives with respect to the sums.
template <class System, typename Real>
HOSTDEVICE void derivative_transposed(const Real *rate, const Real *z, Real *out) {
    set_zero<System::NEXTENDED>(out);
    for_each_term<Equations<System>>(TransposedProduct<Equations<System>, Real>{rate, z, out});
    complete_adjoint<System>(rate, out);
}

// rate_bar += d(z . A y) / d(rate), for extended vectors y and z, the sums of z being derivatives with respect to the sums of y
template <class System, typename Real>
HOSTDEVICE void add_sensitivity(const Real *y, const Real *z, Real *rate_bar) {
    for_each_term<Equations<System>>(Sensitivity<Equations<System>, Real>{y, z, rate_bar});
    for_each_term<Sums<System>>(Sensitivity<Sums<System>, Real>{y, z, rate_bar});
}

// out = (dA / dln(a)) y, given the extended vector y. y_slope is the derivative of its sums.
template <class System, typename Real>
HOSTDEVICE void drift(const Real *rate, const Real *slope, const Real *y, Real *y_slope, Real *out) {
    set_zero<System::NEXTENDED>(y_slope);
    set_zero<System::SIZE>(out);
    for_each_term<Sums<System>>(Drift<System, Sums<System>, Real>{rate, slope, y, y_slope, y_slope});
    for_each_term<Equations<System>>(Drift<System, Equations<System>, Real>{rate, slope, y, y_slope, out});
}

// Transpose of drift: y_bar = (dA / dln(a))^T z. y_bar and y_slope_bar are extended.
template <class System, typename Real>
HOSTDEVICE void drift_transposed(const Real *rate, const Real *slope, const Real *z, Real *y_bar, Real *y_slope_bar) {
    set_zero<System::NEXTENDED>(y_bar);
    set_zero<System::NEXTENDED>(y_slope_bar);
    for_each_term<Equations<System>>(TransposedDrift<System, Equations<System>, Real>{rate, slope, z, y_bar, y_slope_bar});
    for_each_term<Sums<System>>(TransposedDrift<System, Sums<System>, Real>{rate, slope, y_slope_bar, y_bar, y_slope_bar});
    complete_adjoint<System>(rate, y_bar);
}

// Derivatives of z . (dA / dln(a)) y with respect to the rates and to their slopes, after drift and drift_transposed
template <class System, typename Real>
HOSTDEVICE void add_drift_sensitivity(const Real *y, const Real *y_slope, const Real *z, const Real *y_bar, const Real *y_slope_bar, Real *rate_bar, Real *slope_bar) {
    for_each_term<Equations<System>>(Sensitivity<Equations<System>, Real>{y, z, slope_bar});
    for_each_term<Equations<System>>(Sensitivity<Equations<System>, Real>{y_slope, z, rate_bar});
    for_each_term<Sums<System>>(Sensitivity<Sums<System>, Real>{y, y_slope_bar, slope_bar});
    for_each_term<Sums<System>>(Sensitivity<Sums<System>, Real>{y_slope, y_slope_bar, rate_bar});
    for_each_term<Sums<System>>(Sensitivity<Sums<System>, Real>{y, y_bar, rate_bar});
}

}  // namespace ebax
