#pragma once
// Operations on a linear system dy / dln(a) = A y, and their transposes, from one declaration of its terms.
//
// A is a sum of constant sparse matrices times functions of time, the rates (see common.h). A system declares its terms in two functions:
//   sums(term), for a few global quantities that are combinations of the variables: the metric, the polarization source, ...
//   equations(term), for the derivatives of the variables, from the variables and the sums.
// term(target, column, factor, source) stands for target += factor * rate[column] * source, and column UNIT for a rate of 1. Sums are numbered after
// the variables. Loops over terms are unrolled, so that the compiler sees plain arithmetic.
#include "common.h"

namespace ebax {

// A vector of variables followed by sums, kept in two arrays.
template <class System, typename Element>
struct Extended {
    Element *variables, *sums;
    HOSTDEVICE Element &operator[](int index) const {return index < System::SIZE ? variables[index] : sums[index - System::SIZE];}
};

// UNIT_RATE is false for the derivatives of the rates, which are 0 for the column UNIT. ONLY_SUMS drops the terms whose source is a variable.
template <class System, bool UNIT_RATE = true, bool ONLY_SUMS = false, typename Real = typename System::Real>
struct Product {
    const Real *rate;
    Extended<System, const Real> y;
    Extended<System, Real> out;
    HOSTDEVICE void operator()(int target, int column, Real factor, int source) const {
        if ((!UNIT_RATE && column == UNIT) || (ONLY_SUMS && source < System::SIZE)) return;
        out[target] += (column == UNIT ? factor : factor * rate[column]) * y[source];
    }
};

template <class System, bool UNIT_RATE = true, bool ONLY_SUMS = false, typename Real = typename System::Real>
struct TransposedProduct {
    const Real *rate;
    Extended<System, const Real> z;
    Extended<System, Real> out;
    HOSTDEVICE void operator()(int target, int column, Real factor, int source) const {
        if ((!UNIT_RATE && column == UNIT) || (ONLY_SUMS && source < System::SIZE)) return;
        out[source] += (column == UNIT ? factor : factor * rate[column]) * z[target];
    }
};

// Derivatives of z . A y with respect to the rates.
template <class System, bool ONLY_SUMS = false, typename Real = typename System::Real>
struct Sensitivity {
    Extended<System, const Real> y, z;
    Real *rate_bar;
    HOSTDEVICE void operator()(int target, int column, Real factor, int source) const {
        if (column == UNIT || (ONLY_SUMS && source < System::SIZE)) return;
        rate_bar[column] += factor * z[target] * y[source];
    }
};

template <int SIZE, typename Real>
HOSTDEVICE void set_zero(Real *out) {
    UNROLL
    for (int i = 0; i < SIZE; i++) out[i] = Real(0);
}

// out = A y
template <class System, typename Real>
HOSTDEVICE void derivative(const Real *rate, const Real *y, Real *out) {
    Real sums[System::NSUMS];
    set_zero<System::NSUMS>(sums);
    set_zero<System::SIZE>(out);
    System::sums(Product<System>{rate, {y, nullptr}, {nullptr, sums}});
    System::equations(Product<System>{rate, {y, sums}, {out, nullptr}});
}

// out = (dA / dln(a)) y, given the derivatives of the rates
template <class System, typename Real>
HOSTDEVICE void drift(const Real *rate, const Real *slope, const Real *y, Real *out) {
    Real sums[System::NSUMS], sum_slopes[System::NSUMS];
    set_zero<System::NSUMS>(sums);
    set_zero<System::NSUMS>(sum_slopes);
    set_zero<System::SIZE>(out);
    System::sums(Product<System>{rate, {y, nullptr}, {nullptr, sums}});
    System::sums(Product<System, false>{slope, {y, nullptr}, {nullptr, sum_slopes}});
    System::equations(Product<System, false>{slope, {y, sums}, {out, nullptr}});
    System::equations(Product<System, true, true>{rate, {nullptr, sum_slopes}, {out, nullptr}});
}

// Transpose of derivative: out = A^T z
template <class System, typename Real>
HOSTDEVICE void derivative_transposed(const Real *rate, const Real *z, Real *out, Real *sums_bar) {
    set_zero<System::NSUMS>(sums_bar);
    set_zero<System::SIZE>(out);
    System::equations(TransposedProduct<System>{rate, {z, nullptr}, {out, sums_bar}});
    System::sums(TransposedProduct<System>{rate, {nullptr, sums_bar}, {out, nullptr}});
}

// The same, and rate_bar += d(z . A y) / d(rate)
template <class System, typename Real>
HOSTDEVICE void derivative_adjoint(const Real *rate, const Real *y, const Real *z, Real *out, Real *rate_bar) {
    Real sums[System::NSUMS], sums_bar[System::NSUMS];
    derivative_transposed<System>(rate, z, out, sums_bar);
    set_zero<System::NSUMS>(sums);
    System::sums(Product<System>{rate, {y, nullptr}, {nullptr, sums}});
    System::equations(Sensitivity<System>{{y, sums}, {z, nullptr}, rate_bar});
    System::sums(Sensitivity<System>{{y, nullptr}, {nullptr, sums_bar}, rate_bar});
}

// Transpose of drift: out = (dA / dln(a))^T z
template <class System, typename Real>
HOSTDEVICE void drift_transposed(const Real *rate, const Real *slope, const Real *z, Real *out, Real *sums_bar, Real *sum_slopes_bar) {
    set_zero<System::NSUMS>(sums_bar);
    set_zero<System::NSUMS>(sum_slopes_bar);
    set_zero<System::SIZE>(out);
    System::equations(TransposedProduct<System, false>{slope, {z, nullptr}, {out, sums_bar}});
    System::equations(TransposedProduct<System, true, true>{rate, {z, nullptr}, {nullptr, sum_slopes_bar}});
    System::sums(TransposedProduct<System>{rate, {nullptr, sums_bar}, {out, nullptr}});
    System::sums(TransposedProduct<System, false>{slope, {nullptr, sum_slopes_bar}, {out, nullptr}});
}

// The same, and the derivatives of z . (dA / dln(a)) y with respect to the rates and to their slopes, added to rate_bar and slope_bar
template <class System, typename Real>
HOSTDEVICE void drift_adjoint(const Real *rate, const Real *slope, const Real *y, const Real *z, Real *out, Real *rate_bar, Real *slope_bar) {
    Real sums[System::NSUMS], sum_slopes[System::NSUMS], sums_bar[System::NSUMS], sum_slopes_bar[System::NSUMS];
    drift_transposed<System>(rate, slope, z, out, sums_bar, sum_slopes_bar);
    set_zero<System::NSUMS>(sums);
    set_zero<System::NSUMS>(sum_slopes);
    System::sums(Product<System>{rate, {y, nullptr}, {nullptr, sums}});
    System::sums(Product<System, false>{slope, {y, nullptr}, {nullptr, sum_slopes}});
    System::equations(Sensitivity<System>{{y, sums}, {z, nullptr}, slope_bar});
    System::sums(Sensitivity<System>{{y, nullptr}, {nullptr, sum_slopes_bar}, slope_bar});
    System::equations(Sensitivity<System, true>{{nullptr, sum_slopes}, {z, nullptr}, rate_bar});
    System::sums(Sensitivity<System>{{y, nullptr}, {nullptr, sums_bar}, rate_bar});
}

}  // namespace ebax
