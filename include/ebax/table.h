#pragma once
// Rates that enter the equations at a given time and wavenumber: the coefficients, interpolated in ln(a) and multiplied by powers of k, then their ratios. The transposes are for the gradient.
#include "content.h"

namespace ebax {

template <typename Real>
struct Wavenumber {
    Real powers[5];  // from k^-2 to k^2

    HOSTDEVICE explicit Wavenumber(double k) : powers{Real(1. / (k * k)), Real(1. / k), Real(1), Real(k), Real(k * k)} {}
};

// Coefficient or ratio at the position INDEX in the table of a content. They are evaluated here because nvcc does not accept calls of host functions in functions for the GPU, even when the result
// is a constant.
template <class Content, int INDEX> struct CoefficientPower {static constexpr int VALUE = coefficient_info(Content::coefficient(INDEX)).power;};
template <class Content, int INDEX> struct RatioAt {static constexpr Ratio VALUE = Content::ratio(INDEX);};

// Whether the equations of a system depend on the coefficient or the ratio at the position INDEX: see linear.h
template <class System, int INDEX> struct InEquations;

// Operations below act on one of them.

template <class Content, typename Stored, typename Real>
struct InterpolateCoefficient {
    const Stored *row;
    const Wavenumber<Real> &wavenumber;
    Real fraction, *rate;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr int POWER = CoefficientPower<Content, INDEX>::VALUE;
        rate[INDEX] = wavenumber.powers[2 + POWER] * (Real(row[INDEX]) + fraction * Real(row[INDEX + Content::NCOEFFICIENTS] - row[INDEX]));
    }
};

template <class Content, typename Stored, typename Real>
struct InterpolateCoefficientAdjoint {
    Stored *row;
    const Wavenumber<Real> &wavenumber;
    Real fraction;
    const Real *rate_bar;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr int POWER = CoefficientPower<Content, INDEX>::VALUE;
        const Real value = wavenumber.powers[2 + POWER] * rate_bar[INDEX];
        add_shared(row + INDEX, Stored((Real(1) - fraction) * value));
        add_shared(row + INDEX + Content::NCOEFFICIENTS, Stored(fraction * value));
    }
};

template <class Content, typename Real>
struct SetRatio {
    Real *rate;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr Ratio ratio = RatioAt<Content, INDEX>::VALUE;
        const Real denominator = Real(ratio.offset) + Real(ratio.factor) * rate[ratio.denominator];
        if constexpr (ratio.numerator == UNIT) rate[Content::NCOEFFICIENTS + INDEX] = Real(1) / denominator;
        else rate[Content::NCOEFFICIENTS + INDEX] = rate[ratio.numerator] / denominator;
    }
};

template <class Content, typename Real>
struct SetRatioSlope {
    const Real *rate;
    Real *slope;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr Ratio ratio = RatioAt<Content, INDEX>::VALUE;
        Real numerator = -Real(ratio.factor) * rate[Content::NCOEFFICIENTS + INDEX] * slope[ratio.denominator];
        if constexpr (ratio.numerator != UNIT) numerator += slope[ratio.numerator];
        slope[Content::NCOEFFICIENTS + INDEX] = numerator / (Real(ratio.offset) + Real(ratio.factor) * rate[ratio.denominator]);
    }
};

// The transposes take the ratios backwards, for those that depend on others.
template <class Content, typename Real>
struct SetRatioAdjoint {
    const Real *rate;
    Real *rate_bar;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr int LAST = Content::NRATIOS - 1 - INDEX;
        constexpr Ratio ratio = RatioAt<Content, LAST>::VALUE;
        const Real bar = rate_bar[Content::NCOEFFICIENTS + LAST] / (Real(ratio.offset) + Real(ratio.factor) * rate[ratio.denominator]);
        if constexpr (ratio.numerator != UNIT) rate_bar[ratio.numerator] += bar;
        rate_bar[ratio.denominator] -= Real(ratio.factor) * rate[Content::NCOEFFICIENTS + LAST] * bar;
    }
};

// The ratios that the equations do not depend on are skipped. Their slope_bar is 0, but nvcc 13.0 reads another value for that of aH / k with Horndeski gravity.
template <class System, typename Real>
struct SetRatioSlopeAdjoint {
    using Content = typename System::Content;
    const Real *rate, *slope;
    Real *slope_bar, *rate_bar;
    template <int INDEX>
    HOSTDEVICE void run() const {
        constexpr int LAST = Content::NRATIOS - 1 - INDEX;
        constexpr Ratio ratio = RatioAt<Content, LAST>::VALUE;
        if constexpr (InEquations<System, Content::NCOEFFICIENTS + LAST>::VALUE) {
            const Real bar = slope_bar[Content::NCOEFFICIENTS + LAST] / (Real(ratio.offset) + Real(ratio.factor) * rate[ratio.denominator]);
            if constexpr (ratio.numerator != UNIT) slope_bar[ratio.numerator] += bar;
            slope_bar[ratio.denominator] -= Real(ratio.factor) * rate[Content::NCOEFFICIENTS + LAST] * bar;
            rate_bar[Content::NCOEFFICIENTS + LAST] -= Real(ratio.factor) * slope[ratio.denominator] * bar;
            rate_bar[ratio.denominator] -= Real(ratio.factor) * slope[Content::NCOEFFICIENTS + LAST] * bar;
        }
    }
};

// Table of the coefficients on a uniform grid of ln(a), with their derivatives with respect to ln(a).
template <typename Stored, class Content>
struct Table {
    const Stored *values, *slopes;
    double start, spacing;
    int size;

    // Row before x, and position of x between this row and the next one
    template <typename Real>
    HOSTDEVICE int locate(double x, Real &fraction) const {
        const double position = (x - start) / spacing;
        int index = (int) position;
        index = index < 0 ? 0 : (index > size - 2 ? size - 2 : index);
        fraction = (Real) (position - index);
        return index;
    }

    // Products of the coefficients and powers of k at x: rows is values or slopes
    template <typename Real>
    HOSTDEVICE void interpolate_coefficients(const Stored *rows, const Wavenumber<Real> &wavenumber, double x, Real *rate) const {
        Real fraction;
        const Stored *row = rows + locate(x, fraction) * Content::NCOEFFICIENTS;
        repeat<0, Content::NCOEFFICIENTS>(InterpolateCoefficient<Content, Stored, Real>{row, wavenumber, fraction, rate});
    }

    // Transpose of interpolate_coefficients: rows_bar += its transpose applied to rate_bar
    template <typename Real>
    HOSTDEVICE void interpolate_coefficients_adjoint(Stored *rows_bar, const Wavenumber<Real> &wavenumber, double x, const Real *rate_bar) const {
        Real fraction;
        Stored *row = rows_bar + locate(x, fraction) * Content::NCOEFFICIENTS;
        repeat<0, Content::NCOEFFICIENTS>(InterpolateCoefficientAdjoint<Content, Stored, Real>{row, wavenumber, fraction, rate_bar});
    }

    // All rates at x: the products above, then the ratios
    template <typename Real>
    HOSTDEVICE void rates(const Wavenumber<Real> &wavenumber, double x, Real *rate) const {
        interpolate_coefficients(values, wavenumber, x, rate);
        repeat<0, Content::NRATIOS>(SetRatio<Content, Real>{rate});
    }

    // Their derivatives with respect to ln(a), given their values
    template <typename Real>
    HOSTDEVICE void rate_slopes(const Wavenumber<Real> &wavenumber, double x, const Real *rate, Real *slope) const {
        interpolate_coefficients(slopes, wavenumber, x, slope);
        repeat<0, Content::NRATIOS>(SetRatioSlope<Content, Real>{rate, slope});
    }

    // Transpose of rates. rate_bar is overwritten.
    template <typename Real>
    HOSTDEVICE void rates_adjoint(Stored *values_bar, const Wavenumber<Real> &wavenumber, double x, const Real *rate, Real *rate_bar) const {
        repeat<0, Content::NRATIOS>(SetRatioAdjoint<Content, Real>{rate, rate_bar});
        interpolate_coefficients_adjoint(values_bar, wavenumber, x, rate_bar);
    }

    // Transpose of rate_slopes: derivatives with respect to the rates are added to rate_bar. slope_bar is overwritten.
    template <class System, typename Real>
    HOSTDEVICE void rate_slopes_adjoint(Stored *slopes_bar, const Wavenumber<Real> &wavenumber, double x, const Real *rate, const Real *slope, Real *slope_bar,
                                        Real *rate_bar) const {
        repeat<0, Content::NRATIOS>(SetRatioSlopeAdjoint<System, Real>{rate, slope, slope_bar, rate_bar});
        interpolate_coefficients_adjoint(slopes_bar, wavenumber, x, slope_bar);
    }
};

}  // namespace ebax
