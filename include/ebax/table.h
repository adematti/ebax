#pragma once
// Coefficients of the equations: interpolation of the columns in ln(a), and its transpose.
#include "columns.h"

namespace ebax {

template <typename Real>
struct Wavenumber {
    Real powers[5];  // from k^-2 to k^2

    HOSTDEVICE explicit Wavenumber(double k) : powers{Real(1. / (k * k)), Real(1. / k), Real(1), Real(k), Real(k * k)} {}
    template <class Content>
    HOSTDEVICE Real scale(int column) const {return powers[2 + Content::power(column)];}
};

// Table of the columns on a uniform grid of ln(a), with their derivatives with respect to ln(a).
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

    // Products of the columns and powers of k at x: rows is values or slopes
    template <typename Real>
    HOSTDEVICE void interpolate_columns(const Stored *rows, const Wavenumber<Real> &wavenumber, double x, Real *rate) const {
        Real fraction;
        const Stored *row = rows + locate(x, fraction) * Content::NCOLUMNS;
        UNROLL
        for (int column = 0; column < Content::NCOLUMNS; column++)
            rate[column] = wavenumber.template scale<Content>(column) * (Real(row[column]) + fraction * Real(row[column + Content::NCOLUMNS] - row[column]));
    }

    // Transpose of interpolate_columns: rows_bar += its transpose applied to rate_bar
    template <typename Real>
    HOSTDEVICE void interpolate_columns_adjoint(Stored *rows_bar, const Wavenumber<Real> &wavenumber, double x, const Real *rate_bar) const {
        Real fraction;
        Stored *row = rows_bar + locate(x, fraction) * Content::NCOLUMNS;
        UNROLL
        for (int column = 0; column < Content::NCOLUMNS; column++) {
            const Real value = wavenumber.template scale<Content>(column) * rate_bar[column];
            add_shared(row + column, Stored((Real(1) - fraction) * value));
            add_shared(row + column + Content::NCOLUMNS, Stored(fraction * value));
        }
    }

    // All rates at x: the products above, then the ratios
    template <typename Real>
    HOSTDEVICE void rates(const Wavenumber<Real> &wavenumber, double x, Real *rate) const {
        interpolate_columns(values, wavenumber, x, rate);
        UNROLL
        for (int index = 0; index < Content::NRATIOS; index++) {
            const Ratio ratio = Content::ratio(index);
            rate[Content::NCOLUMNS + index] = (ratio.numerator == UNIT ? Real(1) : rate[ratio.numerator]) / (Real(ratio.offset) + Real(ratio.factor) * rate[ratio.denominator]);
        }
    }

    // Their derivatives with respect to ln(a), given their values
    template <typename Real>
    HOSTDEVICE void rate_slopes(const Wavenumber<Real> &wavenumber, double x, const Real *rate, Real *slope) const {
        interpolate_columns(slopes, wavenumber, x, slope);
        UNROLL
        for (int index = 0; index < Content::NRATIOS; index++) {
            const Ratio ratio = Content::ratio(index);
            const Real numerator = ratio.numerator == UNIT ? Real(0) : slope[ratio.numerator];
            slope[Content::NCOLUMNS + index] = (numerator - Real(ratio.factor) * rate[Content::NCOLUMNS + index] * slope[ratio.denominator])
                                               / (Real(ratio.offset) + Real(ratio.factor) * rate[ratio.denominator]);
        }
    }

    // Transpose of rates. rate_bar is overwritten.
    template <typename Real>
    HOSTDEVICE void rates_adjoint(Stored *values_bar, const Wavenumber<Real> &wavenumber, double x, const Real *rate, Real *rate_bar) const {
        UNROLL
        for (int index = 0; index < Content::NRATIOS; index++) {
            const Ratio ratio = Content::ratio(index);
            const Real bar = rate_bar[Content::NCOLUMNS + index] / (Real(ratio.offset) + Real(ratio.factor) * rate[ratio.denominator]);
            if (ratio.numerator != UNIT) rate_bar[ratio.numerator] += bar;
            rate_bar[ratio.denominator] -= Real(ratio.factor) * rate[Content::NCOLUMNS + index] * bar;
        }
        interpolate_columns_adjoint(values_bar, wavenumber, x, rate_bar);
    }

    // Transpose of rate_slopes: derivatives with respect to the rates are added to rate_bar. slope_bar is overwritten.
    template <typename Real>
    HOSTDEVICE void rate_slopes_adjoint(Stored *slopes_bar, const Wavenumber<Real> &wavenumber, double x, const Real *rate, const Real *slope, Real *slope_bar,
                                        Real *rate_bar) const {
        UNROLL
        for (int index = 0; index < Content::NRATIOS; index++) {
            const Ratio ratio = Content::ratio(index);
            const Real bar = slope_bar[Content::NCOLUMNS + index] / (Real(ratio.offset) + Real(ratio.factor) * rate[ratio.denominator]);
            if (ratio.numerator != UNIT) slope_bar[ratio.numerator] += bar;
            slope_bar[ratio.denominator] -= Real(ratio.factor) * rate[Content::NCOLUMNS + index] * bar;
            rate_bar[Content::NCOLUMNS + index] -= Real(ratio.factor) * slope[ratio.denominator] * bar;
            rate_bar[ratio.denominator] -= Real(ratio.factor) * slope[Content::NCOLUMNS + index] * bar;
        }
        interpolate_columns_adjoint(slopes_bar, wavenumber, x, slope_bar);
    }
};

}  // namespace ebax
