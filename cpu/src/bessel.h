// Spherical Bessel functions of many orders at once, by recurrence: exact to rounding errors.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace ebax {

// j_l(x) for the increasing orders l and NLANES values of x, that should be close to each other for speed, written to values[order * stride + lane].
template <int NLANES>
struct SphericalBessel {
    std::vector<double> upward, ratio;  // j_l, for l <= x, and j_{l + 1} / j_l, for l >= x, of each lane

    void operator()(const int *orders, int norders, const double *x, float *values, size_t stride) {
        const int last = orders[norders - 1];
        const double largest = *std::max_element(x, x + NLANES), smallest = *std::min_element(x, x + NLANES);
        for (int order = 0; order < norders; order++) std::fill_n(values + order * stride, NLANES, 0.f);
        // j_l(x) < 1e-20 for all orders
        if (largest < orders[0] - 10. * std::cbrt(orders[0]) - 5.) return;
        const int start = last + 30 + (int) (10. * std::cbrt(last + 1.));  // where the initial value of the ratio has no effect on the orders of interest
        upward.resize((last + 2) * NLANES);
        ratio.resize((start + 1) * NLANES);
        double inverse[NLANES], floor[NLANES], current[NLANES];
        for (int lane = 0; lane < NLANES; lane++) {
            const double argument = std::max(x[lane], 1e-10);
            inverse[lane] = 1. / argument;
            floor[lane] = std::floor(argument);
            upward[lane] = std::sin(argument) * inverse[lane];
            upward[NLANES + lane] = (upward[lane] - std::cos(argument)) * inverse[lane];
            ratio[start * NLANES + lane] = argument / (2. * start + 3.);
        }
        // Each recurrence is stable on its side of l = x: what it gives on the other side is not used
        const int middle = std::min(last, (int) largest);
        for (int l = 1; l < middle; l++) {
            const double *below = &upward[(l - 1) * NLANES], *here = &upward[l * NLANES];
            double *above = &upward[(l + 1) * NLANES];
            #pragma omp simd
            for (int lane = 0; lane < NLANES; lane++) above[lane] = (2. * l + 1.) * inverse[lane] * here[lane] - below[lane];
        }
        for (int l = start; l > (int) smallest; l--) {
            const double *here = &ratio[l * NLANES];
            double *below = &ratio[(l - 1) * NLANES];
            #pragma omp simd
            for (int lane = 0; lane < NLANES; lane++) below[lane] = 1. / ((2. * l + 1.) * inverse[lane] - here[lane]);
        }
        int order = 0;
        const int first = std::min(std::max((int) smallest, 0), last);
        for (; order < norders && orders[order] < first; order++)
            for (int lane = 0; lane < NLANES; lane++) values[order * stride + lane] = upward[orders[order] * NLANES + lane];
        for (int lane = 0; lane < NLANES; lane++) current[lane] = upward[first * NLANES + lane];
        for (int l = first; order < norders; l++) {
            if (l > first) {
                const double *previous = &ratio[(l - 1) * NLANES], *exact = &upward[std::min(l, middle) * NLANES];
                #pragma omp simd
                for (int lane = 0; lane < NLANES; lane++) current[lane] = l <= floor[lane] ? exact[lane] : current[lane] * previous[lane];
            }
            if (l == orders[order]) {
                for (int lane = 0; lane < NLANES; lane++) values[order * stride + lane] = current[lane];
                order++;
            }
        }
    }
};

}  // namespace ebax
