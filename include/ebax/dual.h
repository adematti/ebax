#pragma once
// Numbers that carry their derivatives with respect to N variables, to get the Jacobian of an equation from its code.
#include <cmath>
#include "common.h"

namespace ebax {

template <int N>
struct Dual {
    double value, slope[N];

    HOSTDEVICE Dual() = default;
    HOSTDEVICE Dual(double constant) : value(constant) {
        for (int i = 0; i < N; i++) slope[i] = 0.;
    }
    HOSTDEVICE static Dual variable(double value, int index) {
        Dual out(value);
        out.slope[index] = 1.;
        return out;
    }
    // f(*this), given f and its derivative at this value
    HOSTDEVICE Dual chain(double function, double derivative) const {
        Dual out;
        out.value = function;
        for (int i = 0; i < N; i++) out.slope[i] = derivative * slope[i];
        return out;
    }
};

template <int N> HOSTDEVICE Dual<N> operator+(const Dual<N> &a, const Dual<N> &b) {
    Dual<N> out;
    out.value = a.value + b.value;
    for (int i = 0; i < N; i++) out.slope[i] = a.slope[i] + b.slope[i];
    return out;
}
template <int N> HOSTDEVICE Dual<N> operator-(const Dual<N> &a, const Dual<N> &b) {
    Dual<N> out;
    out.value = a.value - b.value;
    for (int i = 0; i < N; i++) out.slope[i] = a.slope[i] - b.slope[i];
    return out;
}
template <int N> HOSTDEVICE Dual<N> operator*(const Dual<N> &a, const Dual<N> &b) {
    Dual<N> out;
    out.value = a.value * b.value;
    for (int i = 0; i < N; i++) out.slope[i] = a.slope[i] * b.value + a.value * b.slope[i];
    return out;
}
template <int N> HOSTDEVICE Dual<N> operator/(const Dual<N> &a, const Dual<N> &b) {
    Dual<N> out;
    const double inverse = 1. / b.value;
    out.value = a.value * inverse;
    for (int i = 0; i < N; i++) out.slope[i] = (a.slope[i] - out.value * b.slope[i]) * inverse;
    return out;
}
template <int N> HOSTDEVICE Dual<N> operator+(const Dual<N> &a, double b) {Dual<N> out = a; out.value += b; return out;}
template <int N> HOSTDEVICE Dual<N> operator+(double a, const Dual<N> &b) {return b + a;}
template <int N> HOSTDEVICE Dual<N> operator-(const Dual<N> &a, double b) {return a + (-b);}
template <int N> HOSTDEVICE Dual<N> operator-(double a, const Dual<N> &b) {return b.chain(a - b.value, -1.);}
template <int N> HOSTDEVICE Dual<N> operator-(const Dual<N> &a) {return a.chain(-a.value, -1.);}
template <int N> HOSTDEVICE Dual<N> operator*(const Dual<N> &a, double b) {return a.chain(a.value * b, b);}
template <int N> HOSTDEVICE Dual<N> operator*(double a, const Dual<N> &b) {return b * a;}
template <int N> HOSTDEVICE Dual<N> operator/(const Dual<N> &a, double b) {return a * (1. / b);}
template <int N> HOSTDEVICE Dual<N> operator/(double a, const Dual<N> &b) {return b.chain(a / b.value, -a / (b.value * b.value));}

HOSTDEVICE double value_of(double a) {return a;}
template <int N> HOSTDEVICE double value_of(const Dual<N> &a) {return a.value;}

// The functions of the equations, for double and Dual alike. They are evaluated in single precision, which is several times faster on a GPU:
// the relative error of exponential(a) is about 1e-7 |a|.
HOSTDEVICE double exponential(double a) {return expf((float) a);}
HOSTDEVICE double logarithm(double a) {return logf((float) a);}
HOSTDEVICE double square_root(double a) {return sqrtf((float) a);}
template <int N> HOSTDEVICE Dual<N> exponential(const Dual<N> &a) {const double function = exponential(a.value); return a.chain(function, function);}
template <int N> HOSTDEVICE Dual<N> logarithm(const Dual<N> &a) {return a.chain(logarithm(a.value), 1. / a.value);}
template <int N> HOSTDEVICE Dual<N> square_root(const Dual<N> &a) {const double function = square_root(a.value); return a.chain(function, 0.5 / function);}
// max(a, bound), with a zero derivative below the bound
template <typename Number> HOSTDEVICE Number at_least(const Number &a, double bound) {return value_of(a) > bound ? a : Number(bound);}

}  // namespace ebax
