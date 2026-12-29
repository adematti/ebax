#pragma once
// Numbers that carry their derivatives with respect to N variables, to get the Jacobian of an equation from its code.
// Base is double, or itself a Dual for second derivatives.
#include <cmath>
#include <type_traits>
#include "common.h"

namespace ebax {

template <int N, typename BaseType = double>
struct Dual {
    using Base = BaseType;
    Base value, slope[N];

    HOSTDEVICE Dual() = default;
    HOSTDEVICE Dual(double constant) : value(constant) {
        UNROLL
        for (int i = 0; i < N; i++) slope[i] = Base(0.);
    }
    HOSTDEVICE static Dual variable(const Base &value, int index) {
        Dual out(0.);
        out.value = value;
        out.slope[index] = Base(1.);
        return out;
    }
    // f(*this), given f and its derivative at this value
    template <typename Derivative>
    HOSTDEVICE Dual chain(const Base &function, const Derivative &derivative) const {
        Dual out;
        out.value = function;
        UNROLL
        for (int i = 0; i < N; i++) out.slope[i] = derivative * slope[i];
        return out;
    }
};

#define EBAX_DUAL template <int N, typename Base> HOSTDEVICE Dual<N, Base>
EBAX_DUAL operator+(const Dual<N, Base> &a, const Dual<N, Base> &b) {
    Dual<N, Base> out;
    out.value = a.value + b.value;
    UNROLL
    for (int i = 0; i < N; i++) out.slope[i] = a.slope[i] + b.slope[i];
    return out;
}
EBAX_DUAL operator-(const Dual<N, Base> &a, const Dual<N, Base> &b) {
    Dual<N, Base> out;
    out.value = a.value - b.value;
    UNROLL
    for (int i = 0; i < N; i++) out.slope[i] = a.slope[i] - b.slope[i];
    return out;
}
EBAX_DUAL operator*(const Dual<N, Base> &a, const Dual<N, Base> &b) {
    Dual<N, Base> out;
    out.value = a.value * b.value;
    UNROLL
    for (int i = 0; i < N; i++) out.slope[i] = a.slope[i] * b.value + a.value * b.slope[i];
    return out;
}
EBAX_DUAL operator/(const Dual<N, Base> &a, const Dual<N, Base> &b) {
    Dual<N, Base> out;
    const Base inverse = 1. / b.value;
    out.value = a.value * inverse;
    UNROLL
    for (int i = 0; i < N; i++) out.slope[i] = (a.slope[i] - out.value * b.slope[i]) * inverse;
    return out;
}
EBAX_DUAL operator-(const Dual<N, Base> &a) {return a.chain(-a.value, -1.);}

// With a constant, of type double or Base. It is passed by value: device code cannot refer to the constexpr variables of the host.
template <typename Constant, typename Base>
using IfConstant = typename std::enable_if<std::is_same<Constant, double>::value || std::is_same<Constant, Base>::value, int>::type;
#define EBAX_DUAL_CONSTANT template <int N, typename Base, typename Constant, IfConstant<Constant, Base> = 0> HOSTDEVICE Dual<N, Base>
EBAX_DUAL_CONSTANT operator+(const Dual<N, Base> &a, Constant b) {Dual<N, Base> out = a; out.value = a.value + b; return out;}
EBAX_DUAL_CONSTANT operator+(Constant a, const Dual<N, Base> &b) {return b + a;}
EBAX_DUAL_CONSTANT operator-(const Dual<N, Base> &a, Constant b) {return a + (-b);}
EBAX_DUAL_CONSTANT operator-(Constant a, const Dual<N, Base> &b) {return b.chain(a - b.value, -1.);}
EBAX_DUAL_CONSTANT operator*(const Dual<N, Base> &a, Constant b) {return a.chain(a.value * b, b);}
EBAX_DUAL_CONSTANT operator*(Constant a, const Dual<N, Base> &b) {return b * a;}
EBAX_DUAL_CONSTANT operator/(const Dual<N, Base> &a, Constant b) {return a * Constant(1. / b);}
EBAX_DUAL_CONSTANT operator/(Constant a, const Dual<N, Base> &b) {return b.chain(a / b.value, -a / (b.value * b.value));}

HOSTDEVICE double value_of(double a) {return a;}
template <int N, typename Base> HOSTDEVICE double value_of(const Dual<N, Base> &a) {return value_of(a.value);}

// Numbers with their derivative in one direction, for a tangent: what is kept of the result of an integration is this derivative, or the value for one without derivatives.
HOSTDEVICE Dual<1> directed(double value, double derivative) {
    Dual<1> out(value);
    out.slope[0] = derivative;
    return out;
}
HOSTDEVICE double kept(double a) {return a;}
HOSTDEVICE double kept(const Dual<1> &a) {return a.slope[0];}

// The functions of the equations, for double and Dual alike. They are evaluated in single precision, which is several times faster on a GPU:
// the relative error of exponential(a) is about 1e-7 |a|.
HOSTDEVICE double exponential(double a) {return expf((float) a);}
HOSTDEVICE double logarithm(double a) {return logf((float) a);}
HOSTDEVICE double square_root(double a) {return sqrtf((float) a);}
EBAX_DUAL exponential(const Dual<N, Base> &a) {const Base function = exponential(a.value); return a.chain(function, function);}
EBAX_DUAL logarithm(const Dual<N, Base> &a) {return a.chain(logarithm(a.value), Base(1. / a.value));}
EBAX_DUAL square_root(const Dual<N, Base> &a) {const Base function = square_root(a.value); return a.chain(function, Base(0.5 / function));}
// max(a, bound), with a zero derivative below the bound
template <typename Number> HOSTDEVICE Number at_least(const Number &a, double bound) {return value_of(a) > bound ? a : Number(bound);}

}  // namespace ebax
