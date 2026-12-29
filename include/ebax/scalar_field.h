#pragma once
// Expansion with a scalar field phi of potential V = m^2 f^2 (1 - cos(phi / f))^n, like early dark energy (Poulin et al. 2018, Smith, Poulin & Amin 2020). m and f are found from
// the largest fraction of the energy that the field makes, and from the time at which it does.
//
// The angle theta = phi / f follows theta'' + (2 + (aH)' / aH) theta' + dV/dtheta / (f H)^2 = 0, where primes are derivatives with respect to ln(a). It is integrated with the
// Runge-Kutta method of order 4, by steps of the grid of ln(a) where the densities of the other species are tabulated. The potential is in 1/Mpc^2 and f in units of the reduced Planck mass.
#include "dual.h"

namespace ebax {
namespace scalar_field {

enum Parameter {FRACTION, TIME, ANGLE, POWER, NPARAMETERS};  // largest fraction, ln(a) at that time, initial angle, n
enum Unknown {LOG_MASS2, LOG_SCALE2, NUNKNOWNS};             // ln(m^2), ln(f^2)
enum Variable {THETA, RATE, NVARIABLES};                     // theta and theta'
enum Species {DENSITY, INERTIA, NSPECIES};                   // 4 pi G rho and 4 pi G (rho + p) of everything else
constexpr int STRIDE = 8, NPOINTS = 3;                       // grid points per step, and those that a step uses: at its start, middle and end
constexpr double START = 5.;  // force on the field when it moves, for a first guess

// Functions in double precision
HOSTDEVICE double chain(double, double function, double) {return function;}
template <int N> HOSTDEVICE Dual<N> chain(const Dual<N> &a, double function, double derivative) {return a.chain(function, derivative);}
template <typename Number> HOSTDEVICE Number precise_exp(const Number &a) {const double function = exp(value_of(a)); return chain(a, function, function);}
template <typename Number> HOSTDEVICE Number precise_log(const Number &a) {return chain(a, log(value_of(a)), 1. / value_of(a));}
template <typename Number> HOSTDEVICE Number sine(const Number &a) {return chain(a, sin(value_of(a)), cos(value_of(a)));}
template <typename Number> HOSTDEVICE Number cosine(const Number &a) {return chain(a, cos(value_of(a)), -sin(value_of(a)));}

template <typename Number>
struct Field {
    Number mass2, scale2, power;

    HOSTDEVICE static Field from_logarithms(const Number &log_mass2, const Number &log_scale2, const Number &power) {return {precise_exp(log_mass2), precise_exp(log_scale2), power};}

    // V, and dV/dtheta / f^2
    HOSTDEVICE void potential(const Number &theta, Number &value, Number &force) const {
        const Number sin_half = sine(0.5 * theta), cos_half = cosine(0.5 * theta), height = 2. * sin_half * sin_half;  // 1 - cos(theta)
        const Number slope = mass2 * precise_exp((power - 1.) * precise_log(height));
        value = scale2 * slope * height;
        force = 2. * power * slope * sin_half * cos_half;
    }

    HOSTDEVICE Number acceleration(const Number *species, const Number *y) const {
        Number value, force;
        potential(y[THETA], value, force);
        const Number speed2 = scale2 * y[RATE] * y[RATE];  // phi'^2
        const Number inverse_hubble2 = 1.5 * (1. - speed2 / 6.) / (species[DENSITY] + 0.5 * value);
        return (0.5 * speed2 + species[INERTIA] * inverse_hubble2 - 3.) * y[RATE] - force * inverse_hubble2;
    }

    // Energy of the field relative to that of everything else
    HOSTDEVICE Number ratio(const Number &density, const Number *y) const {
        Number value, force;
        potential(y[THETA], value, force);
        const Number kinetic = scale2 * y[RATE] * y[RATE] / 6.;
        return (kinetic + 0.5 * value / density) / (1. - kinetic);
    }

    // Slow motion from the initial angle during radiation domination
    HOSTDEVICE void initial_state(const Number &angle, const Number &density, Number *y) const {
        Number value, force;
        potential(angle, value, force);
        const Number push = 1.5 * force / density;
        y[THETA] = angle - push / 20.;
        y[RATE] = -push / 5.;
    }

    HOSTDEVICE void take_step(const Number (*species)[NSPECIES], double step, Number *y) const {
        Number slope[4][NVARIABLES], state[NVARIABLES] = {y[THETA], y[RATE]};
        UNROLL
        for (int stage = 0; stage < 4; stage++) {
            slope[stage][THETA] = state[RATE];
            slope[stage][RATE] = acceleration(species[(stage + 1) / 2], state);
            const double fraction = stage < 2 ? 0.5 * step : step;
            for (int i = 0; i < NVARIABLES; i++) state[i] = y[i] + fraction * slope[stage][i];
        }
        for (int i = 0; i < NVARIABLES; i++) y[i] = y[i] + step / 6. * (slope[0][i] + 2. * (slope[1][i] + slope[2][i]) + slope[3][i]);
    }
};

// Densities of the other species, of shape (number of points of the grid, NSPECIES). The integration starts at the point ``first``.
struct Expansion {
    const double *species;
    double start, spacing;
    int first;

    HOSTDEVICE double time(int row) const {return start + (first + row * STRIDE) * spacing;}
    HOSTDEVICE double step() const {return STRIDE * spacing;}
    HOSTDEVICE const double *at(int row, int point = 0) const {return species + NSPECIES * (first + row * STRIDE + point * STRIDE / 2);}

    template <typename Number>
    HOSTDEVICE void load(int row, Number (*values)[NSPECIES]) const {
        for (int point = 0; point < NPOINTS; point++) {
            for (int i = 0; i < NSPECIES; i++) values[point][i] = Number(at(row, point)[i]);
        }
    }
};

// The same with the derivatives of the densities in ``tangent``, along the last direction of the numbers
struct DirectedExpansion : Expansion {
    Expansion tangent;

    HOSTDEVICE DirectedExpansion(const Expansion &expansion, const Expansion &tangent) : Expansion(expansion), tangent(tangent) {}

    template <int N>
    HOSTDEVICE void load(int row, Dual<N> (*values)[NSPECIES]) const {
        Expansion::load(row, values);
        for (int point = 0; point < NPOINTS; point++) {
            for (int i = 0; i < NSPECIES; i++) values[point][i].slope[N - 1] = tangent.at(row, point)[i];
        }
    }
};

// Largest value, and its time, of a function known at three times, the first one being ``time``
template <typename Number>
HOSTDEVICE void maximum(const Number *values, double time, double step, Number *peak) {
    const Number offset = 0.5 * (values[0] - values[2]) / (values[0] - 2. * values[1] + values[2]);
    peak[FRACTION] = values[1] - 0.25 * (values[0] - values[2]) * offset;
    peak[TIME] = time + step * (1. + offset);
}

// Largest ratio of the field to everything else, and its time, with their derivatives with respect to the unknowns, the first directions of the numbers. Returns the first of the three
// steps around it.
template <typename Number, class ExpansionType>
HOSTDEVICE int find_peak(const Number *parameters, const double *unknowns, const ExpansionType &expansion, int nsteps, Number *peak) {
    const auto field = Field<Number>::from_logarithms(Number::variable(unknowns[LOG_MASS2], LOG_MASS2), Number::variable(unknowns[LOG_SCALE2], LOG_SCALE2), parameters[POWER]);
    Number species[NPOINTS][NSPECIES], y[NVARIABLES], ratios[3], largest[3];
    expansion.load(0, species);
    field.initial_state(parameters[ANGLE], species[0][DENSITY], y);
    ratios[1] = ratios[2] = field.ratio(species[0][DENSITY], y);
    int position = 1;
    for (int i = 0; i < 3; i++) largest[i] = Number(0.);  // the result is not a number if the field does not move before today
    for (int row = 0; row < nsteps; row++) {
        expansion.load(row, species);
        field.take_step(species, expansion.step(), y);
        ratios[0] = ratios[1];
        ratios[1] = ratios[2];
        ratios[2] = field.ratio(species[NPOINTS - 1][DENSITY], y);
        if (row > 0 && ratios[1].value > largest[1].value && ratios[1].value > ratios[2].value) {
            for (int i = 0; i < 3; i++) largest[i] = ratios[i];
            position = row - 1;
        }
        if (ratios[2].value < 0.5 * largest[1].value) break;
    }
    maximum(largest, expansion.time(position), expansion.step(), peak);
    return position;
}

HOSTDEVICE int find_peak(const double *parameters, const double *unknowns, const Expansion &expansion, int nsteps, Dual<NUNKNOWNS> *peak) {
    Dual<NUNKNOWNS> constants[NPARAMETERS];
    for (int i = 0; i < NPARAMETERS; i++) constants[i] = Dual<NUNKNOWNS>(parameters[i]);
    return find_peak(constants, unknowns, expansion, nsteps, peak);
}

// Differences to the wanted ratio, in logarithm, and time
template <typename Parameter, typename Number>
HOSTDEVICE void residuals(const Parameter *parameters, const Number *peak, Number *out) {
    out[FRACTION] = precise_log(peak[FRACTION]) - precise_log(parameters[FRACTION] / (1. - parameters[FRACTION]));
    out[TIME] = peak[TIME] - parameters[TIME];
}

// Unknowns for the given parameters, with Newton's method
HOSTDEVICE void solve(const double *parameters, const Expansion &expansion, int nsteps, double *unknowns) {
    // The field starts to move when the force on it, relative to its angle, is a few times H^2; until then, it keeps its energy.
    const int row = (int) ((parameters[TIME] - expansion.time(0)) / expansion.step());
    const double density = expansion.at(row)[DENSITY], angle = parameters[ANGLE], ratio = parameters[FRACTION] / (1. - parameters[FRACTION]);
    double value, force;
    Field<double>{1., 1., parameters[POWER]}.potential(angle, value, force);
    unknowns[LOG_MASS2] = log(START * angle * density / (1.5 * force));
    unknowns[LOG_SCALE2] = log(2. * ratio * density / value) - unknowns[LOG_MASS2];
    for (int iteration = 0; iteration < 20; iteration++) {
        Dual<NUNKNOWNS> peak[2], residual[2];
        find_peak(parameters, unknowns, expansion, nsteps, peak);
        residuals(parameters, peak, residual);
        const double *a = residual[0].slope, *b = residual[1].slope, determinant = a[0] * b[1] - a[1] * b[0];
        double change[NUNKNOWNS] = {(a[1] * residual[1].value - b[1] * residual[0].value) / determinant, (b[0] * residual[0].value - a[0] * residual[1].value) / determinant};
        const double size = fabs(change[0]) + fabs(change[1]), damping = size > 1. ? 1. / size : 1.;
        for (int i = 0; i < NUNKNOWNS; i++) unknowns[i] += damping * change[i];
        if (size < 1e-9) break;
    }
}

// theta and theta' at the start of each step and at the end, or their derivatives for numbers of type Dual<1>
template <typename Number, class ExpansionType>
HOSTDEVICE void integrate_field(const Field<Number> &field, const Number &angle, const ExpansionType &expansion, int nsteps, double *rows) {
    Number species[NPOINTS][NSPECIES], y[NVARIABLES];
    expansion.load(0, species);
    field.initial_state(angle, species[0][DENSITY], y);
    for (int row = 0; row <= nsteps; row++) {
        for (int i = 0; i < NVARIABLES; i++) rows[row * NVARIABLES + i] = kept(y[i]);
        if (row == nsteps) break;
        expansion.load(row, species);
        field.take_step(species, expansion.step(), y);
    }
}

// output: the unknowns, then theta and theta' at the start of each step and at the end
HOSTDEVICE void integrate(const double *parameters, const Expansion &expansion, int nsteps, double *output) {
    solve(parameters, expansion, nsteps, output);
    integrate_field(Field<double>::from_logarithms(output[LOG_MASS2], output[LOG_SCALE2], parameters[POWER]), parameters[ANGLE], expansion, nsteps, output + NUNKNOWNS);
}

// Derivative of the output of integrate, for those of the parameters and of the densities, in ``tangent``
HOSTDEVICE void integrate_tangent(const double *parameters, const double *parameters_dot, const Expansion &expansion, const Expansion &tangent, int nsteps, const double *output,
                                  double *output_dot) {
    // The unknowns are such that the residuals are 0. The last direction is that of the parameters and of the densities.
    constexpr int DIRECTION = NUNKNOWNS;
    using Number = Dual<NUNKNOWNS + 1>;
    const DirectedExpansion directed_expansion(expansion, tangent);
    Number directed_parameters[NPARAMETERS], peak[2], residual[2];
    for (int i = 0; i < NPARAMETERS; i++) {
        directed_parameters[i] = Number(parameters[i]);
        directed_parameters[i].slope[DIRECTION] = parameters_dot[i];
    }
    find_peak(directed_parameters, output, directed_expansion, nsteps, peak);
    residuals(directed_parameters, peak, residual);
    const double *a = residual[0].slope, *b = residual[1].slope, determinant = a[0] * b[1] - a[1] * b[0];
    output_dot[LOG_MASS2] = (a[1] * b[DIRECTION] - b[1] * a[DIRECTION]) / determinant;
    output_dot[LOG_SCALE2] = (b[0] * a[DIRECTION] - a[0] * b[DIRECTION]) / determinant;
    const auto field = Field<Dual<1>>::from_logarithms(directed(output[LOG_MASS2], output_dot[LOG_MASS2]), directed(output[LOG_SCALE2], output_dot[LOG_SCALE2]),
                                                       directed(parameters[POWER], parameters_dot[POWER]));
    integrate_field(field, directed(parameters[ANGLE], parameters_dot[ANGLE]), directed_expansion, nsteps, output_dot + NUNKNOWNS);
}

// As for recombination, the derivatives of each step with respect to its inputs are computed in parallel, then combined by sweeps from the last step to the first one.
constexpr int NINPUTS = NVARIABLES + NUNKNOWNS + 1 + NPOINTS * NSPECIES;  // theta and theta' at the start of the step, the unknowns, n, densities

// Derivatives of the state at the end of a step, of shape (NVARIABLES, NINPUTS), for NDIRECTIONS inputs, the first of which is given
template <int NDIRECTIONS>
HOSTDEVICE void linearize_step(const double *parameters, const Expansion &expansion, int row, const double *output, int first, double *jacobian) {
    using Number = Dual<NDIRECTIONS>;
    Number inputs[NINPUTS], species[NPOINTS][NSPECIES];
    for (int i = 0; i < NVARIABLES; i++) inputs[i] = Number(output[NUNKNOWNS + row * NVARIABLES + i]);
    for (int i = 0; i < NUNKNOWNS; i++) inputs[NVARIABLES + i] = Number(output[i]);
    inputs[NVARIABLES + NUNKNOWNS] = Number(parameters[POWER]);
    for (int i = 0; i < NPOINTS * NSPECIES; i++) inputs[NVARIABLES + NUNKNOWNS + 1 + i] = Number(expansion.at(row, i / NSPECIES)[i % NSPECIES]);
    for (int i = 0; i < NDIRECTIONS; i++) {
        if (first + i < NINPUTS) inputs[first + i].slope[i] = 1.;
    }
    for (int i = 0; i < NPOINTS * NSPECIES; i++) species[i / NSPECIES][i % NSPECIES] = inputs[NVARIABLES + NUNKNOWNS + 1 + i];
    const auto field = Field<Number>::from_logarithms(inputs[NVARIABLES], inputs[NVARIABLES + 1], inputs[NVARIABLES + NUNKNOWNS]);
    field.take_step(species, expansion.step(), inputs);
    for (int i = 0; i < NVARIABLES; i++) {
        for (int direction = 0; direction < NDIRECTIONS; direction++) {
            if (first + direction < NINPUTS) jacobian[i * NINPUTS + first + direction] = inputs[i].slope[direction];
        }
    }
}

// Derivatives of a function of the output of integrate with respect to its inputs
struct Adjoint {
    const double *parameters;
    Expansion expansion;
    const double *output, *jacobians;  // output of integrate, and of linearize_step for each step
    double *parameters_bar, *species_bar;

    // From the derivatives rows_bar with respect to theta and theta' at the points first to last, adds those with respect to the parameters and the densities, and to the unknowns
    HOSTDEVICE void sweep(const double *rows_bar, int first, int last, double *unknowns_bar) const {
        double y_bar[NVARIABLES] = {0., 0.};
        for (int row = last; row >= 0; row--) {
            if (row < last) {
                const double *jacobian = jacobians + row * NVARIABLES * NINPUTS;
                double inputs_bar[NINPUTS];
                UNROLL
                for (int input = 0; input < NINPUTS; input++) inputs_bar[input] = jacobian[input] * y_bar[0] + jacobian[NINPUTS + input] * y_bar[1];
                for (int i = 0; i < NVARIABLES; i++) y_bar[i] = inputs_bar[i];
                for (int i = 0; i < NUNKNOWNS; i++) unknowns_bar[i] += inputs_bar[NVARIABLES + i];
                parameters_bar[POWER] += inputs_bar[NVARIABLES + NUNKNOWNS];
                for (int i = 0; i < NPOINTS * NSPECIES; i++) species_bar[expansion.at(row, i / NSPECIES) - expansion.species + i % NSPECIES] += inputs_bar[NVARIABLES + NUNKNOWNS + 1 + i];
            }
            if (row >= first) {
                for (int i = 0; i < NVARIABLES; i++) y_bar[i] += rows_bar[(row - first) * NVARIABLES + i];
            }
        }
        // initial state, function of the unknowns, n, the angle and the density
        using Number = Dual<NUNKNOWNS + 3>;
        const Number power = Number::variable(parameters[POWER], NUNKNOWNS);
        Number y[NVARIABLES];
        Field<Number>::from_logarithms(Number::variable(output[0], 0), Number::variable(output[1], 1), power)
            .initial_state(Number::variable(parameters[ANGLE], NUNKNOWNS + 1), Number::variable(expansion.at(0)[DENSITY], NUNKNOWNS + 2), y);
        for (int i = 0; i < NVARIABLES; i++) {
            for (int j = 0; j < NUNKNOWNS; j++) unknowns_bar[j] += y_bar[i] * y[i].slope[j];
            parameters_bar[POWER] += y_bar[i] * y[i].slope[NUNKNOWNS];
            parameters_bar[ANGLE] += y_bar[i] * y[i].slope[NUNKNOWNS + 1];
            species_bar[NSPECIES * expansion.first + DENSITY] += y_bar[i] * y[i].slope[NUNKNOWNS + 2];
        }
    }

    HOSTDEVICE void run(const double *output_bar, int nsteps) const {
        double unknowns_bar[NUNKNOWNS] = {output_bar[0], output_bar[1]}, ignored[NUNKNOWNS] = {0., 0.};
        for (int i = 0; i < NPARAMETERS; i++) parameters_bar[i] = 0.;
        sweep(output_bar + NUNKNOWNS, 0, nsteps, unknowns_bar);
        // The unknowns are such that the residuals are 0: minus the inverse of their derivatives, transposed, gives derivatives with respect to the residuals at fixed unknowns
        Dual<NUNKNOWNS> peak[2], residual[2];
        const int row = find_peak(parameters, output, expansion, nsteps, peak);
        residuals(parameters, peak, residual);
        const double *a = residual[0].slope, *b = residual[1].slope, determinant = a[0] * b[1] - a[1] * b[0];
        const double residuals_bar[2] = {(b[0] * unknowns_bar[1] - b[1] * unknowns_bar[0]) / determinant, (a[1] * unknowns_bar[0] - a[0] * unknowns_bar[1]) / determinant};
        parameters_bar[FRACTION] -= residuals_bar[FRACTION] / (parameters[FRACTION] * (1. - parameters[FRACTION]));
        parameters_bar[TIME] -= residuals_bar[TIME];
        // residuals as functions of the state and the density at the three points around the largest ratio, and of n
        constexpr int NEACH = NVARIABLES + 1;
        using Number = Dual<3 * NEACH + 1>;
        const auto field = Field<Number>::from_logarithms(output[LOG_MASS2], output[LOG_SCALE2], Number::variable(parameters[POWER], 3 * NEACH));
        Number ratios[3], values[2], residual_values[2];
        for (int point = 0; point < 3; point++) {
            Number y[NVARIABLES];
            for (int i = 0; i < NVARIABLES; i++) y[i] = Number::variable(output[NUNKNOWNS + (row + point) * NVARIABLES + i], point * NEACH + i);
            ratios[point] = field.ratio(Number::variable(expansion.at(row + point)[DENSITY], point * NEACH + NVARIABLES), y);
        }
        maximum(ratios, expansion.time(row), expansion.step(), values);
        residuals(parameters, values, residual_values);
        double inputs_bar[3 * NEACH + 1], rows_bar[3 * NVARIABLES];
        for (int i = 0; i <= 3 * NEACH; i++) inputs_bar[i] = residuals_bar[0] * residual_values[0].slope[i] + residuals_bar[1] * residual_values[1].slope[i];
        parameters_bar[POWER] += inputs_bar[3 * NEACH];
        for (int point = 0; point < 3; point++) {
            for (int i = 0; i < NVARIABLES; i++) rows_bar[point * NVARIABLES + i] = inputs_bar[point * NEACH + i];
            species_bar[expansion.at(row + point) - expansion.species + DENSITY] += inputs_bar[point * NEACH + NVARIABLES];
        }
        sweep(rows_bar, row, row + 2, ignored);
    }
};

}  // namespace scalar_field
}  // namespace ebax
