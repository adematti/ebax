#pragma once
// Recombination of hydrogen and helium with the equations of RECFAST 1.5.2, integrated by Rodas5P on given steps.
// The corrections to these equations are those of CAMB 2, fitted to CosmoRec (Lewis 2026, arXiv:2607.14854, section V.2).
//
// The equations follow the original RECFAST code, by way of its Python version in DISCO-EB. RECFAST is distributed under this licence:
//
// Integrator for Cosmic Recombination of Hydrogen and Helium, developed by Douglas Scott (dscott@astro.ubc.ca), based on calculations in
// the papers Seager, Sasselov & Scott (ApJ, 523, L1, 1999; ApJS, 128, 407, 2000) and "fudge" updates in Wong, Moss & Scott (2008).
//
// Permission to use, copy, modify and distribute without fee or royalty at any tier, this software and its documentation, for any purpose
// and without fee or royalty is hereby granted, provided that you agree to comply with the following copyright notice and statements,
// including the disclaimer, and that the same appear on ALL copies of the software and documentation, including modifications that you
// make for internal use or for distribution:
//
// Copyright 1999-2010 by University of British Columbia.  All rights reserved.
//
// THIS SOFTWARE IS PROVIDED "AS IS", AND U.B.C. MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR IMPLIED. BY WAY OF EXAMPLE, BUT NOT
// LIMITATION, U.B.C. MAKES NO REPRESENTATIONS OR WARRANTIES OF MERCHANTABILITY OR FITNESS FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF THE
// LICENSED SOFTWARE OR DOCUMENTATION WILL NOT INFRINGE ANY THIRD PARTY PATENTS, COPYRIGHTS, TRADEMARKS OR OTHER RIGHTS.
#include "dual.h"
#include "rodas5p.h"

namespace ebax {
namespace recombination {

enum Variable {HYDROGEN, HELIUM, TEMPERATURE, NVARIABLES};  // x_H = n_HII / n_H, x_He = n_HeII / n_He, T_m / T_cmb0 in 1 / a
constexpr int NOUTPUTS = (1 + rodas5p::NDENSE) * NVARIABLES;  // the variables, and the coefficients of their interpolation up to the next step

// SI units
constexpr double PI = 3.14159265358979323846;
constexpr double LIGHT = 2.99792458e8, PLANCK = 6.62607015e-34, BOLTZMANN = 1.380649e-23, ELECTRON_MASS = 9.1093837015e-31;
constexpr double HYDROGEN_MASS = 1.67353284e-27, HELIUM_TO_HYDROGEN_MASS = 3.97146570884, THOMSON = 6.6524587321e-29, STEFAN_BOLTZMANN = 5.670374419e-8;
constexpr double MEGAPARSEC = 3.0856775814913674e22;
constexpr double TWO_PHOTON_H = 8.2245809, TWO_PHOTON_HE = 51.3;  // 2s - 1s rates
// levels in 1/m
constexpr double H_ION = 1.096787737e7, H_ALPHA = 8.225916453e6, HE_ION = 1.98310772e7, HE_2S = 1.66277434e7, HE_2P = 1.71134891e7;
constexpr double HE_2P_TRIPLET = 1.690871466e7, HE_2S_TRIPLET = 1.5985597526e7, HE_2S_TRIPLET_ION = 3.8454693845e6;
constexpr double EINSTEIN_SINGLET = 1.798287e9, EINSTEIN_TRIPLET = 177.58;
constexpr double PHOTOIONIZATION_SINGLET = 1.436289e-22, PHOTOIONIZATION_TRIPLET = 1.484872e-22;  // of hydrogen, at the helium lines
constexpr double KELVIN = PLANCK * LIGHT / BOLTZMANN;  // from a level in 1/m to K
// Corrections fitted to CosmoRec, as functions of the temperature of radiation relative to today: recombination coefficient of hydrogen, and two Gaussians in the logarithm
// of this temperature for the escape of Lyman alpha photons
constexpr double TEMPERATURE_TODAY = 2.7255;
constexpr double FUDGE = 1.125, FUDGE_HE = 0.84724;
constexpr double GAUSS_AMPLITUDE1 = -0.139527, GAUSS_CENTER1 = 7.281306, GAUSS_WIDTH1 = 0.163897;
constexpr double GAUSS_AMPLITUDE2 = 0.0729892, GAUSS_CENTER2 = 6.766704, GAUSS_WIDTH2 = 0.278583;
constexpr double THERMAL = 2. * PI * (ELECTRON_MASS / PLANCK) * (BOLTZMANN / PLANCK);  // (THERMAL T)^1.5 is the density of electron states

constexpr int NPARAMETERS = 3;
template <typename Number>
struct Parameters {
    Number temperature;  // of the CMB today, in K
    Number hydrogen;  // density of hydrogen nuclei today, in 1/m^3
    Number helium_fraction;  // n_He / n_H
};

// 1 - x_H or 1 - x_He in Saha equilibrium.
template <typename Number>
HOSTDEVICE Number saha_neutral(const Number &temperature, const Number &density, double energy, double weight, const Number &other_electrons) {
    // x (x + other) / (1 - x) = ratio
    const Number root_states = square_root(THERMAL * temperature);
    const Number ratio = weight * root_states * root_states * root_states * exponential(-energy / temperature) / density;
    const Number linear = ratio + 2. + other_electrons;  // n^2 - linear n + (1 + other) = 0 for the neutral fraction n
    return 2. * (1. + other_electrons) / (linear * (1. + square_root(1. - 4. * (1. + other_electrons) / linear / linear)));
}

// Probability that a photon escapes from a line, (1 - exp(-depth)) / depth.
template <typename Number>
HOSTDEVICE Number escape_probability(const Number &depth) {
    if (value_of(depth) > 0.1) return (1. - exponential(-depth)) / depth;
    return 1. - depth * (1. / 2. - depth * (1. / 6. - depth * (1. / 24. - depth * (1. / 120.))));
}

// Factor of the recombination rate of helium, fitted to CosmoRec for 1500 < z < 3000. Helium is in equilibrium before, and neutral after.
template <typename Number>
HOSTDEVICE Number helium_rate_correction(const Number &relative_temperature) {
    const Number u = (relative_temperature - 1. - 1968.1135) / 774.03124, u2 = u * u;
    return 1. + (0.07805481 + 0.8993687 * u - 3.063897 * u2) / (1. + 3.752520 * u2 + 18.12676 * u2 * u2);
}

// Derivative of the variables with respect to ln(a). hubble is in 1/s. Without helium, its fraction is constant.
template <typename Number, typename Scalar>
HOSTDEVICE_CALL void derivative(const Parameters<Scalar> &parameters, bool with_helium, const Number &lna, const Number &hubble, const Number *y, Number *out) {
    const Number redshift1 = exponential(-lna);
    const Number radiation_temperature = parameters.temperature * redshift1;
    const Number hydrogen_density = parameters.hydrogen * redshift1 * redshift1 * redshift1;
    const Number x_H = y[HYDROGEN], x_He = y[HELIUM], temperature = y[TEMPERATURE] * radiation_temperature;
    const Number electrons = x_H + parameters.helium_fraction * x_He;
    const Number neutral_H = 1. - x_H;
    const Number root_states = square_root(THERMAL * temperature), states = root_states * root_states * root_states;
    const Number inverse_hubble = 1. / hubble, inverse_temperature = KELVIN / temperature;

    // hydrogen
    const Number log_temperature = logarithm(temperature / 1e4);
    const Number down = 4.309e-19 * exponential(-0.6166 * log_temperature) / (1. + 0.6703 * exponential(0.5300 * log_temperature));
    const Number up = down * states * exponential((H_ALPHA - H_ION) * inverse_temperature);
    const Number relative_temperature = radiation_temperature / TEMPERATURE_TODAY, log_relative = logarithm(relative_temperature);
    const Number gauss1 = (log_relative - GAUSS_CENTER1) / GAUSS_WIDTH1, gauss2 = (log_relative - GAUSS_CENTER2) / GAUSS_WIDTH2;
    const Number escape = (1. + GAUSS_AMPLITUDE1 * exponential(-gauss1 * gauss1) + GAUSS_AMPLITUDE2 * exponential(-gauss2 * gauss2))
                          * inverse_hubble / (8. * PI * H_ALPHA * H_ALPHA * H_ALPHA) * hydrogen_density * neutral_H;
    const Number two_photon = 1. + escape * TWO_PHOTON_H;
    out[HYDROGEN] = -(electrons * x_H * hydrogen_density * down - up * neutral_H * exponential(-H_ALPHA * inverse_temperature))
                    * two_photon * inverse_hubble / (two_photon / FUDGE + escape * up);

    // matter temperature, in units of the radiation temperature: Compton scattering against expansion
    constexpr double COMPTON = 8. / 3. * THOMSON / (ELECTRON_MASS * LIGHT) * 4. * STEFAN_BOLTZMANN / LIGHT;
    const Number radiation2 = radiation_temperature * radiation_temperature;
    out[TEMPERATURE] = COMPTON * radiation2 * radiation2 * electrons / (1. + electrons + parameters.helium_fraction) * inverse_hubble * (1. - y[TEMPERATURE]) - y[TEMPERATURE];

    out[HELIUM] = Number(0.);
    if (!with_helium) return;
    // helium, singlet and triplet
    const Number neutral_He = at_least(1. - x_He, 1e-9);
    const Number neutral_density = parameters.helium_fraction * hydrogen_density * neutral_He;
    // case B recombination coefficients, in m^3/s
    const Number root0 = square_root(temperature / 3.), log0 = logarithm(1. + root0), log1 = logarithm(1. + square_root(temperature / 1.30017e5));
    const Number down_singlet = 1.8030177e-17 / root0 * exponential(-(1. - 0.711) * log0 - (1. + 0.711) * log1);
    const Number down_triplet = 4.9431069e-17 / root0 * exponential(-(1. - 0.761) * log0 - (1. + 0.761) * log1);
    const Number up_singlet = 4. * down_singlet * states * exponential((HE_2S - HE_ION) * inverse_temperature);
    const Number up_triplet = (4. / 3.) * down_triplet * states * exponential(-HE_2S_TRIPLET_ION * inverse_temperature);
    // absorption of the helium lines by neutral hydrogen: u^p / (u^p + c g^p), with u the neutral fraction and g = line_strength / doppler
    const Number doppler = square_root(2. * BOLTZMANN / (HYDROGEN_MASS * HELIUM_TO_HYDROGEN_MASS * LIGHT * LIGHT) * temperature);
    const Number log_ratio = logarithm(parameters.helium_fraction * neutral_He / (doppler * at_least(neutral_H, 1e-12)));
    constexpr double SQRT_PI = 1.7724538509055160273;
    constexpr double LINE_SINGLET = 3. * EINSTEIN_SINGLET / (SQRT_PI * PHOTOIONIZATION_SINGLET * 8. * PI * LIGHT * HE_2P * HE_2P * HE_2P);
    constexpr double LINE_TRIPLET = 3. * EINSTEIN_TRIPLET / (SQRT_PI * PHOTOIONIZATION_TRIPLET * 8. * PI * LIGHT * HE_2P_TRIPLET * HE_2P_TRIPLET * HE_2P_TRIPLET);
    const Number continuum_singlet = EINSTEIN_SINGLET / (1. + 0.36 * exponential(FUDGE_HE * (logarithm(LINE_SINGLET) + log_ratio)));
    const Number continuum_triplet = EINSTEIN_TRIPLET / 3. / (1. + 0.66 * exponential(0.9 * (logarithm(LINE_TRIPLET) + log_ratio)));
    const Number escape_singlet = escape_probability(EINSTEIN_SINGLET * 3. / (8. * PI * HE_2P * HE_2P * HE_2P) * neutral_density * inverse_hubble);
    const Number escape_triplet = escape_probability(EINSTEIN_TRIPLET * 3. / (8. * PI * HE_2P_TRIPLET * HE_2P_TRIPLET * HE_2P_TRIPLET) * neutral_density * inverse_hubble);
    const Number splitting = exponential((HE_2S - HE_2P) * inverse_temperature) * 3. * (EINSTEIN_SINGLET * escape_singlet + continuum_singlet);
    const Number singlet = (electrons * x_He * hydrogen_density * down_singlet - up_singlet * neutral_He * exponential(-HE_2S * inverse_temperature))
                           * (splitting + TWO_PHOTON_HE) / (splitting + TWO_PHOTON_HE + up_singlet);
    const Number triplet_rate = (EINSTEIN_TRIPLET * escape_triplet + continuum_triplet) * exponential((HE_2S_TRIPLET - HE_2P_TRIPLET) * inverse_temperature);
    const Number triplet = (electrons * x_He * hydrogen_density * down_triplet - 3. * up_triplet * neutral_He * exponential(-HE_2S_TRIPLET * inverse_temperature))
                           * triplet_rate / (up_triplet + triplet_rate + 1e-30);
    out[HELIUM] = -(singlet + triplet) * helium_rate_correction(relative_temperature) * inverse_hubble;
}

using rodas5p::NTIMES;

// Hubble rate in 1/s at the time of each stage of a step, and its derivative with respect to ln(a) at the start.
template <typename Number>
struct Hubble {
    Number values[NTIMES], slope;
};

// Conformal Hubble rate (1/Mpc) on a uniform grid of ln(a).
struct Expansion {
    const double *aH;
    double start, spacing;
    int size;

    // The Hubble rate at lna is weights[0] aH[index] + weights[1] aH[index + 1]
    HOSTDEVICE int locate(double lna, double *weights) const {
        const double position = (lna - start) / spacing;
        int index = (int) position;
        index = index < 0 ? 0 : (index > size - 2 ? size - 2 : index);
        const double fraction = position - index, unit = exponential(-lna) * (LIGHT / MEGAPARSEC);
        weights[0] = unit * (1. - fraction);
        weights[1] = unit * fraction;
        return index;
    }

    HOSTDEVICE Hubble<double> hubble(double x, double step) const {
        Hubble<double> out;
        double weights[2];
        for (int time = NTIMES - 1; time >= 0; time--) {
            const int index = locate(x + rodas5p::stage_time(time) * step, weights);
            out.values[time] = weights[0] * aH[index] + weights[1] * aH[index + 1];
            if (time == 0) out.slope = (weights[0] + weights[1]) * (aH[index + 1] - aH[index]) / spacing - out.values[0];
        }
        return out;
    }

    // Transpose of hubble: aH_bar += its transpose applied to the derivatives with respect to the values and the slope
    HOSTDEVICE void hubble_adjoint(double x, double step, Hubble<double> bar, double *aH_bar) const {
        double weights[2];
        bar.values[0] -= bar.slope;
        for (int time = 0; time < NTIMES; time++) {
            const int index = locate(x + rodas5p::stage_time(time) * step, weights);
            const double slope_bar = time == 0 ? bar.slope * (weights[0] + weights[1]) / spacing : 0.;
            aH_bar[index] += weights[0] * bar.values[time] - slope_bar;
            aH_bar[index + 1] += weights[1] * bar.values[time] + slope_bar;
        }
    }
};

// The Hubble rate, and its derivative for that of aH in ``tangent``
struct DirectedExpansion {
    Expansion expansion, tangent;

    HOSTDEVICE Hubble<Dual<1>> hubble(double x, double step) const {
        const Hubble<double> value = expansion.hubble(x, step), derivative = tangent.hubble(x, step);  // this is a linear function of aH
        Hubble<Dual<1>> out;
        for (int time = 0; time < NTIMES; time++) out.values[time] = directed(value.values[time], derivative.values[time]);
        out.slope = directed(value.slope, derivative.slope);
        return out;
    }
};

template <typename Number>
struct Workspace {
    Number u[NVARIABLES], stages[NVARIABLES][rodas5p::NSTAGES];
};

template <int STAGE, typename Number>
HOSTDEVICE void evaluate_stage(const Parameters<Number> &parameters, const Hubble<Number> &hubble, bool with_helium, double x, double step, const Number *y,
                               const Number (&inverse)[NVARIABLES][NVARIABLES], const Dual<NVARIABLES + 1, Number> *jacobian, Workspace<Number> &work) {
    Number rhs[NVARIABLES];
    if constexpr (STAGE == 0) {
        for (int i = 0; i < NVARIABLES; i++) rhs[i] = jacobian[i].value;
    }
    else {
        UNROLL
        for (int i = 0; i < NVARIABLES; i++) {
            if constexpr (STAGE < 6) {
                Number sum = y[i];
                UNROLL
                for (int r = 0; r < STAGE; r++) sum = sum + rodas5p::state_weight(STAGE, r) * work.stages[i][r];
                work.u[i] = sum;
            }
            else work.u[i] = work.u[i] + work.stages[i][STAGE - 1];  // the weights are those of the previous stage, and 1
        }
        derivative(parameters, with_helium, Number(x + rodas5p::stage_time(STAGE) * step), hubble.values[rodas5p::time_index(STAGE)], work.u, rhs);
    }
    UNROLL
    for (int i = 0; i < NVARIABLES; i++) {
        Number sum = rhs[i] + step * rodas5p::drift_weight(STAGE) * jacobian[i].slope[NVARIABLES];
        UNROLL
        for (int r = 0; r < STAGE; r++) sum = sum + rodas5p::stage_weight(STAGE, r) / step * work.stages[i][r];
        rhs[i] = sum;
    }
    UNROLL
    for (int i = 0; i < NVARIABLES; i++) work.stages[i][STAGE] = inverse[i][0] * rhs[0] + inverse[i][1] * rhs[1] + inverse[i][2] * rhs[2];
}

// One step from x to x + step. The new state is u + stages[7], and stages[7] estimates the error.
template <typename Number>
HOSTDEVICE void take_step(const Parameters<Number> &parameters, const Hubble<Number> &hubble, double x, double step, const Number *y, Workspace<Number> &work) {
    using Variable = Dual<NVARIABLES + 1, Number>;
    const bool with_helium = value_of(y[HELIUM]) > 1e-7;  // helium recombines completely, before hydrogen
    Variable variables[NVARIABLES], jacobian[NVARIABLES];
    for (int i = 0; i < NVARIABLES; i++) variables[i] = Variable::variable(y[i], i);
    const Variable time = Variable::variable(Number(x), NVARIABLES);
    derivative(parameters, with_helium, time, time.chain(hubble.values[0], hubble.slope), variables, jacobian);
    Number matrix[NVARIABLES][NVARIABLES], inverse[NVARIABLES][NVARIABLES];
    UNROLL
    for (int i = 0; i < NVARIABLES; i++) {
        UNROLL
        for (int j = 0; j < NVARIABLES; j++) matrix[i][j] = (i == j ? 1. / (step * rodas5p::GAMMA) : 0.) - jacobian[i].slope[j];
    }
    // inverse from the cofactors
    UNROLL
    for (int i = 0; i < 3; i++) {
        UNROLL
        for (int j = 0; j < 3; j++)
            inverse[j][i] = matrix[(i + 1) % 3][(j + 1) % 3] * matrix[(i + 2) % 3][(j + 2) % 3] - matrix[(i + 1) % 3][(j + 2) % 3] * matrix[(i + 2) % 3][(j + 1) % 3];
    }
    const Number inverse_determinant = 1. / (matrix[0][0] * inverse[0][0] + matrix[0][1] * inverse[1][0] + matrix[0][2] * inverse[2][0]);
    UNROLL
    for (int i = 0; i < 3; i++) {
        UNROLL
        for (int j = 0; j < 3; j++) inverse[i][j] = inverse[i][j] * inverse_determinant;
    }
    evaluate_stage<0>(parameters, hubble, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<1>(parameters, hubble, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<2>(parameters, hubble, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<3>(parameters, hubble, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<4>(parameters, hubble, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<5>(parameters, hubble, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<6>(parameters, hubble, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<7>(parameters, hubble, with_helium, x, step, y, inverse, jacobian, work);
}

// Saha equilibrium for helium and hydrogen, and matter at the temperature of radiation.
template <typename Number>
HOSTDEVICE void initial_state(const Parameters<Number> &parameters, double x, Number *y) {
    const Number temperature = parameters.temperature * exp(-x), density = parameters.hydrogen * exp(-3. * x);
    y[HYDROGEN] = 1. - saha_neutral<Number>(temperature, density, KELVIN * H_ION, 1., parameters.helium_fraction);
    y[HELIUM] = 1. - saha_neutral<Number>(temperature, density * parameters.helium_fraction, KELVIN * HE_ION, 4., 1. / parameters.helium_fraction);
    y[TEMPERATURE] = Number(1.);
}

// Weighted sum of the stages of the variable i, for the continuous extension
template <typename Number>
HOSTDEVICE Number dense_output(const Workspace<Number> &work, int dense, int i) {
    Number sum(0.);
    UNROLL
    for (int s = 0; s < rodas5p::NSTAGES; s++) sum = sum + rodas5p::dense_weight(dense, s) * work.stages[i][s];
    return sum;
}

// output has one row more than there are steps, the last one with the final state only. With numbers of type Dual<1> and a DirectedExpansion, it is the derivative.
template <typename Number, class ExpansionType>
HOSTDEVICE void integrate(const Parameters<Number> &parameters, const ExpansionType &expansion, const double *step_ends, int nsteps, double x, double *output) {
    Number y[NVARIABLES];
    Workspace<Number> work;
    initial_state(parameters, x, y);
    for (int istep = 0; istep <= nsteps; istep++) {
        double *row = output + istep * NOUTPUTS;
        for (int i = 0; i < NVARIABLES; i++) row[i] = kept(y[i]);
        if (istep == nsteps) {
            for (int i = NVARIABLES; i < NOUTPUTS; i++) row[i] = 0.;
            break;
        }
        const double step = step_ends[istep] - x;
        take_step(parameters, expansion.hubble(x, step), x, step, y, work);
        UNROLL
        for (int dense = 0; dense < rodas5p::NDENSE; dense++) {
            UNROLL
            for (int i = 0; i < NVARIABLES; i++) row[(1 + dense) * NVARIABLES + i] = kept(dense_output(work, dense, i));
        }
        for (int i = 0; i < NVARIABLES; i++) y[i] = work.u[i] + work.stages[i][rodas5p::NSTAGES - 1];
        x = step_ends[istep];
    }
}

// The derivatives of the integration are obtained in two parts. The derivatives of each step with respect to its inputs do not depend on those of
// the other steps, so that they are computed in parallel. A sweep from the last step to the first one then combines them.
constexpr int NINPUTS = NVARIABLES + NPARAMETERS + NTIMES + 1;  // state at the start of the step, parameters, Hubble rates

// Derivatives of the new state and of the coefficients of the interpolation with respect to NDIRECTIONS inputs, the first of which is given.
// jacobian has shape (NOUTPUTS, NINPUTS).
template <int NDIRECTIONS>
HOSTDEVICE void linearize_step(const double *parameters, const Expansion &expansion, double x, double step, const double *y, int first, double *jacobian) {
    using Number = Dual<NDIRECTIONS>;
    const Hubble<double> hubble = expansion.hubble(x, step);
    Number inputs[NINPUTS];
    for (int i = 0; i < NVARIABLES; i++) inputs[i] = Number(y[i]);
    for (int i = 0; i < NPARAMETERS; i++) inputs[NVARIABLES + i] = Number(parameters[i]);
    for (int i = 0; i < NTIMES; i++) inputs[NVARIABLES + NPARAMETERS + i] = Number(hubble.values[i]);
    inputs[NINPUTS - 1] = Number(hubble.slope);
    for (int i = 0; i < NDIRECTIONS; i++) inputs[first + i].slope[i] = 1.;
    Hubble<Number> hubble_input;
    for (int i = 0; i < NTIMES; i++) hubble_input.values[i] = inputs[NVARIABLES + NPARAMETERS + i];
    hubble_input.slope = inputs[NINPUTS - 1];
    Workspace<Number> work;
    take_step<Number>({inputs[NVARIABLES], inputs[NVARIABLES + 1], inputs[NVARIABLES + 2]}, hubble_input, x, step, inputs, work);
    for (int i = 0; i < NVARIABLES; i++) {
        const Number end = work.u[i] + work.stages[i][rodas5p::NSTAGES - 1];
        for (int direction = 0; direction < NDIRECTIONS; direction++) jacobian[i * NINPUTS + first + direction] = end.slope[direction];
        for (int dense = 0; dense < rodas5p::NDENSE; dense++) {
            const Number coefficient = dense_output(work, dense, i);
            for (int direction = 0; direction < NDIRECTIONS; direction++)
                jacobian[((1 + dense) * NVARIABLES + i) * NINPUTS + first + direction] = coefficient.slope[direction];
        }
    }
}

// Derivatives of a function of the output of integrate with respect to the parameters and to aH, given its derivatives with respect to the output,
// and the result of linearize_step for each step. aH_bar must be 0 at the start.
HOSTDEVICE void integrate_adjoint(const double *parameters, const Expansion &expansion, const double *step_ends, int nsteps, double x_start, const double *jacobians,
                                  const double *output_bar, double *parameters_bar, double *aH_bar) {
    double y_bar[NVARIABLES], inputs_bar[NINPUTS];
    for (int i = 0; i < NVARIABLES; i++) y_bar[i] = output_bar[nsteps * NOUTPUTS + i];
    for (int i = 0; i < NPARAMETERS; i++) parameters_bar[i] = 0.;
    for (int istep = nsteps - 1; istep >= 0; istep--) {
        const double *jacobian = jacobians + istep * NOUTPUTS * NINPUTS, *row = output_bar + istep * NOUTPUTS;
        UNROLL
        for (int input = 0; input < NINPUTS; input++) {
            double sum = 0.;
            UNROLL
            for (int i = 0; i < NOUTPUTS; i++) sum += jacobian[i * NINPUTS + input] * (i < NVARIABLES ? y_bar[i < NVARIABLES ? i : 0] : row[i]);
            inputs_bar[input] = sum;
        }
        for (int i = 0; i < NVARIABLES; i++) y_bar[i] = inputs_bar[i] + row[i];
        for (int i = 0; i < NPARAMETERS; i++) parameters_bar[i] += inputs_bar[NVARIABLES + i];
        Hubble<double> hubble_bar;
        for (int i = 0; i < NTIMES; i++) hubble_bar.values[i] = inputs_bar[NVARIABLES + NPARAMETERS + i];
        hubble_bar.slope = inputs_bar[NINPUTS - 1];
        const double x = istep > 0 ? step_ends[istep - 1] : x_start;
        expansion.hubble_adjoint(x, step_ends[istep] - x, hubble_bar, aH_bar);
    }
    using Number = Dual<NPARAMETERS>;
    Number y[NVARIABLES];
    initial_state<Number>({Number::variable(parameters[0], 0), Number::variable(parameters[1], 1), Number::variable(parameters[2], 2)}, x_start, y);
    for (int i = 0; i < NVARIABLES; i++) {
        for (int parameter = 0; parameter < NPARAMETERS; parameter++) parameters_bar[parameter] += y_bar[i] * y[i].slope[parameter];
    }
}

}  // namespace recombination
}  // namespace ebax
