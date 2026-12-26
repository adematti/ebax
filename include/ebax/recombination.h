#pragma once
// Recombination of hydrogen and helium with the equations of RECFAST 1.5.2, integrated by Rodas5P on given steps.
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
constexpr double FUDGE = 1.125;
constexpr double THERMAL = 2. * PI * (ELECTRON_MASS / PLANCK) * (BOLTZMANN / PLANCK);  // (THERMAL T)^1.5 is the density of electron states

struct Parameters {
    double temperature;  // of the CMB today, in K
    double hydrogen;  // density of hydrogen nuclei today, in 1/m^3
    double helium_fraction;  // n_He / n_H
};

// 1 - x_H or 1 - x_He in Saha equilibrium.
HOSTDEVICE double saha_neutral(double temperature, double density, double energy, double weight, double other_electrons) {
    // x (x + other) / (1 - x) = ratio
    const double ratio = weight * pow(THERMAL * temperature, 1.5) * exp(-energy / temperature) / density;
    const double linear = ratio + 2. + other_electrons;  // n^2 - linear n + (1 + other) = 0 for the neutral fraction n
    return 2. * (1. + other_electrons) / (linear + sqrt(linear * linear - 4. * (1. + other_electrons)));
}

// Probability that a photon escapes from a line, (1 - exp(-depth)) / depth.
template <typename Number>
HOSTDEVICE Number escape_probability(const Number &depth) {
    if (value_of(depth) > 0.1) return (1. - exponential(-depth)) / depth;
    return 1. - depth * (1. / 2. - depth * (1. / 6. - depth * (1. / 24. - depth * (1. / 120.))));
}

// Derivative of the variables with respect to ln(a). hubble is in 1/s. Without helium, its fraction is constant.
template <typename Number>
HOSTDEVICE_CALL void derivative(const Parameters &parameters, bool with_helium, const Number &lna, const Number &hubble, const Number *y, Number *out) {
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
    const Number gauss1 = (-lna - 7.28) / 0.18, gauss2 = (-lna - 6.73) / 0.33;
    const Number escape = (1. - 0.14 * exponential(-gauss1 * gauss1) + 0.079 * exponential(-gauss2 * gauss2))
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
    const Number continuum_singlet = EINSTEIN_SINGLET / (1. + 0.36 * exponential(0.86 * (logarithm(LINE_SINGLET) + log_ratio)));
    const Number continuum_triplet = EINSTEIN_TRIPLET / 3. / (1. + 0.66 * exponential(0.9 * (logarithm(LINE_TRIPLET) + log_ratio)));
    const Number escape_singlet = escape_probability(EINSTEIN_SINGLET * 3. / (8. * PI * HE_2P * HE_2P * HE_2P) * neutral_density * inverse_hubble);
    const Number escape_triplet = escape_probability(EINSTEIN_TRIPLET * 3. / (8. * PI * HE_2P_TRIPLET * HE_2P_TRIPLET * HE_2P_TRIPLET) * neutral_density * inverse_hubble);
    const Number splitting = exponential((HE_2S - HE_2P) * inverse_temperature) * 3. * (EINSTEIN_SINGLET * escape_singlet + continuum_singlet);
    const Number singlet = (electrons * x_He * hydrogen_density * down_singlet - up_singlet * neutral_He * exponential(-HE_2S * inverse_temperature))
                           * (splitting + TWO_PHOTON_HE) / (splitting + TWO_PHOTON_HE + up_singlet);
    const Number triplet_rate = (EINSTEIN_TRIPLET * escape_triplet + continuum_triplet) * exponential((HE_2S_TRIPLET - HE_2P_TRIPLET) * inverse_temperature);
    const Number triplet = (electrons * x_He * hydrogen_density * down_triplet - 3. * up_triplet * neutral_He * exponential(-HE_2S_TRIPLET * inverse_temperature))
                           * triplet_rate / (up_triplet + triplet_rate + 1e-30);
    out[HELIUM] = -(singlet + triplet) * inverse_hubble;
}

// Conformal Hubble rate (1/Mpc) on a uniform grid of ln(a).
struct Expansion {
    const double *aH;
    double start, spacing;
    int size;

    // Hubble rate in 1/s and its derivative with respect to ln(a)
    HOSTDEVICE void hubble(double lna, double &value, double &slope) const {
        const double position = (lna - start) / spacing;
        int index = (int) position;
        index = index < 0 ? 0 : (index > size - 2 ? size - 2 : index);
        const double difference = aH[index + 1] - aH[index], unit = exponential(-lna) * (LIGHT / MEGAPARSEC);
        value = unit * (aH[index] + (position - index) * difference);
        slope = unit * difference / spacing - value;
    }
};

struct Workspace {
    double u[NVARIABLES], stages[NVARIABLES][rodas5p::NSTAGES];
};

template <int STAGE>
HOSTDEVICE void evaluate_stage(const Parameters &parameters, const Expansion &expansion, bool with_helium, double x, double step, const double *y,
                               const double (&inverse)[NVARIABLES][NVARIABLES], const Dual<NVARIABLES + 1> *jacobian, Workspace &work) {
    double rhs[NVARIABLES];
    if constexpr (STAGE == 0) {
        for (int i = 0; i < NVARIABLES; i++) rhs[i] = jacobian[i].value;
    }
    else {
        UNROLL
        for (int i = 0; i < NVARIABLES; i++) {
            if constexpr (STAGE < 6) {
                double sum = y[i];
                UNROLL
                for (int r = 0; r < STAGE; r++) sum += rodas5p::state_weight(STAGE, r) * work.stages[i][r];
                work.u[i] = sum;
            }
            else work.u[i] += work.stages[i][STAGE - 1];
        }
        const double stage_x = x + rodas5p::stage_time(STAGE) * step;
        double hubble, hubble_slope;
        expansion.hubble(stage_x, hubble, hubble_slope);
        derivative(parameters, with_helium, stage_x, hubble, work.u, rhs);
    }
    UNROLL
    for (int i = 0; i < NVARIABLES; i++) {
        double sum = 0.;
        UNROLL
        for (int r = 0; r < STAGE; r++) sum += rodas5p::stage_weight(STAGE, r) * work.stages[i][r];
        rhs[i] += sum / step + step * rodas5p::drift_weight(STAGE) * jacobian[i].slope[NVARIABLES];
    }
    UNROLL
    for (int i = 0; i < NVARIABLES; i++) work.stages[i][STAGE] = inverse[i][0] * rhs[0] + inverse[i][1] * rhs[1] + inverse[i][2] * rhs[2];
}

// One step from x to x + step. The new state is u + stages[7], and stages[7] estimates the error.
HOSTDEVICE void take_step(const Parameters &parameters, const Expansion &expansion, double x, double step, const double *y, Workspace &work) {
    using Number = Dual<NVARIABLES + 1>;
    const bool with_helium = y[HELIUM] > 1e-7;  // helium recombines completely, before hydrogen
    double hubble, hubble_slope;
    expansion.hubble(x, hubble, hubble_slope);
    Number variables[NVARIABLES], jacobian[NVARIABLES];
    for (int i = 0; i < NVARIABLES; i++) variables[i] = Number::variable(y[i], i);
    const Number time = Number::variable(x, NVARIABLES);
    derivative(parameters, with_helium, time, time.chain(hubble, hubble_slope), variables, jacobian);
    double matrix[NVARIABLES][NVARIABLES], inverse[NVARIABLES][NVARIABLES];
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
    const double inverse_determinant = 1. / (matrix[0][0] * inverse[0][0] + matrix[0][1] * inverse[1][0] + matrix[0][2] * inverse[2][0]);
    UNROLL
    for (int i = 0; i < 3; i++) {
        UNROLL
        for (int j = 0; j < 3; j++) inverse[i][j] *= inverse_determinant;
    }
    evaluate_stage<0>(parameters, expansion, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<1>(parameters, expansion, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<2>(parameters, expansion, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<3>(parameters, expansion, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<4>(parameters, expansion, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<5>(parameters, expansion, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<6>(parameters, expansion, with_helium, x, step, y, inverse, jacobian, work);
    evaluate_stage<7>(parameters, expansion, with_helium, x, step, y, inverse, jacobian, work);
}

// Saha equilibrium for helium and hydrogen, and matter at the temperature of radiation.
HOSTDEVICE void initial_state(const Parameters &parameters, double x, double *y) {
    const double temperature = parameters.temperature * exp(-x), density = parameters.hydrogen * exp(-3. * x);
    y[HYDROGEN] = 1. - saha_neutral(temperature, density, KELVIN * H_ION, 1., parameters.helium_fraction);
    y[HELIUM] = 1. - saha_neutral(temperature, density * parameters.helium_fraction, KELVIN * HE_ION, 4., 1. / parameters.helium_fraction);
    y[TEMPERATURE] = 1.;
}

// output has one row more than there are steps, the last one with the final state only.
HOSTDEVICE void integrate(const Parameters &parameters, const Expansion &expansion, const double *step_ends, int nsteps, double x, double *output) {
    double y[NVARIABLES];
    Workspace work;
    initial_state(parameters, x, y);
    for (int istep = 0; istep <= nsteps; istep++) {
        double *row = output + istep * NOUTPUTS;
        for (int i = 0; i < NVARIABLES; i++) row[i] = y[i];
        if (istep < nsteps) take_step(parameters, expansion, x, step_ends[istep] - x, y, work);
        UNROLL
        for (int dense = 0; dense < rodas5p::NDENSE; dense++) {
            UNROLL
            for (int i = 0; i < NVARIABLES; i++) {
                double sum = 0.;
                if (istep < nsteps) {
                    UNROLL
                    for (int s = 0; s < rodas5p::NSTAGES; s++) sum += rodas5p::dense_weight(dense, s) * work.stages[i][s];
                }
                row[(1 + dense) * NVARIABLES + i] = sum;
            }
        }
        if (istep == nsteps) break;
        for (int i = 0; i < NVARIABLES; i++) y[i] = work.u[i] + work.stages[i][rodas5p::NSTAGES - 1];
        x = step_ends[istep];
    }
}

}  // namespace recombination
}  // namespace ebax
