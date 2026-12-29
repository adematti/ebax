#pragma once
// What the universe contains, and the coefficients of the perturbation equations.
//
// A content is a set of options, see the end of this file. Each coefficient is a function of ln(a), declared once below, with the power of k that multiplies it in the equations and the option
// that needs it. The coefficients of a content are numbered by the compiler, in the order of this list. Python fills them by name: those of all contents in perturbations.py, and the others in
// gravity.py, dark_sector.py and scalar_field.py. The values at a given time and wavenumber, with the power of k, are called rates.
//
// Species have the names of CLASS: B for baryons, G for photons, UR for massless neutrinos, NCDM for massive ones, DE for dark energy, DR for dark radiation.
#include "common.h"

namespace ebax {

enum Option : unsigned {
    ALWAYS = 0,
    MASSIVE_NEUTRINOS = 1,
    FLUID = 2,          // dark energy that follows the parameterized post-Friedmann prescription (Fang, Hu & Lewis 2008), instead of a cosmological constant
    CURVATURE = 4,      // needs FLUID
    HORNDESKI = 8,      // scalar field of Horndeski gravity as dark energy, instead of FLUID (Zumalacarregui et al. 2017)
    MODIFIED = 16,      // potentials that respond to matter with other strengths than in general relativity, instead of FLUID
    INTERACTION = 32,   // of cold dark matter with dark energy; needs FLUID
    DECAY = 64,         // of cold dark matter and massive neutrinos to dark radiation; needs MASSIVE_NEUTRINOS
    SCALAR_FIELD = 128  // in addition to the rest, like early dark energy
};

// Name, power of k, option. aH is the conformal Hubble rate in 1/Mpc, tau the conformal time, and g_x = 4 pi G a^2 rho_x in 1/Mpc^2, g_x+ = 4 pi G a^2 (rho_x + p_x).
// Primes are derivatives with respect to ln(a).
#define EBAX_COEFFICIENTS(X) \
    X(INVERSE_AH, 1, ALWAYS)                    /* 1 / aH */ \
    X(INVERSE_AH2, 2, ALWAYS)                   /* 1 / aH^2 */ \
    X(SCATTERING, 0, ALWAYS)                    /* kappa_dot / aH */ \
    X(INVERSE_TAU, 0, ALWAYS)                   /* 1 / (aH tau) */ \
    X(SOUND_SPEED2, 1, ALWAYS)                  /* c_b^2 / aH */ \
    X(DENSITY_CDM, 0, ALWAYS)                   /* g_c / aH^2 */ \
    X(DENSITY_B, 0, ALWAYS) \
    X(DENSITY_G, 0, ALWAYS) \
    X(DENSITY_UR, 0, ALWAYS)                    /* massless */ \
    X(FLUX_B, -1, ALWAYS)                       /* g_b / aH */ \
    X(FLUX_G, -1, ALWAYS) \
    X(FLUX_UR, -1, ALWAYS) \
    X(DRAG, 0, ALWAYS)                          /* R kappa_dot / aH, R = 4 rho_g / (3 rho_b) */ \
    X(RADIATION, -2, ALWAYS)                    /* g_g + g_ur */ \
    X(DRAG_CONFORMAL, -1, ALWAYS)               /* R kappa_dot */ \
    /* Massive neutrinos: g_m is what 4 pi G a^2 rho would be without mass. For each momentum bin, of velocity v: v / aH, then v and 1 / v times the fraction that did not decay. */ \
    X(DENSITY_NCDM, 0, MASSIVE_NEUTRINOS)       /* g_m / aH^2 */ \
    X(FLUX_NCDM, -1, MASSIVE_NEUTRINOS)         /* g_m / aH */ \
    X(STREAMING_SPEED_1, 1, MASSIVE_NEUTRINOS) X(STREAMING_SPEED_2, 1, MASSIVE_NEUTRINOS) X(STREAMING_SPEED_3, 1, MASSIVE_NEUTRINOS) \
    X(SPEED_1, 0, MASSIVE_NEUTRINOS) X(SPEED_2, 0, MASSIVE_NEUTRINOS) X(SPEED_3, 0, MASSIVE_NEUTRINOS) \
    X(INVERSE_SPEED_1, 0, MASSIVE_NEUTRINOS) X(INVERSE_SPEED_2, 0, MASSIVE_NEUTRINOS) X(INVERSE_SPEED_3, 0, MASSIVE_NEUTRINOS) \
    /* Dark energy as a fluid, instead of a cosmological constant */ \
    X(RHO_PLUS_P, -2, FLUID)                    /* g_x+ of everything but dark energy, minus the curvature */ \
    X(RHO_PLUS_P_DE, -2, FLUID)                 /* g_x+ of dark energy */ \
    X(RHO_PLUS_P_RATIO, 0, FLUID)               /* that of dark energy relative to that of everything else */ \
    /* Curvature K, in 1/Mpc^2 */ \
    X(CURVATURE_SQUARE, -2, CURVATURE)          /* K */ \
    X(CURVATURE_DENSITY, 0, CURVATURE)          /* K / aH^2 */ \
    X(CURVATURE_STREAMING, -1, CURVATURE)       /* K / aH, then K v / aH for each momentum bin of massive neutrinos */ \
    X(CURVATURE_STREAMING_1, -1, CURVATURE) X(CURVATURE_STREAMING_2, -1, CURVATURE) X(CURVATURE_STREAMING_3, -1, CURVATURE) \
    /* Horndeski gravity: coefficients of the equations of synchronous.h, see gravity.py. Names give the equation, then the source. */ \
    X(INVERSE_MASS2, 0, HORNDESKI)              /* 1 / M^2, M being the Planck mass relative to its usual value */ \
    X(HALF_ALPHA_M, 0, HORNDESKI)               /* alpha_M / 2 */ \
    X(H_CONTRAST, 0, HORNDESKI) X(H_CURVATURE, 2, HORNDESKI) X(H_FIELD_RATE, 0, HORNDESKI) X(H_FIELD, 0, HORNDESKI) X(H_FIELD_GRADIENT, 2, HORNDESKI) \
    X(ETA_FIELD_RATE, 0, HORNDESKI) X(ETA_FIELD, 0, HORNDESKI) \
    X(FIELD_GROWTH, 0, HORNDESKI) \
    X(RATE_FRICTION, 0, HORNDESKI) X(RATE_FIELD, 0, HORNDESKI) X(RATE_GRADIENT, 2, HORNDESKI) X(RATE_CONTRAST, 0, HORNDESKI) X(RATE_PRESSURE, 0, HORNDESKI) \
    /* Modified strengths of gravity: k^2 Phi = -4 pi G a^2 nu rho Delta and k^2 Psi = -4 pi G a^2 mu (rho Delta + 3 (rho + p) sigma), where nu and mu are nu_0 + nu_1 T, with */ \
    /* T = 1 / (1 + k^2 / k_c^2), see gravity.py. */ \
    X(TRANSITION, 2, MODIFIED)                  /* 1 / k_c^2 */ \
    X(NU, 0, MODIFIED) X(NU_T, 0, MODIFIED)     /* nu_0, nu_1 */ \
    X(MU, 0, MODIFIED) X(MU_T, 0, MODIFIED)     /* mu_0, mu_1 */ \
    X(NU_PRIME, 0, MODIFIED) X(NU_PRIME_T, 0, MODIFIED) X(NU_PRIME_T2, 0, MODIFIED) /* nu' = nu_0' + (nu_1' + 2 nu_1 k_c'/k_c) T - 2 nu_1 k_c'/k_c T^2 */ \
    X(MATTER_RHO_PLUS_P, 0, MODIFIED)           /* g_x+ / aH^2 of everything but dark energy */ \
    X(TOTAL_RHO_PLUS_P, 0, MODIFIED)            /* the same with dark energy: 1 - (aH)' / aH */ \
    X(HORIZON, -2, MODIFIED) X(HORIZON_T, -2, MODIFIED) /* 3 nu_0 g_x+ and 3 nu_1 g_x+ of everything but dark energy */ \
    /* Interaction of cold dark matter with dark energy, see dark_sector.py */ \
    X(FLUX_CDM, -1, INTERACTION)                /* g_c / aH */ \
    X(DARK_DRAG, 0, INTERACTION)                /* rate at which cold dark matter loses its velocity relative to dark energy, relative to aH */ \
    X(DARK_PUSH, 1, INTERACTION)                /* the same divided by g_x+ of dark energy */ \
    X(DARK_EXCHANGE, 0, INTERACTION)            /* rate at which dark energy adds to cold dark matter, relative to aH, what is as dense everywhere */ \
    X(DARK_SUPPLY, -2, INTERACTION)             /* the same for what is as dense as cold dark matter, times g_c */ \
    /* Decays, see dark_sector.py: densities are relative to that of one massless neutrino, g_1. For each momentum bin of massive neutrinos: the fraction that did not decay, the change of the */ \
    /* response to the metric, and the emission of dark radiation, for its multipoles 0 to 2. */ \
    X(DENSITY_DR, 0, DECAY)                     /* g_1 / aH^2 */ \
    X(FLUX_DR, -1, DECAY)                       /* g_1 / aH */ \
    X(DARK_RADIATION, 0, DECAY)                 /* density of dark radiation */ \
    X(EMISSION_CDM, 0, DECAY)                   /* its increase from the decays of cold dark matter */ \
    X(SURVIVAL_1, 0, DECAY) X(SURVIVAL_2, 0, DECAY) X(SURVIVAL_3, 0, DECAY) \
    X(RESPONSE_NCDM_1, 0, DECAY) X(RESPONSE_NCDM_2, 0, DECAY) X(RESPONSE_NCDM_3, 0, DECAY) \
    X(EMISSION_1, 0, DECAY) X(EMISSION_2, 0, DECAY) X(EMISSION_3, 0, DECAY) \
    X(EMISSION_FLUX_1, 0, DECAY) X(EMISSION_FLUX_2, 0, DECAY) X(EMISSION_FLUX_3, 0, DECAY) \
    X(EMISSION_STRESS_1, 0, DECAY) X(EMISSION_STRESS_2, 0, DECAY) X(EMISSION_STRESS_3, 0, DECAY) \
    /* Scalar field phi, in units of the reduced Planck mass, of potential V, see scalar_field.py */ \
    X(FIELD_SPEED, 0, SCALAR_FIELD)             /* phi' / 2 */ \
    X(FIELD_FORCE, 0, SCALAR_FIELD)             /* a^2 dV/dphi / aH^2 / 2 */ \
    X(FIELD_FRICTION, 0, SCALAR_FIELD)          /* 2 + (aH)' / aH */ \
    X(FIELD_MASS, 0, SCALAR_FIELD)              /* a^2 d^2V/dphi^2 / aH^2 */

// Rates computed from others: name, option, numerator, offset, factor, denominator stand for numerator / (offset + factor * denominator). The numerator and the denominator can be ratios
// declared before.
#define EBAX_RATIOS(X) \
    X(AH, ALWAYS, UNIT, 0., 1., INVERSE_AH)                                         /* aH / k, as the powers of k are included, and its square */ \
    X(AH2, ALWAYS, UNIT, 0., 1., INVERSE_AH2) \
    X(DARK_RESPONSE, FLUID, UNIT, 1., DARK_SCALE2, INVERSE_AH2) \
    X(DARK_SUPPRESSION, FLUID, INVERSE_AH2, 1., 3., RHO_PLUS_P) \
    X(DARK_SUPPRESSION_CURVED, CURVATURE, CURVATURE_DENSITY, 1., 3., RHO_PLUS_P) \
    X(DARK_SUPPLY_FLUX, INTERACTION, DARK_SUPPLY, 1., 3., RHO_PLUS_P) \
    X(INVERSE_LAPLACIAN, CURVATURE, UNIT, 1., -3., CURVATURE_SQUARE)                /* k^2 / (k^2 - 3 K) */ \
    X(AH2_CURVED, CURVATURE, AH2, 1., -3., CURVATURE_SQUARE)                        /* aH^2 / (k^2 - 3 K) */ \
    X(CURVATURE_RATIO, CURVATURE, CURVATURE_SQUARE, 1., -3., CURVATURE_SQUARE)      /* K / (k^2 - 3 K) */ \
    X(QUADRUPOLE, CURVATURE, UNIT, 1., -0.75, CURVATURE_SQUARE)                     /* s_2 = sqrt(1 - 3 K / k^2) is 3 - 2 QUADRUPOLE up to order (K / k^2)^2 */ \
    X(SCATTERING_QUADRUPOLE, CURVATURE, SCATTERING, 1., -2.25, CURVATURE_SQUARE)    /* kappa_dot / aH / s_2 is a third of SCATTERING and two thirds of this */ \
    X(LARGE_SCALES, MODIFIED, UNIT, 1., 1., TRANSITION)                             /* T */ \
    X(HORIZON_TK, MODIFIED, HORIZON_T, 1., 1., TRANSITION) \
    X(INVERSE_HORIZON, MODIFIED, UNIT, 1., 1., HORIZON) \
    X(HORIZON_SHARE, MODIFIED, HORIZON_TK, 1., 1., HORIZON) \
    X(SUPPRESSION, MODIFIED, INVERSE_HORIZON, 1., 1., HORIZON_SHARE)                /* 1 / (1 + 3 nu g_x+ / k^2) */

enum Coefficient {
    UNIT = -1,  // stands for a coefficient equal to 1, which is not in the table
#define EBAX_COEFFICIENT(name, power, option) name,
    EBAX_COEFFICIENTS(EBAX_COEFFICIENT)
#undef EBAX_COEFFICIENT
    FIRST_RATIO, BEFORE_FIRST_RATIO = FIRST_RATIO - 1,
#define EBAX_RATIO(name, option, numerator, offset, factor, denominator) name,
    EBAX_RATIOS(EBAX_RATIO)
#undef EBAX_RATIO
    END_OF_RATES
};

constexpr double DARK_SCALE2 = 0.16;  // square of the scale below which dark energy is smooth, relative to the Hubble radius: c_Gamma^2

struct CoefficientInfo {
    const char *name;
    int power;
    unsigned option;
};

constexpr CoefficientInfo coefficient_info(int coefficient) {
    switch (coefficient) {
#define EBAX_COEFFICIENT(name, power, option) case name: return {#name, power, option};
        EBAX_COEFFICIENTS(EBAX_COEFFICIENT)
#undef EBAX_COEFFICIENT
#define EBAX_RATIO(name, option, numerator, offset, factor, denominator) case name: return {#name, 0, option};
        EBAX_RATIOS(EBAX_RATIO)
#undef EBAX_RATIO
        default: return {"", 0, ALWAYS};
    }
}

struct Ratio {
    int numerator, denominator;
    double offset, factor;
};

constexpr Ratio ratio_info(int coefficient) {
    switch (coefficient) {
#define EBAX_RATIO(name, option, numerator, offset, factor, denominator) case name: return {numerator, denominator, offset, factor};
        EBAX_RATIOS(EBAX_RATIO)
#undef EBAX_RATIO
        default: return {UNIT, UNIT, 1., 0.};
    }
}

// Hierarchies of neutrinos are followed up to one of these multipoles: LONG in general, SHORT well inside the horizon.
constexpr int LONG = 12, SHORT = 4;

// Damping of each multipole, in units of k v / aH for neutrinos of velocity v, that absorbs what flows to the last ones, as if the hierarchy was infinite. It is
// optimized for the response of multipoles 0 and 1 to the metric: at all frequencies for LONG, up to that of the oscillations of photons for SHORT. It holds
// for any mass, since the equations only depend on the distance that neutrinos travelled. See tools/neutrino_constants.py.
HOSTDEVICE constexpr double neutrino_damping(int lmax, int l) {
    constexpr double values[2][LONG + 1] = {{0., 0., 0.0838, 0.214, 0.6342}, {0., 0., 0., 0.0095, 0.018, 0.0189, 0.0231, 0.0368, 0.056, 0.0823, 0.1413, 0.2943, 0.7859}};
    return values[lmax == LONG][l];
}

// The same for photons, up to the multipole PHOTONS for temperature and PHOTONS_POLARIZATION for polarization, with the coupling of the last multipole to the previous
// one, in units of k / aH: optimized for the response in time of the multipoles 0 to 2, during decoupling. See tools/photon_cut.py.
constexpr int PHOTONS = 12, PHOTONS_POLARIZATION = 10;
HOSTDEVICE constexpr double photon_damping(int lmax, int l) {
    constexpr double values[2][PHOTONS + 1] = {{0., 0., 0., 0., 0., 0., 0., 0.0161, 0.0398, 0., 0.90385}, {0., 0., 0., 0., 0., 0., 0., 0.00461, 0.01362, 0.03198, 0.06277, 0., 1.04736}};
    return values[lmax == PHOTONS][l];
}
HOSTDEVICE constexpr double photon_coupling(int lmax) {return lmax == PHOTONS ? 1.11534 : 0.94689;}

// What is kept of the perturbations
enum Observable {
    OUT_DELTA_CDM,          // density contrasts in the synchronous gauge
    OUT_DELTA_B,
    OUT_THETA_CDM,          // theta / aH in the Newtonian gauge
    OUT_VELOCITY_B,         // theta / k in the Newtonian gauge
    OUT_MONOPOLE,           // Theta_0 + psi: temperature of photons in the Newtonian gauge, with the gravitational potential. 0 once radiation streams.
    OUT_POLARIZATION,       // F_2 + G_0 + G_2, eight times the source of polarization. 0 once radiation streams.
    OUT_WEYL,               // (phi + psi) / 2
    OUT_DELTA_RHO_NCDM      // density contrast of massive neutrinos, relative to their density without mass
};

// Cdm, baryons, photons, massless neutrinos, a cosmological constant, and what the options add
template <unsigned OPTIONS>
struct Content {
    static constexpr bool has(unsigned option) {return (OPTIONS & option) == option;}

    // Number of coefficients or ratios of this content among those before the given one
    static constexpr int count(int first, int last) {
        int size = 0;
        for (int coefficient = first; coefficient < last; coefficient++) size += has(coefficient_info(coefficient).option);
        return size;
    }
    static constexpr int NCOEFFICIENTS = count(0, FIRST_RATIO), NRATIOS = count(FIRST_RATIO, END_OF_RATES), NRATES = NCOEFFICIENTS + NRATIOS;

    // Position of a coefficient or a ratio among the rates of this content
    static constexpr int position(int coefficient) {
        if (coefficient == UNIT) return UNIT;
        if (!has(coefficient_info(coefficient).option)) throw "this content does not have this coefficient";
        return count(0, coefficient);
    }

    // Coefficient or ratio at a given position
    static constexpr int coefficient(int position) {
        for (int coefficient = 0; coefficient < END_OF_RATES; coefficient++) {
            if (has(coefficient_info(coefficient).option) && position-- == 0) return coefficient;
        }
        return UNIT;
    }

    // Ratio at a given index, with the positions of its numerator and denominator
    static constexpr Ratio ratio(int index) {
        const Ratio info = ratio_info(coefficient(NCOEFFICIENTS + index));
        return {position(info.numerator), position(info.denominator), info.offset, info.factor};
    }

    static constexpr int NBINS = has(MASSIVE_NEUTRINOS) ? 3 : 0;  // momentum bins of massive neutrinos
    static constexpr int NOUTPUTS = OUT_DELTA_RHO_NCDM + has(MASSIVE_NEUTRINOS);

    // The constants below are computed by tools/neutrino_constants.py.
    // Gauss quadrature over the momentum q, in units of the temperature, with the weight q^3 (-df0 / dq)
    static constexpr double node(int bin) {
        constexpr double nodes[3] = {2.347699234245889, 5.484347913520645, 10.68918236481694};
        return nodes[bin];
    }
    static constexpr double weight(int bin) {  // of each node in the density without mass
        constexpr double weights[3] = {0.2611777364366438, 0.649035525688767, 0.08978673787458921};
        return weights[bin];
    }
};

using Minimal = Content<ALWAYS>;
using Extended = Content<MASSIVE_NEUTRINOS | FLUID>;
using Curved = Content<MASSIVE_NEUTRINOS | FLUID | CURVATURE>;
using Horndeski = Content<MASSIVE_NEUTRINOS | HORNDESKI>;
using Modified = Content<MASSIVE_NEUTRINOS | MODIFIED>;
using Interacting = Content<MASSIVE_NEUTRINOS | FLUID | INTERACTION>;
using Decaying = Content<MASSIVE_NEUTRINOS | FLUID | DECAY>;
using Oscillating = Content<MASSIVE_NEUTRINOS | FLUID | SCALAR_FIELD>;

}  // namespace ebax
