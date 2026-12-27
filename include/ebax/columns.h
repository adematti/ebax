#pragma once
// What the universe contains, and the functions of ln(a) that enter the coefficients of the perturbation equations.
#include "common.h"

namespace ebax {

// aH is the conformal Hubble rate in 1/Mpc, tau the conformal time, and g_x = 4 pi G a^2 rho_x in 1/Mpc^2.
enum Column {
    UNIT = -1,           // stands for a column equal to 1, which is not in the table
    INVERSE_RATE,        // 1 / aH
    INVERSE_RATE2,       // 1 / aH^2
    SCATTERING,          // kappa' / aH
    INVERSE_TAU,         // 1 / (aH tau)
    SOUND_SPEED2,        // c_b^2 / aH
    DENSITY_CDM,         // g_c / aH^2
    DENSITY_BARYON,
    DENSITY_PHOTON,
    DENSITY_NEUTRINO,    // massless
    FLUX_BARYON,         // g_b / aH
    FLUX_PHOTON,
    FLUX_NEUTRINO,
    DRAG,                // R kappa' / aH, R = 4 rho_g / (3 rho_b)
    RADIATION,           // g_g + g_nu, massless
    DRAG_CONFORMAL,      // R kappa'
    MINIMAL_NCOLUMNS,
    // Massive neutrinos. g_m is what 4 pi G a^2 rho would be without mass, R and P their density and pressure relative to this density without mass.
    DENSITY_MASSIVE = MINIMAL_NCOLUMNS,  // g_m / aH^2
    FLUX_MASSIVE,        // g_m / aH
    ENTHALPY,            // (R + P) / 2
    // Dark energy. g_x+ = 4 pi G a^2 (rho_x + p_x)
    INERTIA,             // g_x+ of everything but dark energy
    INERTIA_DARK,        // g_x+ of dark energy
    INERTIA_RATIO,       // their ratio, that of dark energy above
    // Momentum bins of massive neutrinos, of velocity v
    STREAMING_SPEED,     // v / aH in the first bin, then the others
};

// The equations depend on the wavenumber k only through products of a column and a power of k, called rates.
HOSTDEVICE constexpr int wavenumber_power(int column) {
    switch (column) {
        case INVERSE_RATE: case SOUND_SPEED2: return 1;
        case INVERSE_RATE2: return 2;
        case FLUX_BARYON: case FLUX_PHOTON: case FLUX_NEUTRINO: case FLUX_MASSIVE: case DRAG_CONFORMAL: return -1;
        case RADIATION: case INERTIA: case INERTIA_DARK: return -2;
        default: return 0;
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

// A rate computed from others: rate[numerator] / (offset + factor * rate[denominator])
struct Ratio {
    int numerator, denominator;
    double offset, factor;
};

// What is kept of the perturbations
enum Observable {
    CDM_CONTRAST,     // density contrasts in the synchronous gauge
    BARYON_CONTRAST,
    CDM_VELOCITY,     // theta / aH in the Newtonian gauge
    BARYON_VELOCITY,  // theta / k in the Newtonian gauge
    MONOPOLE,         // Theta_0 + psi: temperature of photons in the Newtonian gauge, with the gravitational potential. 0 once radiation streams.
    POLARIZATION,     // F_2 + G_0 + G_2, eight times the source of polarization. 0 once radiation streams.
    WEYL,             // (phi + psi) / 2
    MASSIVE_CONTRAST  // density contrast of massive neutrinos, relative to their density without mass
};

// Cdm, baryons, photons, massless neutrinos and a cosmological constant
struct Minimal {
    static constexpr int NBINS = 0;
    static constexpr bool DARK_ENERGY = false;
    static constexpr int NCOLUMNS = MINIMAL_NCOLUMNS, NRATIOS = 2, NRATES = NCOLUMNS + NRATIOS;
    static constexpr int RATE = NCOLUMNS, RATE2 = NCOLUMNS + 1;  // aH / k and its square
    static constexpr int NOUTPUTS = MASSIVE_CONTRAST;

    HOSTDEVICE static constexpr int power(int column) {return wavenumber_power(column);}
    HOSTDEVICE static constexpr Ratio ratio(int index) {return {UNIT, index == 0 ? INVERSE_RATE : INVERSE_RATE2, 0., 1.};}
};

// The same with massive neutrinos, and dark energy that follows the parameterized post-Friedmann prescription (Fang, Hu & Lewis 2008)
struct Extended {
    static constexpr int NBINS = 3;  // momentum bins of massive neutrinos
    static constexpr bool DARK_ENERGY = true;
    static constexpr int SPEED = STREAMING_SPEED + NBINS, INVERSE_SPEED = SPEED + NBINS;  // v and 1 / v in the first bin, then the others
    static constexpr int NCOLUMNS = INVERSE_SPEED + NBINS, NRATIOS = 4, NRATES = NCOLUMNS + NRATIOS;
    static constexpr int RATE = NCOLUMNS, RATE2 = NCOLUMNS + 1, DARK_RESPONSE = NCOLUMNS + 2, DARK_SUPPRESSION = NCOLUMNS + 3;
    static constexpr int NOUTPUTS = MASSIVE_CONTRAST + 1;
    static constexpr double DARK_SCALE2 = 0.16;  // square of the scale below which dark energy is smooth, relative to the Hubble radius: c_Gamma^2

    HOSTDEVICE static constexpr int power(int column) {return column >= STREAMING_SPEED && column < SPEED ? 1 : wavenumber_power(column);}
    HOSTDEVICE static constexpr Ratio ratio(int index) {
        if (index < 2) return Minimal::ratio(index);
        return index == 2 ? Ratio{UNIT, INVERSE_RATE2, 1., DARK_SCALE2} : Ratio{INVERSE_RATE2, INERTIA, 1., 3.};
    }

    // The constants below are computed by tools/neutrino_constants.py.
    // Gauss quadrature over the momentum q, in units of the temperature, with the weight q^3 (-df0 / dq)
    static constexpr double node(int bin) {
        constexpr double nodes[NBINS] = {2.347699234245889, 5.484347913520645, 10.68918236481694};
        return nodes[bin];
    }
    static constexpr double weight(int bin) {  // of each node in the density without mass
        constexpr double weights[NBINS] = {0.2611777364366438, 0.649035525688767, 0.08978673787458921};
        return weights[bin];
    }
};

}  // namespace ebax
