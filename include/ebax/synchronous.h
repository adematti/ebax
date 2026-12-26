#pragma once
// Scalar perturbations in the synchronous gauge (Ma & Bertschinger 1995), for cdm, baryons, photons, massless and massive neutrinos, and dark energy.
//
// Each hierarchy of multipoles only couples to its neighbours, and hierarchies talk to each other through a few sums: H = dh / dln(a), E = deta / dln(a),
// the polarization source P = F_2 + G_0 + G_2 and the slip between baryons and photons.
//
// Variables: eta, delta_c, delta_b, theta_b / k, Gamma for dark energy, then photon temperature F_l, polarization G_l, massless neutrinos N_l and massive ones.
//
// Massive neutrinos follow a hierarchy for each momentum q, for -4 Psi_l / (dln(f0) / dln(q)), which obeys the equations of massless neutrinos for
// particles of velocity v = q / epsilon. Gravity involves X_0 and X_1, the density contrast and the dipole relative to the density that they would have without mass.
// As long as they are relativistic, they are the same as massless neutrinos.
//
// Dark energy follows Fang, Hu & Lewis 2008, with Gamma, without its contribution f_zeta: this has no singularity where its equation of state crosses -1.
#include "solver.h"

namespace ebax {

enum State {ETA, CDM, BARYON, VELOCITY, DARK};

// Hierarchies are cut at the given multipoles: as in Ma & Bertschinger, eq. 51, for photons, and with neutrino_damping for neutrinos, for LONG or SHORT.
// LPHOTON = LMASSLESS = -1 stands for radiation streaming: photons and massless neutrinos oscillate too fast to matter, and only their mean velocity, -h' / 2, is kept.
// LMASSIVE = -1 stands for massive neutrinos that are still relativistic, which follow massless ones.
template <typename RealType, class ContentType, int LPHOTON, int LPOLARIZATION, int LMASSLESS, int LMASSIVE>
struct Synchronous {
    using Real = RealType;
    using Content = ContentType;
    static constexpr bool STREAMING = LPHOTON < 0, DARK_ENERGY = Content::DARK_ENERGY;
    static constexpr bool MASSIVE_NEUTRINOS = Content::NBINS > 0, RELATIVISTIC = MASSIVE_NEUTRINOS && LMASSIVE < 0;
    static constexpr bool INSIDE_HORIZON = LMASSLESS < LONG;  // well inside
    static constexpr bool PHOTONS_TIGHTLY_COUPLED = LPHOTON == 4;

    static constexpr int NCORE = DARK_ENERGY ? 5 : 4;
    static constexpr int PHOTON = NCORE, POLARIZATION = PHOTON + LPHOTON + 1, NEUTRINO = POLARIZATION + LPOLARIZATION + 1, MASSIVE = NEUTRINO + LMASSLESS + 1;
    static constexpr int BIN_SIZE = LMASSIVE + 1, SIZE = MASSIVE + Content::NBINS * BIN_SIZE;

    // Sums. The ones after X_0 and X_1 are for dark energy: contributions of the other species to H / 2 and E, comoving density contrast, source of Gamma without
    // and with its suppression, contribution of dark energy to E.
    static constexpr int X0 = SIZE, X1 = X0 + 1;
    static constexpr int CONTRAST = SIZE + (MASSIVE_NEUTRINOS ? 2 : 0), FLUX = CONTRAST + 1, COMOVING = CONTRAST + 2, SOURCE = CONTRAST + 3, RESPONSE = CONTRAST + 4;
    static constexpr int FLUX_DARK = CONTRAST + 5;
    static constexpr int H = CONTRAST + (DARK_ENERGY ? 6 : 0), E = H + 1, P = H + 2, SLIP = H + 3;
    static constexpr int NEXTENDED = STREAMING ? P : SLIP + 1, NSUMS = NEXTENDED - SIZE;

    static constexpr int NOBSERVED = Content::NOBSERVED, NOUTPUTS = 2 * NOBSERVED;

    // First multipole of a momentum of massive neutrinos
    HOSTDEVICE static constexpr int momentum(int bin) {return RELATIVISTIC ? NEUTRINO : MASSIVE + bin * BIN_SIZE;}

    static constexpr void sums(TermList &term) {
        if constexpr (MASSIVE_NEUTRINOS) {
            for (int bin = 0; bin < Content::NBINS; bin++) {
                term(X0, Content::INVERSE_SPEED + bin, Content::weight(bin), momentum(bin));
                term(X1, UNIT, Content::weight(bin), momentum(bin) + 1);
            }
        }
        const int contrast = DARK_ENERGY ? CONTRAST : H, flux = DARK_ENERGY ? FLUX : E;
        const double factor = DARK_ENERGY ? 1. : 2.;
        term(contrast, DENSITY_CDM, factor, CDM);
        term(contrast, DENSITY_BARYON, factor, BARYON);
        term(flux, FLUX_BARYON, 1., VELOCITY);
        if (!STREAMING) {
            term(contrast, DENSITY_PHOTON, factor, PHOTON);
            term(contrast, DENSITY_NEUTRINO, factor, NEUTRINO);
            term(flux, FLUX_PHOTON, 1., PHOTON + 1);
            term(flux, FLUX_NEUTRINO, 1., NEUTRINO + 1);
        }
        if (MASSIVE_NEUTRINOS) {
            term(contrast, DENSITY_MASSIVE, factor, X0);
            term(flux, FLUX_MASSIVE, 1., X1);
        }
        if constexpr (DARK_ENERGY) {
            term(COMOVING, INVERSE_RATE2, 1., ETA);
            term(COMOVING, INVERSE_RATE2, -1., DARK);
            term(COMOVING, UNIT, 1., CONTRAST);
            term(COMOVING, UNIT, 3., FLUX);
            term(SOURCE, INERTIA_RATIO, 1., FLUX);
            term(SOURCE, INERTIA_DARK, 1., COMOVING);
            term(RESPONSE, Content::DARK_RESPONSE, 1., SOURCE);
            term(FLUX_DARK, INERTIA_RATIO, 1., FLUX);
            term(FLUX_DARK, Content::DARK_SUPPRESSION, -Content::DARK_SCALE2, RESPONSE);
            term(FLUX_DARK, Content::DARK_SUPPRESSION, -Content::DARK_SCALE2, DARK);
            term(H, INVERSE_RATE2, -2., DARK);
            term(H, UNIT, 2., CONTRAST);
            term(H, UNIT, -6., FLUX_DARK);
            term(E, UNIT, 1., FLUX);
            term(E, UNIT, 1., FLUX_DARK);
        }
        term(H, INVERSE_RATE2, 2., ETA);
        if (STREAMING) term(E, RADIATION, -2. / 3., H);
        else {
            term(P, UNIT, 1., PHOTON + 2);
            term(P, UNIT, 1., POLARIZATION);
            term(P, UNIT, 1., POLARIZATION + 2);
            term(SLIP, UNIT, 1., VELOCITY);
            term(SLIP, UNIT, -0.75, PHOTON + 1);
        }
    }

    // Free streaming of the multipoles 0 to lmax that start at the variable first, for particles of velocity v: the column is v / aH. The cut is added elsewhere.
    static constexpr void hierarchy(TermList &term, int first, int lmax, int column) {
        for (int l = 0; l < lmax; l++) {
            term(first + l, column, -(l + 1.) / (2. * l + 1.), first + l + 1);
            term(first + l + 1, column, (l + 1.) / (2. * l + 3.), first + l);
        }
    }

    // The same for photons or their polarization, cut as in Ma & Bertschinger
    static constexpr void photon_hierarchy(TermList &term, int first, int lmax) {
        hierarchy(term, first, lmax, INVERSE_RATE);
        term(first + lmax, INVERSE_RATE, (lmax + 1.) / (2. * lmax + 1.), first + lmax - 1);
        term(first + lmax, INVERSE_TAU, -(lmax + 1.), first + lmax);
    }

    // Effect of the metric on the multipoles that start at the variable first
    static constexpr void metric(TermList &term, int first) {
        term(first, UNIT, -2. / 3., H);
        term(first + 2, UNIT, 4. / 15., H);
        term(first + 2, UNIT, 8. / 5., E);
    }

    static constexpr void neutrino_hierarchy(TermList &term, int first, int lmax, int column) {
        hierarchy(term, first, lmax, column);
        metric(term, first);
        for (int l = 2; l <= lmax; l++) {
            if (neutrino_damping(lmax, l) > 0.) term(first + l, column, -neutrino_damping(lmax, l), first + l);
        }
    }

    static constexpr void equations(TermList &term) {
        term(ETA, UNIT, 1., E);
        term(CDM, UNIT, -0.5, H);
        term(BARYON, UNIT, -0.5, H);
        term(BARYON, INVERSE_RATE, -1., VELOCITY);
        term(VELOCITY, UNIT, -1., VELOCITY);
        term(VELOCITY, SOUND_SPEED2, 1., BARYON);
        if (STREAMING) {
            term(VELOCITY, DRAG, -1., VELOCITY);
            term(VELOCITY, DRAG_CONFORMAL, -0.5, H);
        }
        else {
            term(VELOCITY, DRAG, -1., SLIP);
            photon_hierarchy(term, PHOTON, LPHOTON);
            metric(term, PHOTON);
            term(PHOTON + 1, SCATTERING, 4. / 3., SLIP);
            for (int l = 2; l <= LPHOTON; l++) term(PHOTON + l, SCATTERING, -1., PHOTON + l);
            term(PHOTON + 2, SCATTERING, 0.1, P);
            photon_hierarchy(term, POLARIZATION, LPOLARIZATION);
            for (int l = 0; l <= LPOLARIZATION; l++) term(POLARIZATION + l, SCATTERING, -1., POLARIZATION + l);
            term(POLARIZATION, SCATTERING, 0.5, P);
            term(POLARIZATION + 2, SCATTERING, 0.1, P);
            neutrino_hierarchy(term, NEUTRINO, LMASSLESS, INVERSE_RATE);
        }
        if constexpr (DARK_ENERGY) {
            term(DARK, UNIT, 1., RESPONSE);
            term(DARK, UNIT, -1., DARK);
            term(DARK, INVERSE_RATE2, -Content::DARK_SCALE2, DARK);
        }
        if constexpr (!RELATIVISTIC) {
            for (int bin = 0; bin < Content::NBINS; bin++) neutrino_hierarchy(term, momentum(bin), LMASSIVE, STREAMING_SPEED + bin);
        }
    }

    // What is kept of the state: density contrasts of cdm and baryons, eta, X_0, then their derivatives with respect to ln(a)
    static constexpr void outputs(TermList &term) {
        term(0, UNIT, 1., CDM);
        term(1, UNIT, 1., BARYON);
        term(2, UNIT, 1., ETA);
        term(NOBSERVED, UNIT, -0.5, H);
        term(NOBSERVED + 1, UNIT, -0.5, H);
        term(NOBSERVED + 1, INVERSE_RATE, -1., VELOCITY);
        term(NOBSERVED + 2, UNIT, 1., E);
        if constexpr (MASSIVE_NEUTRINOS) {
            term(3, UNIT, 1., X0);
            // conservation of energy
            const int target = NOBSERVED + 3;
            term(target, UNIT, 1., X0);
            for (int bin = 0; bin < Content::NBINS; bin++) term(target, Content::SPEED + bin, -Content::weight(bin), momentum(bin));
            term(target, INVERSE_RATE, -1., X1);
            term(target, ENTHALPY, -1., H);
        }
    }
};

}  // namespace ebax
