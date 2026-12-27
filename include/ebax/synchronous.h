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

// Hierarchies are cut at the given multipoles, with neutrino_damping for neutrinos, for LONG or SHORT, and with photon_damping and photon_coupling for photons. When photons
// are tightly coupled, they are cut as in Ma & Bertschinger, eq. 51.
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

    // What is kept, then what it is computed from: the stress of massive neutrinos and k^2 / aH^2 times the Weyl potential
    static constexpr int OUTPUT = NEXTENDED, NOUTPUTS = Content::NOUTPUTS, STRESS = OUTPUT + NOUTPUTS, SCALED_WEYL = STRESS + 1, NOBSERVED = SCALED_WEYL + 1;

    // First multipole of a momentum of massive neutrinos
    HOSTDEVICE static constexpr int momentum(int bin) {return RELATIVISTIC ? NEUTRINO : MASSIVE + bin * BIN_SIZE;}

    // Density and flux of all species but dark energy, times the given factors
    static constexpr void gravity(TermList &term, int contrast, double contrast_factor, int flux, double flux_factor) {
        term(contrast, DENSITY_CDM, contrast_factor, CDM);
        term(contrast, DENSITY_BARYON, contrast_factor, BARYON);
        term(flux, FLUX_BARYON, flux_factor, VELOCITY);
        if (!STREAMING) {
            term(contrast, DENSITY_PHOTON, contrast_factor, PHOTON);
            term(contrast, DENSITY_NEUTRINO, contrast_factor, NEUTRINO);
            term(flux, FLUX_PHOTON, flux_factor, PHOTON + 1);
            term(flux, FLUX_NEUTRINO, flux_factor, NEUTRINO + 1);
        }
        if (MASSIVE_NEUTRINOS) {
            term(contrast, DENSITY_MASSIVE, contrast_factor, X0);
            term(flux, FLUX_MASSIVE, flux_factor, X1);
        }
    }

    static constexpr void sums(TermList &term) {
        if constexpr (MASSIVE_NEUTRINOS) {
            for (int bin = 0; bin < Content::NBINS; bin++) {
                term(X0, Content::INVERSE_SPEED + bin, Content::weight(bin), momentum(bin));
                term(X1, UNIT, Content::weight(bin), momentum(bin) + 1);
            }
        }
        if (DARK_ENERGY) gravity(term, CONTRAST, 1., FLUX, 1.);
        else gravity(term, H, 2., E, 1.);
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

    // The same for photons or their polarization, with the cut
    static constexpr void photon_hierarchy(TermList &term, int first, int lmax) {
        hierarchy(term, first, lmax, INVERSE_RATE);
        if (PHOTONS_TIGHTLY_COUPLED) {
            term(first + lmax, INVERSE_RATE, (lmax + 1.) / (2. * lmax + 1.), first + lmax - 1);
            term(first + lmax, INVERSE_TAU, -(lmax + 1.), first + lmax);
        }
        else {
            term(first + lmax, INVERSE_RATE, photon_coupling(lmax) - lmax / (2. * lmax + 1.), first + lmax - 1);
            for (int l = 3; l <= lmax; l++) {
                if (photon_damping(lmax, l) > 0.) term(first + l, INVERSE_RATE, -photon_damping(lmax, l), first + l);
            }
        }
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

    static constexpr void outputs(TermList &term) {
        term(OUTPUT + CDM_CONTRAST, UNIT, 1., CDM);
        term(OUTPUT + BARYON_CONTRAST, UNIT, 1., BARYON);
        term(OUTPUT + CDM_VELOCITY, UNIT, 0.5, H);
        term(OUTPUT + CDM_VELOCITY, UNIT, 3., E);
        term(OUTPUT + BARYON_VELOCITY, UNIT, 1., VELOCITY);
        term(OUTPUT + BARYON_VELOCITY, Content::RATE, 1., OUTPUT + CDM_VELOCITY);
        // Weyl potential: minus the comoving density contrast and the stress of all species
        if constexpr (DARK_ENERGY) {
            term(SCALED_WEYL, UNIT, -1., CONTRAST);
            term(SCALED_WEYL, UNIT, -3., FLUX);
            term(SCALED_WEYL, INVERSE_RATE2, 1., DARK);
        }
        else gravity(term, SCALED_WEYL, -1., SCALED_WEYL, -3.);
        if constexpr (MASSIVE_NEUTRINOS) {
            for (int bin = 0; bin < Content::NBINS; bin++) term(STRESS, Content::SPEED + bin, Content::weight(bin), momentum(bin) + 2);
            term(SCALED_WEYL, DENSITY_MASSIVE, -1., STRESS);
            term(OUTPUT + MASSIVE_CONTRAST, UNIT, 1., X0);
        }
        if (!STREAMING) {
            term(SCALED_WEYL, DENSITY_PHOTON, -1., PHOTON + 2);
            term(SCALED_WEYL, DENSITY_NEUTRINO, -1., NEUTRINO + 2);
        }
        term(OUTPUT + WEYL, Content::RATE2, 1., SCALED_WEYL);
        if (!STREAMING) {
            term(OUTPUT + MONOPOLE, UNIT, 0.25, PHOTON);
            term(OUTPUT + MONOPOLE, UNIT, -1., ETA);
            term(OUTPUT + MONOPOLE, UNIT, 2., OUTPUT + WEYL);
            term(OUTPUT + ebax::POLARIZATION, UNIT, 1., P);
        }
    }
};

}  // namespace ebax
