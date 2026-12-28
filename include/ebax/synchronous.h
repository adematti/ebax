#pragma once
// Scalar perturbations in the synchronous gauge (Ma & Bertschinger 1995), for cdm, baryons, photons, massless and massive neutrinos, and the options of columns.h.
//
// Each hierarchy of multipoles only couples to its neighbours, and hierarchies talk to each other through a few sums: H = h' and E = eta', where primes are derivatives with
// respect to ln(a), the polarization source P = F_2 + G_0 + G_2 and the slip between baryons and photons.
//
// Variables: eta, delta_c, delta_b, theta_b / k, those of the options, then photon temperature F_l, polarization G_l, massless neutrinos N_l, massive ones and dark radiation.
//
// Massive neutrinos follow a hierarchy for each momentum q, for -4 Psi_l / (dln(f0) / dln(q)), which obeys the equations of massless neutrinos for
// particles of velocity v = q / epsilon. Gravity involves X_0 and X_1, the density contrast and the dipole relative to the density that they would have without mass.
// As long as they are relativistic, they are the same as massless neutrinos.
//
// Dark energy as a fluid follows Fang, Hu & Lewis 2008, with Gamma, without its contribution f_zeta: this has no singularity where its equation of state crosses -1.
//
// Curvature: multipoles F_l are multiplied by s_2 ... s_l, with s_l^2 = 1 - K (l^2 - 1) / k^2 (Pitrou, Tram & Lesgourgues 2013), and P by s_2. Only s_l^2 then enters the hierarchies.
//
// Horndeski gravity (Zumalacarregui et al. 2017, appendix A): the variables are aH V_X and dV_X / dtau, where V_X = - delta phi / (dphi / dtau).
//
// Scalar field: the variables are the perturbation of the field and its derivative.
//
// The gauge follows test particles that only feel gravity. It is also that of cold dark matter, unless it interacts with dark energy: its velocity is then a variable.
#include "solver.h"

namespace ebax {

enum State {ETA, CDM, BARYON, VELOCITY};  // then the variables of the options, see Synchronous

// Hierarchies are cut at the given multipoles, with neutrino_damping for neutrinos, for LONG or SHORT, and with photon_damping and photon_coupling for photons. When photons
// are tightly coupled, they are cut as in Ma & Bertschinger, eq. 51.
// LPHOTON = LMASSLESS = -1 stands for radiation streaming: photons and massless neutrinos oscillate too fast to matter, and only their mean velocity, -h' / 2, is kept.
// LMASSIVE = -1 stands for massive neutrinos that are still relativistic, which follow massless ones.
template <typename RealType, class ContentType, int LPHOTON, int LPOLARIZATION, int LMASSLESS, int LMASSIVE>
struct Synchronous {
    using Real = RealType;
    using Content = ContentType;
    static constexpr bool has(unsigned option) {return Content::has(option);}
    static constexpr bool STREAMING = LPHOTON < 0;
    static constexpr bool RELATIVISTIC = has(MASSIVE_NEUTRINOS) && LMASSIVE < 0;
    static constexpr bool INSIDE_HORIZON = LMASSLESS < LONG;  // well inside
    static constexpr bool PHOTONS_TIGHTLY_COUPLED = LPHOTON == 4;

    // Gamma for dark energy, the variables of a scalar field, theta_c / k
    static constexpr int DARK = VELOCITY + 1, FIELD = DARK + has(FLUID), FIELD_RATE = FIELD + 1, VELOCITY_CDM = FIELD + 2 * (has(HORNDESKI) || has(SCALAR_FIELD));
    static constexpr int NCORE = VELOCITY_CDM + has(INTERACTION);
    static constexpr int PHOTON = NCORE, POLARIZATION = PHOTON + LPHOTON + 1, NEUTRINO = POLARIZATION + LPOLARIZATION + 1, MASSIVE = NEUTRINO + LMASSLESS + 1;
    static constexpr int BIN_SIZE = LMASSIVE + 1, DARK_NEUTRINO = MASSIVE + Content::NBINS * BIN_SIZE;  // the last is dark radiation
    static constexpr int LDARK = !has(DECAY) ? -1 : (STREAMING ? LMASSIVE : LMASSLESS), SIZE = DARK_NEUTRINO + LDARK + 1;

    // Sums: X_0, X_1, then those of each theory of gravity
    static constexpr int X0 = SIZE, X1 = X0 + 1;
    // Contributions of the species to H / 2 and E: all but dark energy and the scalar field of Horndeski gravity
    static constexpr bool SEPARATE = has(FLUID) || has(HORNDESKI) || has(MODIFIED);  // whether they are sums, or directly added to H and E
    static constexpr int CONTRAST = SIZE + (has(MASSIVE_NEUTRINOS) ? 2 : 0), FLUX = CONTRAST + 1, FIRST = FLUX + 1;
    // Dark energy: comoving density contrast, source of Gamma without and with its suppression, contribution of dark energy to E
    static constexpr int COMOVING = FIRST, SOURCE = FIRST + 1, RESPONSE = FIRST + 2, FLUX_DARK = FIRST + 3;
    // Horndeski gravity: pressure of massive neutrinos, then that of all species
    static constexpr int PRESSURE_MASSIVE = FIRST, PRESSURE = FIRST + 1;
    // Modified strengths of gravity, see sums_modified
    static constexpr int STANDARD = FIRST, STRESS_MASSIVE = FIRST + 1, REST = FIRST + 2, REST_STRESS = FIRST + 3, REST_T = FIRST + 4, SHEAR = FIRST + 5, CHANGE = FIRST + 6;
    static constexpr int GROWTH_T2 = FIRST + 7, GROWTH_T = FIRST + 8, GROWTH = FIRST + 9, SCALED_E = FIRST + 10;
    static constexpr int H = SEPARATE ? FIRST + (has(FLUID) ? 4 : (has(HORNDESKI) ? 2 : 11)) : CONTRAST, E = H + 1, P = H + 2, SLIP = H + 3;
    static constexpr int NEXTENDED = STREAMING ? P : SLIP + 1, NSUMS = NEXTENDED - SIZE;

    // What is kept, then what it is computed from: the stress of massive neutrinos, that of all species, and k^2 / aH^2 times the Weyl potential
    static constexpr int OUTPUT = NEXTENDED, NOUTPUTS = Content::NOUTPUTS, STRESS_BINS = OUTPUT + NOUTPUTS, STRESS = STRESS_BINS + 1, SCALED_WEYL = STRESS_BINS + 2;
    static constexpr int NOBSERVED = SCALED_WEYL + 1;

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
        if constexpr (has(MASSIVE_NEUTRINOS)) {
            term(contrast, DENSITY_MASSIVE, contrast_factor, X0);
            term(flux, FLUX_MASSIVE, flux_factor, X1);
        }
        if constexpr (has(INTERACTION)) term(flux, FLUX_CDM, flux_factor, VELOCITY_CDM);
        if constexpr (has(DECAY)) {
            term(contrast, DENSITY_DARK_RADIATION, contrast_factor, DARK_NEUTRINO);
            term(flux, FLUX_DARK_RADIATION, flux_factor, DARK_NEUTRINO + 1);
        }
        if constexpr (has(SCALAR_FIELD)) {
            term(contrast, FIELD_SPEED, contrast_factor, FIELD_RATE);
            term(contrast, FIELD_FORCE, contrast_factor, FIELD);
            term(flux, FIELD_SPEED, flux_factor, FIELD);
        }
    }

    // Multipole l of massive neutrinos, relative to their density without mass, times a function of their velocity: SPEED for l = 2 and for three times the pressure
    static constexpr void average_massive(TermList &term, int target, int column, int l) {
        for (int bin = 0; bin < Content::NBINS; bin++) term(target, column == UNIT ? UNIT : column + bin, Content::weight(bin), momentum(bin) + l);
    }

    // 6 pi G a^2 (rho + p) sigma / aH^2 of all species, times factor
    static constexpr void stress(TermList &term, int target, double factor, int stress_massive) {
        if constexpr (has(MASSIVE_NEUTRINOS)) term(target, DENSITY_MASSIVE, factor, stress_massive);
        if constexpr (has(DECAY)) term(target, DENSITY_DARK_RADIATION, factor, DARK_NEUTRINO + 2);
        if (!STREAMING) {
            term(target, DENSITY_PHOTON, factor, PHOTON + 2);
            term(target, DENSITY_NEUTRINO, factor, NEUTRINO + 2);
        }
    }

    // General relativity, with a fluid as dark energy. Its density contrast comes from Gamma and from its flux.
    static constexpr void sums_fluid(TermList &term) {
        constexpr int INVERSE_LAPLACE = has(CURVATURE) ? int(INVERSE_LAPLACIAN) : UNIT;
        term(COMOVING, INVERSE_RATE2, 1., ETA);
        term(COMOVING, INVERSE_RATE2, -1., DARK);
        term(COMOVING, INVERSE_LAPLACE, 1., CONTRAST);
        term(COMOVING, INVERSE_LAPLACE, 3., FLUX);
        term(SOURCE, INERTIA_RATIO, 1., FLUX);
        term(SOURCE, INERTIA_DARK, 1., COMOVING);
        term(RESPONSE, DARK_RESPONSE, 1., SOURCE);
        term(FLUX_DARK, INERTIA_RATIO, 1., FLUX);
        term(FLUX_DARK, DARK_SUPPRESSION, -DARK_SCALE2, RESPONSE);
        term(FLUX_DARK, DARK_SUPPRESSION, -DARK_SCALE2, DARK);
        if constexpr (has(CURVATURE)) {
            term(FLUX_DARK, DARK_SUPPRESSION_CURVED, 3. * DARK_SCALE2, RESPONSE);
            term(FLUX_DARK, DARK_SUPPRESSION_CURVED, 3. * DARK_SCALE2, DARK);
            term(H, CURVATURE_DENSITY, 6., DARK);
            term(H, CURVATURE_DENSITY, -6., ETA);
        }
        term(H, INVERSE_RATE2, 2., ETA);
        term(H, INVERSE_RATE2, -2., DARK);
        term(H, UNIT, 2., CONTRAST);
        term(H, UNIT, -6., FLUX_DARK);
        term(E, INVERSE_LAPLACE, 1., FLUX);
        term(E, INVERSE_LAPLACE, 1., FLUX_DARK);
        if constexpr (has(INTERACTION)) {  // dark energy flows to where it gives more energy, and stays smooth: this is not part of FLUX_DARK
            term(H, DARK_SUPPLY_FLUX, 6., CDM);
            term(E, DARK_SUPPLY_FLUX, -1., CDM);
        }
        if constexpr (has(CURVATURE)) term(E, CURVATURE_RATIO, 0.5, H);
        if (STREAMING) term(E, RADIATION, -2. / 3., H);
    }

    // Horndeski gravity
    static constexpr void sums_horndeski(TermList &term) {
        average_massive(term, PRESSURE_MASSIVE, SPEED, 0);
        term(PRESSURE, DENSITY_MASSIVE, 1. / 3., PRESSURE_MASSIVE);
        if (!STREAMING) {
            term(PRESSURE, DENSITY_PHOTON, 1. / 3., PHOTON);
            term(PRESSURE, DENSITY_NEUTRINO, 1. / 3., NEUTRINO);
        }
        term(H, H_CONTRAST, 1., CONTRAST);
        term(H, H_CURVATURE, 1., ETA);
        term(H, H_FIELD_RATE, 1., FIELD_RATE);
        term(H, H_FIELD, 1., FIELD);
        term(H, H_FIELD_GRADIENT, 1., FIELD);
        if (STREAMING) term(FLUX, RADIATION, -2. / 3., H);
        term(E, INVERSE_MASS, 1., FLUX);
        term(E, E_FIELD_RATE, 1., FIELD_RATE);
        term(E, E_FIELD, 1., FIELD);
    }

    // Modified strengths of gravity. nu gives Phi, hence (H / 2 + 3 E) = k^2 (eta - Phi) / aH^2. The other equation, E = (Phi + aH alpha)', follows from the conservation of the energy and
    // momentum of matter, which gives Phi', and from Psi. Dark energy has no perturbation. In general relativity, with a cosmological constant, these are the usual equations.
    static constexpr void sums_modified(TermList &term) {
        term(STANDARD, INVERSE_RATE2, 1., ETA);
        term(STANDARD, UNIT, 1., CONTRAST);
        if (STREAMING) term(FLUX, RADIATION, -4. / 3., STANDARD);  // for the contribution of radiation, H is that of general relativity
        average_massive(term, STRESS_MASSIVE, SPEED, 2);
        term(REST, UNIT, 1., CONTRAST);
        term(REST, UNIT, 3., FLUX);
        term(REST_STRESS, UNIT, 1., REST);
        stress(term, REST_STRESS, 2., STRESS_MASSIVE);
        term(REST_T, CURVATURE_STRENGTH_T, 1., REST);
        term(SHEAR, INVERSE_RATE2, 1., ETA);
        term(SHEAR, CURVATURE_STRENGTH, 1., REST);
        term(SHEAR, LARGE_SCALES, 1., REST_T);
        term(CHANGE, INVERSE_RATE2, 1., FLUX);
        term(CHANGE, TOTAL_INERTIA, 3., FLUX);
        term(CHANGE, UNIT, 1., REST_STRESS);
        term(CHANGE, MATTER_INERTIA, 1., SHEAR);
        term(GROWTH_T2, STRENGTH_GROWTH_T2, -1., REST);
        term(GROWTH_T, CURVATURE_STRENGTH_T, 1., CHANGE);
        term(GROWTH_T, FORCE_STRENGTH_T, -1., REST_STRESS);
        term(GROWTH_T, STRENGTH_GROWTH_T, -1., REST);
        term(GROWTH_T, LARGE_SCALES, 1., GROWTH_T2);
        term(GROWTH, CURVATURE_STRENGTH, 1., CHANGE);
        term(GROWTH, FORCE_STRENGTH, -1., REST_STRESS);
        term(GROWTH, STRENGTH_GROWTH, -1., REST);
        term(GROWTH, TOTAL_INERTIA, -1., SHEAR);
        term(GROWTH, LARGE_SCALES, 1., GROWTH_T);
        term(SCALED_E, RATE2, 1., GROWTH);
        term(E, UNSCREENED, 1., SCALED_E);
        term(H, UNIT, 2., SHEAR);
        term(H, UNIT, -6., E);
    }

    static constexpr void sums(TermList &term) {
        if constexpr (has(MASSIVE_NEUTRINOS)) {
            average_massive(term, X0, INVERSE_SPEED, 0);
            if constexpr (has(DECAY)) average_massive(term, X1, SURVIVAL, 1);
            else average_massive(term, X1, UNIT, 1);
        }
        if constexpr (SEPARATE) gravity(term, CONTRAST, 1., FLUX, 1.);
        else {
            gravity(term, H, 2., E, 1.);
            term(H, INVERSE_RATE2, 2., ETA);
            if (STREAMING) term(E, RADIATION, -2. / 3., H);
        }
        if constexpr (has(FLUID)) sums_fluid(term);
        if constexpr (has(HORNDESKI)) sums_horndeski(term);
        if constexpr (has(MODIFIED)) sums_modified(term);
        if (!STREAMING) {
            term(P, UNIT, 1., PHOTON + 2);
            term(P, UNIT, 1., POLARIZATION);
            term(P, UNIT, 1., POLARIZATION + 2);
            if constexpr (has(CURVATURE)) {
                term(P, UNIT, 2., POLARIZATION);
                term(P, QUADRUPOLE, -2., POLARIZATION);
            }
            term(SLIP, UNIT, 1., VELOCITY);
            term(SLIP, UNIT, -0.75, PHOTON + 1);
        }
    }

    // Free streaming of the multipoles 0 to lmax that start at the variable first, for particles of velocity v: the columns are v / aH and K v / aH. The cut is added elsewhere.
    static constexpr void hierarchy(TermList &term, int first, int lmax, int column, int column_curvature) {
        for (int l = 0; l < lmax; l++) {
            term(first + l, column, -(l + 1.) / (2. * l + 1.), first + l + 1);
            term(first + l + 1, column, (l + 1.) / (2. * l + 3.), first + l);
        }
        if constexpr (has(CURVATURE)) {
            for (int l = 2; l <= lmax; l++) term(first + l, column_curvature, -l * (l * l - 1.) / (2. * l + 1.), first + l - 1);
        }
    }

    // The same for photons or their polarization, with the cut
    static constexpr void photon_hierarchy(TermList &term, int first, int lmax) {
        hierarchy(term, first, lmax, INVERSE_RATE, CURVATURE_STREAMING);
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

    // Effect of the metric on the multipoles that start at the variable first, times a function of time
    static constexpr void metric(TermList &term, int first, int column) {
        term(first, column, -2. / 3., H);
        term(first + 2, column, 4. / 15., H);
        term(first + 2, column, 8. / 5., E);
        if constexpr (has(CURVATURE)) {  // the function of time is 1
            term(first + 2, CURVATURE_SQUARE, -3. * 4. / 15., H);
            term(first + 2, CURVATURE_SQUARE, -3. * 8. / 5., E);
        }
    }

    static constexpr void neutrino_hierarchy(TermList &term, int first, int lmax, int column, int column_curvature, int column_metric) {
        hierarchy(term, first, lmax, column, column_curvature);
        metric(term, first, column_metric);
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
            metric(term, PHOTON, UNIT);
            term(PHOTON + 1, SCATTERING, 4. / 3., SLIP);
            for (int l = 2; l <= LPHOTON; l++) term(PHOTON + l, SCATTERING, -1., PHOTON + l);
            term(PHOTON + 2, SCATTERING, 0.1, P);
            photon_hierarchy(term, POLARIZATION, LPOLARIZATION);
            for (int l = 0; l <= LPOLARIZATION; l++) term(POLARIZATION + l, SCATTERING, -1., POLARIZATION + l);
            if constexpr (has(CURVATURE)) {
                term(POLARIZATION, SCATTERING, 0.5 / 3., P);
                term(POLARIZATION, SCATTERING_QUADRUPOLE, 1. / 3., P);
            }
            else term(POLARIZATION, SCATTERING, 0.5, P);
            term(POLARIZATION + 2, SCATTERING, 0.1, P);
            neutrino_hierarchy(term, NEUTRINO, LMASSLESS, INVERSE_RATE, CURVATURE_STREAMING, UNIT);
        }
        if constexpr (!RELATIVISTIC) {
            for (int bin = 0; bin < Content::NBINS; bin++)
                neutrino_hierarchy(term, momentum(bin), LMASSIVE, STREAMING_SPEED + bin, CURVATURE_STREAMING_1 + bin, has(DECAY) ? RESPONSE_MASSIVE + bin : UNIT);
        }
        if constexpr (has(FLUID)) {
            term(DARK, UNIT, 1., RESPONSE);
            term(DARK, UNIT, -1., DARK);
            term(DARK, INVERSE_RATE2, -DARK_SCALE2, DARK);
        }
        if constexpr (has(HORNDESKI)) {
            term(FIELD, FIELD_GROWTH, 1., FIELD);
            term(FIELD, UNIT, 1., FIELD_RATE);
            term(FIELD_RATE, RATE_FRICTION, -1., FIELD_RATE);
            term(FIELD_RATE, RATE_FIELD, 1., FIELD);
            term(FIELD_RATE, RATE_GRADIENT, -1., FIELD);
            term(FIELD_RATE, RATE_GRADIENT, 1., ETA);
            term(FIELD_RATE, RATE_CONTRAST, 1., CONTRAST);
            term(FIELD_RATE, RATE_PRESSURE, -1., PRESSURE);
        }
        if constexpr (has(SCALAR_FIELD)) {
            term(FIELD, UNIT, 1., FIELD_RATE);
            term(FIELD_RATE, FIELD_FRICTION, -1., FIELD_RATE);
            term(FIELD_RATE, INVERSE_RATE2, -1., FIELD);
            term(FIELD_RATE, FIELD_MASS, -1., FIELD);
            term(FIELD_RATE, FIELD_SPEED, -1., H);
        }
        if constexpr (has(INTERACTION)) {
            term(CDM, INVERSE_RATE, -1., VELOCITY_CDM);
            term(CDM, DARK_EXCHANGE, -1., CDM);  // what is added follows cold dark matter, but is as dense everywhere
            term(VELOCITY_CDM, UNIT, -1., VELOCITY_CDM);
            term(VELOCITY_CDM, DARK_DRAG, -1., VELOCITY_CDM);
            term(VELOCITY_CDM, DARK_PUSH, 1., FLUX_DARK);
        }
        if constexpr (has(DECAY)) {
            neutrino_hierarchy(term, DARK_NEUTRINO, LDARK, INVERSE_RATE, UNIT, DARK_RADIATION);
            term(DARK_NEUTRINO, EMISSION_CDM, 1., CDM);
            for (int bin = 0; bin < Content::NBINS; bin++) {
                term(DARK_NEUTRINO, EMISSION + bin, 1., momentum(bin));
                term(DARK_NEUTRINO + 1, EMISSION_FLUX + bin, 1., momentum(bin) + 1);
                term(DARK_NEUTRINO + 2, EMISSION_STRESS + bin, 1., momentum(bin) + 2);
            }
        }
    }

    // k^2 alpha / aH = H / 2 + 3 E, times a function of time and a factor: this is the change of theta / aH between the synchronous gauge and the Newtonian one
    static constexpr void shear(TermList &term, int target, int column, double factor) {
        term(target, column, 0.5 * factor, H);
        term(target, column, 3. * factor, E);
    }

    static constexpr void outputs(TermList &term) {
        term(OUTPUT + CDM_CONTRAST, UNIT, 1., CDM);
        term(OUTPUT + BARYON_CONTRAST, UNIT, 1., BARYON);
        shear(term, OUTPUT + CDM_VELOCITY, UNIT, 1.);
        if constexpr (has(INTERACTION)) term(OUTPUT + CDM_VELOCITY, INVERSE_RATE, 1., VELOCITY_CDM);
        shear(term, OUTPUT + BARYON_VELOCITY, RATE, 1.);
        term(OUTPUT + BARYON_VELOCITY, UNIT, 1., VELOCITY);
        if constexpr (has(MASSIVE_NEUTRINOS)) {
            average_massive(term, STRESS_BINS, SPEED, 2);
            term(OUTPUT + MASSIVE_CONTRAST, UNIT, 1., X0);
        }
        if constexpr (has(MODIFIED)) term(STRESS, FORCE_STRENGTH_T, 1., REST_STRESS);  // only the source of the force that depends on the wavenumber
        else stress(term, STRESS, 1., STRESS_BINS);
        // Weyl potential
        if constexpr (has(HORNDESKI)) {  // eq. metric_ij, with Phi = eta - aH alpha, Psi = alpha' + aH alpha and k^2 alpha = aH (H / 2 + 3 E)
            shear(term, SCALED_WEYL, UNIT, -1.);
            shear(term, SCALED_WEYL, HALF_MASS_GROWTH, -1.);
            term(SCALED_WEYL, INVERSE_MASS, -1., STRESS);
            term(OUTPUT + WEYL, UNIT, 1., ETA);
            term(OUTPUT + WEYL, HALF_MASS_GROWTH, 1., FIELD);
        }
        else if constexpr (has(MODIFIED)) {
            term(SCALED_WEYL, UNIT, -0.5, SHEAR);
            term(SCALED_WEYL, FORCE_STRENGTH, -0.5, REST_STRESS);
            term(SCALED_WEYL, LARGE_SCALES, -0.5, STRESS);
            term(OUTPUT + WEYL, UNIT, 0.5, ETA);
        }
        else {  // minus the comoving density contrast and the stress of all species
            if constexpr (SEPARATE) {
                term(SCALED_WEYL, UNIT, -1., CONTRAST);
                term(SCALED_WEYL, UNIT, -3., FLUX);
            }
            else gravity(term, SCALED_WEYL, -1., SCALED_WEYL, -3.);
            term(SCALED_WEYL, UNIT, -1., STRESS);
            if constexpr (has(FLUID)) term(OUTPUT + WEYL, UNIT, 1., DARK);
        }
        term(OUTPUT + WEYL, has(CURVATURE) ? RATE2_CURVED : RATE2, 1., SCALED_WEYL);
        if (!STREAMING) {
            term(OUTPUT + MONOPOLE, UNIT, 0.25, PHOTON);
            term(OUTPUT + MONOPOLE, UNIT, -1., ETA);
            term(OUTPUT + MONOPOLE, UNIT, 2., OUTPUT + WEYL);
            term(OUTPUT + ebax::POLARIZATION, UNIT, 1., P);
        }
    }
};

}  // namespace ebax
