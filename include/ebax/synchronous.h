#pragma once
// Scalar perturbations in the synchronous gauge (Ma & Bertschinger 1995), for cdm, baryons, photons, massless and massive neutrinos, and the options of content.h.
//
// Each multipole only couples to its neighbours, and hierarchies talk to each other through a few sums: H_PRIME = h' and ETA_PRIME = eta', where primes are derivatives with respect to ln(a),
// POLARIZATION_SOURCE = F_2 + G_0 + G_2, and SLIP between baryons and photons.
//
// Variables: eta, delta_cdm, delta_b, theta_b / k, those of the options, then photon temperature F_l, polarization G_l, massless neutrinos N_l, massive ones and dark radiation.
//
// Massive neutrinos follow a hierarchy for each momentum q, for -4 Psi_l / (dln(f0) / dln(q)), which obeys the equations of massless neutrinos for
// particles of velocity v = q / epsilon. Gravity involves CONTRAST_NCDM and DIPOLE_NCDM, their density contrast and dipole
// relative to the density that they would have without mass. As long as they are relativistic, they are the same as massless neutrinos.
//
// Dark energy as a fluid follows Fang, Hu & Lewis 2008, with Gamma, without its contribution f_zeta: this has no singularity where its equation of state crosses -1.
//
// Curvature: multipoles F_l are multiplied by s_2 ... s_l, with s_l^2 = 1 - K (l^2 - 1) / k^2 (Pitrou, Tram & Lesgourgues 2013), and
// POLARIZATION_SOURCE by s_2. Only s_l^2 then enters the hierarchies.
//
// Horndeski gravity (Zumalacarregui et al. 2017, appendix A): the variables are aH V_X and dV_X / dtau, where V_X = - delta phi / (dphi / dtau).
//
// Scalar field: the variables are the perturbation of the field and its derivative.
//
// The gauge follows test particles that only feel gravity. It is also that of cold dark matter, unless it interacts with dark energy: its velocity is then a variable.
#include "solver.h"

namespace ebax {

// First variables, before those of the options, see Synchronous. THETA_B is theta_b / k.
enum State {ETA, DELTA_CDM, DELTA_B, THETA_B};

// Hierarchies are cut at the given multipoles, with neutrino_damping for neutrinos, for LONG or SHORT, and with photon_damping and photon_coupling for photons. When photons
// are tightly coupled, they are cut as in Ma & Bertschinger, eq. 51.
// LPHOTON = LUR = -1 stands for radiation streaming: photons and massless neutrinos oscillate too fast to matter, and only their mean velocity, -h' / 2, is kept.
// LNCDM = -1 stands for massive neutrinos that are still relativistic, which follow massless ones.
template <typename RealType, class ContentType, int LPHOTON, int LPOLARIZATION, int LUR, int LNCDM>
struct Synchronous {
    using Real = RealType;
    using Content = ContentType;
    static constexpr bool has(unsigned option) {return Content::has(option);}
    static constexpr bool STREAMING = LPHOTON < 0;
    static constexpr bool RELATIVISTIC = has(MASSIVE_NEUTRINOS) && LNCDM < 0;
    static constexpr bool INSIDE_HORIZON = LUR < LONG;  // well inside
    static constexpr bool PHOTONS_TIGHTLY_COUPLED = LPHOTON == 4;

    // Variables of the options: Gamma for dark energy, those of a scalar field, theta_cdm / k. Then first multipole of each hierarchy.
    static constexpr int GAMMA_DE = THETA_B + 1, FIELD = GAMMA_DE + has(FLUID), FIELD_RATE = FIELD + 1, THETA_CDM = FIELD + 2 * (has(HORNDESKI) || has(SCALAR_FIELD));
    static constexpr int NCORE = THETA_CDM + has(INTERACTION);
    static constexpr int PHOTON = NCORE, POLARIZATION = PHOTON + LPHOTON + 1, UR = POLARIZATION + LPOLARIZATION + 1, NCDM = UR + LUR + 1;
    static constexpr int BIN_SIZE = LNCDM + 1, DR = NCDM + Content::NBINS * BIN_SIZE;  // the last is dark radiation
    static constexpr int LDR = !has(DECAY) ? -1 : (STREAMING ? LNCDM : LUR), SIZE = DR + LDR + 1;

    // Sums are numbered after the variables: those of massive neutrinos, then those of each theory of gravity
    static constexpr int CONTRAST_NCDM = SIZE, DIPOLE_NCDM = CONTRAST_NCDM + 1;
    // Contributions of the species to H_PRIME / 2 and ETA_PRIME: all but dark energy and the scalar field of Horndeski gravity
    static constexpr bool SEPARATE = has(FLUID) || has(HORNDESKI) || has(MODIFIED);  // whether they are sums, or directly added to H_PRIME and ETA_PRIME
    static constexpr int CONTRAST = SIZE + (has(MASSIVE_NEUTRINOS) ? 2 : 0), FLUX = CONTRAST + 1, FIRST = FLUX + 1;
    // Dark energy: comoving density contrast, source of Gamma without and with its suppression, contribution of dark energy to ETA_PRIME
    static constexpr int COMOVING = FIRST, SOURCE = FIRST + 1, RESPONSE = FIRST + 2, FLUX_DE = FIRST + 3;
    // Horndeski gravity: pressure of massive neutrinos, then that of all species
    static constexpr int PRESSURE_NCDM = FIRST, PRESSURE = FIRST + 1;
    // Modified strengths of gravity, see sums_modified
    static constexpr int STANDARD = FIRST, STRESS_NCDM = FIRST + 1, REST = FIRST + 2, REST_STRESS = FIRST + 3, REST_T = FIRST + 4, SHEAR = FIRST + 5, CHANGE = FIRST + 6;
    static constexpr int GROWTH_T2 = FIRST + 7, GROWTH_T = FIRST + 8, GROWTH = FIRST + 9, SCALED_ETA_PRIME = FIRST + 10;
    static constexpr int H_PRIME = SEPARATE ? FIRST + (has(FLUID) ? 4 : (has(HORNDESKI) ? 2 : 11)) : CONTRAST, ETA_PRIME = H_PRIME + 1, POLARIZATION_SOURCE = H_PRIME + 2, SLIP = H_PRIME + 3;
    static constexpr int NEXTENDED = STREAMING ? POLARIZATION_SOURCE : SLIP + 1, NSUMS = NEXTENDED - SIZE;

    // What is kept, then what it is computed from: the stress of massive neutrinos, that of all species, and k^2 / aH^2 times the Weyl potential
    static constexpr int OUTPUT = NEXTENDED, NOUTPUTS = Content::NOUTPUTS, STRESS_BINS = OUTPUT + NOUTPUTS, STRESS = STRESS_BINS + 1, SCALED_WEYL = STRESS_BINS + 2;
    static constexpr int NOBSERVED = SCALED_WEYL + 1;

    // First multipole of a momentum of massive neutrinos
    HOSTDEVICE static constexpr int momentum(int bin) {return RELATIVISTIC ? UR : NCDM + bin * BIN_SIZE;}

    // Density and flux of all species but dark energy, times the given factors
    static constexpr void gravity(TermList &term, int contrast, double contrast_factor, int flux, double flux_factor) {
        term(contrast, DENSITY_CDM, contrast_factor, DELTA_CDM);
        term(contrast, DENSITY_B, contrast_factor, DELTA_B);
        term(flux, FLUX_B, flux_factor, THETA_B);
        if (!STREAMING) {
            term(contrast, DENSITY_G, contrast_factor, PHOTON);
            term(contrast, DENSITY_UR, contrast_factor, UR);
            term(flux, FLUX_G, flux_factor, PHOTON + 1);
            term(flux, FLUX_UR, flux_factor, UR + 1);
        }
        if constexpr (has(MASSIVE_NEUTRINOS)) {
            term(contrast, DENSITY_NCDM, contrast_factor, CONTRAST_NCDM);
            term(flux, FLUX_NCDM, flux_factor, DIPOLE_NCDM);
        }
        if constexpr (has(INTERACTION)) term(flux, FLUX_CDM, flux_factor, THETA_CDM);
        if constexpr (has(DECAY)) {
            term(contrast, DENSITY_DR, contrast_factor, DR);
            term(flux, FLUX_DR, flux_factor, DR + 1);
        }
        if constexpr (has(SCALAR_FIELD)) {
            term(contrast, FIELD_SPEED, contrast_factor, FIELD_RATE);
            term(contrast, FIELD_FORCE, contrast_factor, FIELD);
            term(flux, FIELD_SPEED, flux_factor, FIELD);
        }
    }

    // Multipole l of massive neutrinos, relative to their density without mass, times a function of their velocity: SPEED_1 for l = 2 and for three times the pressure
    static constexpr void average_ncdm(TermList &term, int target, int coefficient, int l) {
        for (int bin = 0; bin < Content::NBINS; bin++) term(target, coefficient == UNIT ? UNIT : coefficient + bin, Content::weight(bin), momentum(bin) + l);
    }

    // 6 pi G a^2 (rho + p) sigma / aH^2 of all species, times factor
    static constexpr void stress(TermList &term, int target, double factor, int stress_ncdm) {
        if constexpr (has(MASSIVE_NEUTRINOS)) term(target, DENSITY_NCDM, factor, stress_ncdm);
        if constexpr (has(DECAY)) term(target, DENSITY_DR, factor, DR + 2);
        if (!STREAMING) {
            term(target, DENSITY_G, factor, PHOTON + 2);
            term(target, DENSITY_UR, factor, UR + 2);
        }
    }

    // General relativity, with a fluid as dark energy. Its density contrast comes from Gamma and from its flux.
    static constexpr void sums_fluid(TermList &term) {
        constexpr int INVERSE_LAPLACE = has(CURVATURE) ? int(INVERSE_LAPLACIAN) : UNIT;
        term(COMOVING, INVERSE_AH2, 1., ETA);
        term(COMOVING, INVERSE_AH2, -1., GAMMA_DE);
        term(COMOVING, INVERSE_LAPLACE, 1., CONTRAST);
        term(COMOVING, INVERSE_LAPLACE, 3., FLUX);
        term(SOURCE, RHO_PLUS_P_RATIO, 1., FLUX);
        term(SOURCE, RHO_PLUS_P_DE, 1., COMOVING);
        term(RESPONSE, DARK_RESPONSE, 1., SOURCE);
        term(FLUX_DE, RHO_PLUS_P_RATIO, 1., FLUX);
        term(FLUX_DE, DARK_SUPPRESSION, -DARK_SCALE2, RESPONSE);
        term(FLUX_DE, DARK_SUPPRESSION, -DARK_SCALE2, GAMMA_DE);
        if constexpr (has(CURVATURE)) {
            term(FLUX_DE, DARK_SUPPRESSION_CURVED, 3. * DARK_SCALE2, RESPONSE);
            term(FLUX_DE, DARK_SUPPRESSION_CURVED, 3. * DARK_SCALE2, GAMMA_DE);
            term(H_PRIME, CURVATURE_DENSITY, 6., GAMMA_DE);
            term(H_PRIME, CURVATURE_DENSITY, -6., ETA);
        }
        term(H_PRIME, INVERSE_AH2, 2., ETA);
        term(H_PRIME, INVERSE_AH2, -2., GAMMA_DE);
        term(H_PRIME, UNIT, 2., CONTRAST);
        term(H_PRIME, UNIT, -6., FLUX_DE);
        term(ETA_PRIME, INVERSE_LAPLACE, 1., FLUX);
        term(ETA_PRIME, INVERSE_LAPLACE, 1., FLUX_DE);
        if constexpr (has(INTERACTION)) {  // dark energy flows to where it gives more energy, and stays smooth: this is not part of FLUX_DE
            term(H_PRIME, DARK_SUPPLY_FLUX, 6., DELTA_CDM);
            term(ETA_PRIME, DARK_SUPPLY_FLUX, -1., DELTA_CDM);
        }
        if constexpr (has(CURVATURE)) term(ETA_PRIME, CURVATURE_RATIO, 0.5, H_PRIME);
        if (STREAMING) term(ETA_PRIME, RADIATION, -2. / 3., H_PRIME);
    }

    // Horndeski gravity
    static constexpr void sums_horndeski(TermList &term) {
        average_ncdm(term, PRESSURE_NCDM, SPEED_1, 0);
        term(PRESSURE, DENSITY_NCDM, 1. / 3., PRESSURE_NCDM);
        if (!STREAMING) {
            term(PRESSURE, DENSITY_G, 1. / 3., PHOTON);
            term(PRESSURE, DENSITY_UR, 1. / 3., UR);
        }
        term(H_PRIME, H_CONTRAST, 1., CONTRAST);
        term(H_PRIME, H_CURVATURE, 1., ETA);
        term(H_PRIME, H_FIELD_RATE, 1., FIELD_RATE);
        term(H_PRIME, H_FIELD, 1., FIELD);
        term(H_PRIME, H_FIELD_GRADIENT, 1., FIELD);
        if (STREAMING) term(FLUX, RADIATION, -2. / 3., H_PRIME);
        term(ETA_PRIME, INVERSE_MASS2, 1., FLUX);
        term(ETA_PRIME, ETA_FIELD_RATE, 1., FIELD_RATE);
        term(ETA_PRIME, ETA_FIELD, 1., FIELD);
    }

    // Modified strengths of gravity. nu gives Phi, hence H_PRIME / 2 + 3 ETA_PRIME = k^2 (eta - Phi) / aH^2. The other equation, ETA_PRIME = (Phi + aH alpha)', follows from the conservation of the
    // energy and momentum of matter, which gives Phi', and from Psi. Dark energy has no perturbation. In general relativity, with a cosmological constant, these are the usual equations.
    // In units of aH^2 / (4 pi G a^2), REST is the comoving density contrast rho Delta, REST_STRESS is rho Delta + 3 (rho + p) sigma, and SHEAR is H_PRIME / 2 + 3 ETA_PRIME. What ends with _T is
    // multiplied by LARGE_SCALES, and with _T2 by its square.
    static constexpr void sums_modified(TermList &term) {
        term(STANDARD, INVERSE_AH2, 1., ETA);
        term(STANDARD, UNIT, 1., CONTRAST);
        if (STREAMING) term(FLUX, RADIATION, -4. / 3., STANDARD);  // for the contribution of radiation, H_PRIME is that of general relativity
        average_ncdm(term, STRESS_NCDM, SPEED_1, 2);
        term(REST, UNIT, 1., CONTRAST);
        term(REST, UNIT, 3., FLUX);
        term(REST_STRESS, UNIT, 1., REST);
        stress(term, REST_STRESS, 2., STRESS_NCDM);
        term(REST_T, NU_T, 1., REST);
        term(SHEAR, INVERSE_AH2, 1., ETA);
        term(SHEAR, NU, 1., REST);
        term(SHEAR, LARGE_SCALES, 1., REST_T);
        term(CHANGE, INVERSE_AH2, 1., FLUX);
        term(CHANGE, TOTAL_RHO_PLUS_P, 3., FLUX);
        term(CHANGE, UNIT, 1., REST_STRESS);
        term(CHANGE, MATTER_RHO_PLUS_P, 1., SHEAR);
        term(GROWTH_T2, NU_PRIME_T2, -1., REST);
        term(GROWTH_T, NU_T, 1., CHANGE);
        term(GROWTH_T, MU_T, -1., REST_STRESS);
        term(GROWTH_T, NU_PRIME_T, -1., REST);
        term(GROWTH_T, LARGE_SCALES, 1., GROWTH_T2);
        term(GROWTH, NU, 1., CHANGE);
        term(GROWTH, MU, -1., REST_STRESS);
        term(GROWTH, NU_PRIME, -1., REST);
        term(GROWTH, TOTAL_RHO_PLUS_P, -1., SHEAR);
        term(GROWTH, LARGE_SCALES, 1., GROWTH_T);
        term(SCALED_ETA_PRIME, AH2, 1., GROWTH);
        term(ETA_PRIME, SUPPRESSION, 1., SCALED_ETA_PRIME);
        term(H_PRIME, UNIT, 2., SHEAR);
        term(H_PRIME, UNIT, -6., ETA_PRIME);
    }

    static constexpr void sums(TermList &term) {
        if constexpr (has(MASSIVE_NEUTRINOS)) {
            average_ncdm(term, CONTRAST_NCDM, INVERSE_SPEED_1, 0);
            if constexpr (has(DECAY)) average_ncdm(term, DIPOLE_NCDM, SURVIVAL_1, 1);
            else average_ncdm(term, DIPOLE_NCDM, UNIT, 1);
        }
        if constexpr (SEPARATE) gravity(term, CONTRAST, 1., FLUX, 1.);
        else {
            gravity(term, H_PRIME, 2., ETA_PRIME, 1.);
            term(H_PRIME, INVERSE_AH2, 2., ETA);
            if (STREAMING) term(ETA_PRIME, RADIATION, -2. / 3., H_PRIME);
        }
        if constexpr (has(FLUID)) sums_fluid(term);
        if constexpr (has(HORNDESKI)) sums_horndeski(term);
        if constexpr (has(MODIFIED)) sums_modified(term);
        if (!STREAMING) {
            term(POLARIZATION_SOURCE, UNIT, 1., PHOTON + 2);
            term(POLARIZATION_SOURCE, UNIT, 1., POLARIZATION);
            term(POLARIZATION_SOURCE, UNIT, 1., POLARIZATION + 2);
            if constexpr (has(CURVATURE)) {
                term(POLARIZATION_SOURCE, UNIT, 2., POLARIZATION);
                term(POLARIZATION_SOURCE, QUADRUPOLE, -2., POLARIZATION);
            }
            term(SLIP, UNIT, 1., THETA_B);
            term(SLIP, UNIT, -0.75, PHOTON + 1);
        }
    }

    // Free streaming of the multipoles 0 to lmax that start at the variable first, for particles of velocity v: the coefficients are v / aH and K v / aH. The cut is added elsewhere.
    static constexpr void hierarchy(TermList &term, int first, int lmax, int coefficient, int coefficient_curvature) {
        for (int l = 0; l < lmax; l++) {
            term(first + l, coefficient, -(l + 1.) / (2. * l + 1.), first + l + 1);
            term(first + l + 1, coefficient, (l + 1.) / (2. * l + 3.), first + l);
        }
        if constexpr (has(CURVATURE)) {
            for (int l = 2; l <= lmax; l++) term(first + l, coefficient_curvature, -l * (l * l - 1.) / (2. * l + 1.), first + l - 1);
        }
    }

    // The same for photons or their polarization, with the cut
    static constexpr void photon_hierarchy(TermList &term, int first, int lmax) {
        hierarchy(term, first, lmax, INVERSE_AH, CURVATURE_STREAMING);
        if (PHOTONS_TIGHTLY_COUPLED) {
            term(first + lmax, INVERSE_AH, (lmax + 1.) / (2. * lmax + 1.), first + lmax - 1);
            term(first + lmax, INVERSE_TAU, -(lmax + 1.), first + lmax);
        }
        else {
            term(first + lmax, INVERSE_AH, photon_coupling(lmax) - lmax / (2. * lmax + 1.), first + lmax - 1);
            for (int l = 3; l <= lmax; l++) {
                if (photon_damping(lmax, l) > 0.) term(first + l, INVERSE_AH, -photon_damping(lmax, l), first + l);
            }
        }
    }

    // Effect of the metric on the multipoles that start at the variable first, times a function of time
    static constexpr void metric(TermList &term, int first, int coefficient) {
        term(first, coefficient, -2. / 3., H_PRIME);
        term(first + 2, coefficient, 4. / 15., H_PRIME);
        term(first + 2, coefficient, 8. / 5., ETA_PRIME);
        if constexpr (has(CURVATURE)) {  // the function of time is 1
            term(first + 2, CURVATURE_SQUARE, -3. * 4. / 15., H_PRIME);
            term(first + 2, CURVATURE_SQUARE, -3. * 8. / 5., ETA_PRIME);
        }
    }

    static constexpr void neutrino_hierarchy(TermList &term, int first, int lmax, int coefficient, int coefficient_curvature, int coefficient_metric) {
        hierarchy(term, first, lmax, coefficient, coefficient_curvature);
        metric(term, first, coefficient_metric);
        for (int l = 2; l <= lmax; l++) {
            if (neutrino_damping(lmax, l) > 0.) term(first + l, coefficient, -neutrino_damping(lmax, l), first + l);
        }
    }

    static constexpr void equations(TermList &term) {
        term(ETA, UNIT, 1., ETA_PRIME);
        term(DELTA_CDM, UNIT, -0.5, H_PRIME);
        term(DELTA_B, UNIT, -0.5, H_PRIME);
        term(DELTA_B, INVERSE_AH, -1., THETA_B);
        term(THETA_B, UNIT, -1., THETA_B);
        term(THETA_B, SOUND_SPEED2, 1., DELTA_B);
        if (STREAMING) {
            term(THETA_B, DRAG, -1., THETA_B);
            term(THETA_B, DRAG_CONFORMAL, -0.5, H_PRIME);
        }
        else {
            term(THETA_B, DRAG, -1., SLIP);
            photon_hierarchy(term, PHOTON, LPHOTON);
            metric(term, PHOTON, UNIT);
            term(PHOTON + 1, SCATTERING, 4. / 3., SLIP);
            for (int l = 2; l <= LPHOTON; l++) term(PHOTON + l, SCATTERING, -1., PHOTON + l);
            term(PHOTON + 2, SCATTERING, 0.1, POLARIZATION_SOURCE);
            photon_hierarchy(term, POLARIZATION, LPOLARIZATION);
            for (int l = 0; l <= LPOLARIZATION; l++) term(POLARIZATION + l, SCATTERING, -1., POLARIZATION + l);
            if constexpr (has(CURVATURE)) {
                term(POLARIZATION, SCATTERING, 0.5 / 3., POLARIZATION_SOURCE);
                term(POLARIZATION, SCATTERING_QUADRUPOLE, 1. / 3., POLARIZATION_SOURCE);
            }
            else term(POLARIZATION, SCATTERING, 0.5, POLARIZATION_SOURCE);
            term(POLARIZATION + 2, SCATTERING, 0.1, POLARIZATION_SOURCE);
            neutrino_hierarchy(term, UR, LUR, INVERSE_AH, CURVATURE_STREAMING, UNIT);
        }
        if constexpr (!RELATIVISTIC) {
            for (int bin = 0; bin < Content::NBINS; bin++)
                neutrino_hierarchy(term, momentum(bin), LNCDM, STREAMING_SPEED_1 + bin, CURVATURE_STREAMING_1 + bin, has(DECAY) ? RESPONSE_NCDM_1 + bin : UNIT);
        }
        if constexpr (has(FLUID)) {
            term(GAMMA_DE, UNIT, 1., RESPONSE);
            term(GAMMA_DE, UNIT, -1., GAMMA_DE);
            term(GAMMA_DE, INVERSE_AH2, -DARK_SCALE2, GAMMA_DE);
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
            term(FIELD_RATE, INVERSE_AH2, -1., FIELD);
            term(FIELD_RATE, FIELD_MASS, -1., FIELD);
            term(FIELD_RATE, FIELD_SPEED, -1., H_PRIME);
        }
        if constexpr (has(INTERACTION)) {
            term(DELTA_CDM, INVERSE_AH, -1., THETA_CDM);
            term(DELTA_CDM, DARK_EXCHANGE, -1., DELTA_CDM);  // what is added follows cold dark matter, but is as dense everywhere
            term(THETA_CDM, UNIT, -1., THETA_CDM);
            term(THETA_CDM, DARK_DRAG, -1., THETA_CDM);
            term(THETA_CDM, DARK_PUSH, 1., FLUX_DE);
        }
        if constexpr (has(DECAY)) {
            neutrino_hierarchy(term, DR, LDR, INVERSE_AH, UNIT, DARK_RADIATION);
            term(DR, EMISSION_CDM, 1., DELTA_CDM);
            for (int bin = 0; bin < Content::NBINS; bin++) {
                term(DR, EMISSION_1 + bin, 1., momentum(bin));
                term(DR + 1, EMISSION_FLUX_1 + bin, 1., momentum(bin) + 1);
                term(DR + 2, EMISSION_STRESS_1 + bin, 1., momentum(bin) + 2);
            }
        }
    }

    // k^2 alpha / aH = H_PRIME / 2 + 3 ETA_PRIME, times a function of time and a factor: this is the change of theta / aH between the synchronous gauge and the Newtonian one
    static constexpr void shear(TermList &term, int target, int coefficient, double factor) {
        term(target, coefficient, 0.5 * factor, H_PRIME);
        term(target, coefficient, 3. * factor, ETA_PRIME);
    }

    static constexpr void outputs(TermList &term) {
        term(OUTPUT + OUT_DELTA_CDM, UNIT, 1., DELTA_CDM);
        term(OUTPUT + OUT_DELTA_B, UNIT, 1., DELTA_B);
        shear(term, OUTPUT + OUT_THETA_CDM, UNIT, 1.);
        if constexpr (has(INTERACTION)) term(OUTPUT + OUT_THETA_CDM, INVERSE_AH, 1., THETA_CDM);
        shear(term, OUTPUT + OUT_VELOCITY_B, AH, 1.);
        term(OUTPUT + OUT_VELOCITY_B, UNIT, 1., THETA_B);
        if constexpr (has(MASSIVE_NEUTRINOS)) {
            average_ncdm(term, STRESS_BINS, SPEED_1, 2);
            term(OUTPUT + OUT_DELTA_RHO_NCDM, UNIT, 1., CONTRAST_NCDM);
        }
        if constexpr (has(MODIFIED)) term(STRESS, MU_T, 1., REST_STRESS);  // only the source of the force that depends on the wavenumber
        else stress(term, STRESS, 1., STRESS_BINS);
        // Weyl potential
        if constexpr (has(HORNDESKI)) {  // eq. metric_ij, with Phi = eta - aH alpha, Psi = alpha' + aH alpha and k^2 alpha = aH (H_PRIME / 2 + 3 ETA_PRIME)
            shear(term, SCALED_WEYL, UNIT, -1.);
            shear(term, SCALED_WEYL, HALF_ALPHA_M, -1.);
            term(SCALED_WEYL, INVERSE_MASS2, -1., STRESS);
            term(OUTPUT + OUT_WEYL, UNIT, 1., ETA);
            term(OUTPUT + OUT_WEYL, HALF_ALPHA_M, 1., FIELD);
        }
        else if constexpr (has(MODIFIED)) {
            term(SCALED_WEYL, UNIT, -0.5, SHEAR);
            term(SCALED_WEYL, MU, -0.5, REST_STRESS);
            term(SCALED_WEYL, LARGE_SCALES, -0.5, STRESS);
            term(OUTPUT + OUT_WEYL, UNIT, 0.5, ETA);
        }
        else {  // minus the comoving density contrast and the stress of all species
            if constexpr (SEPARATE) {
                term(SCALED_WEYL, UNIT, -1., CONTRAST);
                term(SCALED_WEYL, UNIT, -3., FLUX);
            }
            else gravity(term, SCALED_WEYL, -1., SCALED_WEYL, -3.);
            term(SCALED_WEYL, UNIT, -1., STRESS);
            if constexpr (has(FLUID)) term(OUTPUT + OUT_WEYL, UNIT, 1., GAMMA_DE);
        }
        term(OUTPUT + OUT_WEYL, has(CURVATURE) ? AH2_CURVED : AH2, 1., SCALED_WEYL);
        if (!STREAMING) {
            term(OUTPUT + OUT_MONOPOLE, UNIT, 0.25, PHOTON);
            term(OUTPUT + OUT_MONOPOLE, UNIT, -1., ETA);
            term(OUTPUT + OUT_MONOPOLE, UNIT, 2., OUTPUT + OUT_WEYL);
            term(OUTPUT + OUT_POLARIZATION, UNIT, 1., POLARIZATION_SOURCE);
        }
    }
};

}  // namespace ebax
