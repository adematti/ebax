#pragma once
// Scalar perturbations in the synchronous gauge (Ma & Bertschinger 1995), for cdm, baryons, photons and massless neutrinos.
//
// The system is linear, dy / dln(a) = A(ln(a), k) y. Each hierarchy of multipoles is a tridiagonal chain, and chains talk to each
// other only through a few global quantities: H = dh / dln(a), E = deta / dln(a), the polarization source P = F_2 + G_0 + G_2 and
// the baryon velocity. A solve with (shift - A) therefore eliminates each chain, solves a small dense system for the global
// quantities, and substitutes them back.
//
// State: eta, delta_c, delta_b, theta_b / k, then photon temperature F_l, polarization G_l and neutrinos N_l.
#include "common.h"

namespace boltzax {

enum State {ETA, CDM, BARYON, VELOCITY, NCORE};

template <typename Real, int LMAX>
struct Chain {
    static constexpr int SIZE = LMAX + 1;
    // (shift - A) z = r becomes z_l = a_l + link_l z_{l - 1}, with a_l = gain_l r_l - above_l a_{l + 1}
    Real gain[SIZE], link[SIZE], above[SIZE];

    HOSTDEVICE static constexpr Real below(int l) {return Real(l) / Real(2 * l + 1);}
    HOSTDEVICE static constexpr Real beyond(int l) {return Real(l + 1) / Real(2 * l + 1);}

    HOSTDEVICE void factorize(Real wavenumber, Real diagonal, Real inverse_tau) {
        gain[LMAX] = Real(1) / (diagonal + Real(LMAX + 1) * inverse_tau);
        link[LMAX] = wavenumber * gain[LMAX];
        above[LMAX] = Real(0);
        UNROLL
        for (int l = LMAX - 1; l >= 0; l--) {
            const Real up = wavenumber * beyond(l);
            gain[l] = Real(1) / (diagonal + up * link[l + 1]);
            above[l] = up * gain[l];
            link[l] = wavenumber * below(l) * gain[l];
        }
    }

    // First pass, from the highest multipole down.
    HOSTDEVICE void eliminate(const Real *rhs, Real *z) const {
        z[LMAX] = gain[LMAX] * rhs[LMAX];
        UNROLL
        for (int l = LMAX - 1; l >= 0; l--) z[l] = gain[l] * rhs[l] - above[l] * z[l + 1];
    }

    // Change of the first pass due to sources in the monopole, dipole and quadrupole.
    HOSTDEVICE void add_sources(Real source0, Real source1, Real source2, Real *z) const {
        const Real change2 = gain[2] * source2;
        const Real change1 = gain[1] * source1 - above[1] * change2;
        z[0] += gain[0] * source0 - above[0] * change1;
        z[1] += change1;
        z[2] += change2;
    }

    // Second pass, from the monopole up to l = LAST.
    template <int LAST = LMAX>
    HOSTDEVICE void substitute(Real *z) const {
        UNROLL
        for (int l = 1; l <= LAST; l++) z[l] += link[l] * z[l - 1];
    }

    HOSTDEVICE void respond(Real source0, Real source1, Real source2, Real *z) const {
        z[0] = z[1] = z[2] = Real(0);
        add_sources(source0, source1, source2, z);
        substitute<2>(z);
    }

    HOSTDEVICE static void derivative(Real wavenumber, Real damping, Real inverse_tau, const Real *z, Real *out) {
        out[0] = -wavenumber * z[1] - damping * z[0];
        UNROLL
        for (int l = 1; l < LMAX; l++) out[l] = wavenumber * (below(l) * z[l - 1] - beyond(l) * z[l + 1]) - damping * z[l];
        out[LMAX] = wavenumber * z[LMAX - 1] - (damping + Real(LMAX + 1) * inverse_tau) * z[LMAX];
    }
};

template <typename Real, int N>
HOSTDEVICE void invert(Real (&matrix)[N][N]) {
    UNROLL
    for (int pivot = 0; pivot < N; pivot++) {
        const Real inverse = Real(1) / matrix[pivot][pivot];
        matrix[pivot][pivot] = Real(1);
        UNROLL
        for (int column = 0; column < N; column++) matrix[pivot][column] *= inverse;
        UNROLL
        for (int row = 0; row < N; row++) {
            if (row == pivot) continue;
            const Real factor = matrix[row][pivot];
            matrix[row][pivot] = Real(0);
            UNROLL
            for (int column = 0; column < N; column++) matrix[row][column] -= factor * matrix[pivot][column];
        }
    }
}

// Photons and neutrinos followed with hierarchies cut at LPHOTON, LPOLARIZATION and LNEUTRINO.
// LNEUTRINO = 2 stands for the fluid approximation of CLASS (ufa_class), valid well inside the horizon.
template <typename RealType, int LPHOTON, int LPOLARIZATION, int LNEUTRINO>
struct Hierarchies {
    using Real = RealType;
    static constexpr int PHOTON = NCORE, POLARIZATION = PHOTON + LPHOTON + 1, NEUTRINO = POLARIZATION + LPOLARIZATION + 1;
    static constexpr int SIZE = NEUTRINO + LNEUTRINO + 1;
    static constexpr int SIZE_PHOTON = LPHOTON + 1, SIZE_POLARIZATION = LPOLARIZATION + 1, SIZE_NEUTRINO = LNEUTRINO + 1;
    static constexpr bool FLUID = LNEUTRINO == 2;
    static constexpr Real SHEAR_H = Real(4. / 15.), SHEAR_E = Real(8. / 5.);
    static constexpr Real NEUTRINO_SHEAR_H = FLUID ? Real(2. / 3.) : SHEAR_H, NEUTRINO_SHEAR_E = FLUID ? Real(0) : SHEAR_E;

    struct Factor {
        Chain<Real, LPHOTON> photon;
        Chain<Real, LPOLARIZATION> polarization;
        Chain<Real, LNEUTRINO> neutrino;
        Real inverse_shift, border[4][4];
    };

    // unit is the coefficient of the terms that do not depend on time.
    HOSTDEVICE static void derivative(Real k, const Real *column, Real unit, const Real *y, Real *out) {
        const Real *F = y + PHOTON, *G = y + POLARIZATION, *N = y + NEUTRINO;
        const Real wavenumber = k * column[INVERSE_RATE], scattering = column[SCATTERING];
        const Real H = Real(2) * (k * k * column[INVERSE_RATE2] * y[ETA] + column[DENSITY_CDM] * y[CDM] + column[DENSITY_BARYON] * y[BARYON]
                                  + column[DENSITY_PHOTON] * F[0] + column[DENSITY_NEUTRINO] * N[0]);
        const Real E = (column[FLUX_BARYON] * y[VELOCITY] + column[FLUX_PHOTON] * F[1] + column[FLUX_NEUTRINO] * N[1]) / k;
        const Real P = scattering * (F[2] + G[0] + G[2]);
        const Real slip = y[VELOCITY] - Real(0.75) * F[1];
        out[ETA] = E;
        out[CDM] = -Real(0.5) * H;
        out[BARYON] = -wavenumber * y[VELOCITY] - Real(0.5) * H;
        out[VELOCITY] = -unit * y[VELOCITY] + k * column[SOUND_SPEED2] * y[BARYON] - column[DRAG] * slip;
        Real *dF = out + PHOTON, *dG = out + POLARIZATION, *dN = out + NEUTRINO;
        Chain<Real, LPHOTON>::derivative(wavenumber, scattering, column[INVERSE_TAU], F, dF);
        Chain<Real, LPOLARIZATION>::derivative(wavenumber, scattering, column[INVERSE_TAU], G, dG);
        Chain<Real, LNEUTRINO>::derivative(wavenumber, Real(0), column[INVERSE_TAU], N, dN);
        dF[0] = -wavenumber * F[1] - Real(2. / 3.) * H;  // scattering conserves the photon density
        dF[1] = wavenumber * Real(1. / 3.) * (F[0] - Real(2) * F[2]) + Real(4. / 3.) * scattering * slip;
        dF[2] += SHEAR_H * H + SHEAR_E * E + Real(0.1) * P;
        dG[0] += Real(0.5) * P;
        dG[2] += Real(0.1) * P;
        dN[0] -= Real(2. / 3.) * H;
        dN[2] += NEUTRINO_SHEAR_H * H + NEUTRINO_SHEAR_E * E;
    }

    // (dA / dln(a)) y. A is linear in the columns, so it is enough to replace them with their slopes.
    HOSTDEVICE static void drift(Real k, const Real *, const Real *slope, const Real *y, Real *out) {derivative(k, slope, Real(0), y, out);}

    HOSTDEVICE static void factorize(Real k, const Real *column, Real shift, Factor &factor) {
        const Real wavenumber = k * column[INVERSE_RATE], scattering = column[SCATTERING], inverse_k = Real(1) / k;
        const Real inverse_shift = Real(1) / shift;
        factor.inverse_shift = inverse_shift;
        factor.photon.factorize(wavenumber, shift + scattering, column[INVERSE_TAU]);
        // the photon monopole does not scatter
        factor.photon.gain[0] = Real(1) / (shift + wavenumber * factor.photon.link[1]);
        factor.photon.above[0] = wavenumber * factor.photon.gain[0];
        factor.polarization.factorize(wavenumber, shift + scattering, column[INVERSE_TAU]);
        factor.neutrino.factorize(wavenumber, shift, column[INVERSE_TAU]);

        // Multipoles 0, 1, 2 of each chain for a unit value of each global quantity.
        Real FH[3], FE[3], FP[3], FV[3], GP[3], NH[3], NE[3];
        factor.photon.respond(-Real(2. / 3.), Real(0), SHEAR_H, FH);
        factor.photon.respond(Real(0), Real(0), SHEAR_E, FE);
        factor.photon.respond(Real(0), Real(0), Real(0.1) * scattering, FP);
        factor.photon.respond(Real(0), Real(4. / 3.) * scattering, Real(0), FV);
        factor.polarization.respond(Real(0.5) * scattering, Real(0), Real(0.1) * scattering, GP);
        factor.neutrino.respond(-Real(2. / 3.), Real(0), NEUTRINO_SHEAR_H, NH);
        factor.neutrino.respond(Real(0), Real(0), NEUTRINO_SHEAR_E, NE);

        const Real curvature = Real(2) * k * k * column[INVERSE_RATE2] * inverse_shift;
        const Real cdm = column[DENSITY_CDM], baryon = column[DENSITY_BARYON];
        const Real photon = Real(2) * column[DENSITY_PHOTON], neutrino = Real(2) * column[DENSITY_NEUTRINO];
        const Real photon_flux = column[FLUX_PHOTON] * inverse_k, neutrino_flux = column[FLUX_NEUTRINO] * inverse_k;
        const Real pressure = k * column[SOUND_SPEED2] * inverse_shift;
        Real (&border)[4][4] = factor.border;
        // H, from the energy constraint
        border[0][0] = Real(1) + (cdm + baryon) * inverse_shift - photon * FH[0] - neutrino * NH[0];
        border[0][1] = -curvature - photon * FE[0] - neutrino * NE[0];
        border[0][2] = -photon * FP[0];
        border[0][3] = Real(2) * baryon * wavenumber * inverse_shift - photon * FV[0];
        // E, from the momentum constraint
        border[1][0] = -photon_flux * FH[1] - neutrino_flux * NH[1];
        border[1][1] = Real(1) - photon_flux * FE[1] - neutrino_flux * NE[1];
        border[1][2] = -photon_flux * FP[1];
        border[1][3] = -column[FLUX_BARYON] * inverse_k - photon_flux * FV[1];
        // polarization source
        border[2][0] = -FH[2];
        border[2][1] = -FE[2];
        border[2][2] = Real(1) - FP[2] - GP[0] - GP[2];
        border[2][3] = -FV[2];
        // Baryon velocity. The scattering term is the one of the photon dipole, so that adding the two equations removes it: without
        // this, tight coupling is a difference of large numbers.
        const Real inertia = Real(0.75) * column[DRAG] / scattering, third = Real(1. / 3.) * wavenumber;
        border[3][0] = inertia * (shift * FH[1] - third * (FH[0] - Real(2) * FH[2])) + Real(0.5) * pressure;
        border[3][1] = inertia * (shift * FE[1] - third * (FE[0] - Real(2) * FE[2]));
        border[3][2] = inertia * (shift * FP[1] - third * (FP[0] - Real(2) * FP[2]));
        border[3][3] = inertia * (shift * FV[1] - third * (FV[0] - Real(2) * FV[2])) + shift + Real(1) + pressure * wavenumber;
        invert(border);
    }

    HOSTDEVICE static void solve(Real k, const Real *column, const Factor &factor, const Real *rhs, Real *z) {
        Real *F = z + PHOTON, *G = z + POLARIZATION, *N = z + NEUTRINO;
        factor.photon.eliminate(rhs + PHOTON, F);
        factor.polarization.eliminate(rhs + POLARIZATION, G);
        factor.neutrino.eliminate(rhs + NEUTRINO, N);
        const Real F0 = F[0], F1 = F[1] + factor.photon.link[1] * F0, F2 = F[2] + factor.photon.link[2] * F1;
        const Real G0 = G[0], G1 = G[1] + factor.polarization.link[1] * G0, G2 = G[2] + factor.polarization.link[2] * G1;
        const Real N0 = N[0], N1 = N[1] + factor.neutrino.link[1] * N0;
        const Real inverse_shift = factor.inverse_shift, wavenumber = k * column[INVERSE_RATE], scattering = column[SCATTERING];
        const Real source[4] = {
            Real(2) * (inverse_shift * (k * k * column[INVERSE_RATE2] * rhs[ETA] + column[DENSITY_CDM] * rhs[CDM] + column[DENSITY_BARYON] * rhs[BARYON])
                       + column[DENSITY_PHOTON] * F0 + column[DENSITY_NEUTRINO] * N0),
            (column[FLUX_PHOTON] * F1 + column[FLUX_NEUTRINO] * N1) / k,
            F2 + G0 + G2,
            rhs[VELOCITY] + Real(0.75) * column[DRAG] * F1 + k * column[SOUND_SPEED2] * inverse_shift * rhs[BARYON]};
        Real global[4];
        UNROLL
        for (int row = 0; row < 4; row++) {
            const Real *border = factor.border[row];
            global[row] = border[0] * source[0] + border[1] * source[1] + border[2] * source[2] + border[3] * source[3];
        }
        const Real H = global[0], E = global[1], P = scattering * global[2], velocity = global[3];
        z[ETA] = inverse_shift * (rhs[ETA] + E);
        z[CDM] = inverse_shift * (rhs[CDM] - Real(0.5) * H);
        z[BARYON] = inverse_shift * (rhs[BARYON] - wavenumber * velocity - Real(0.5) * H);
        z[VELOCITY] = velocity;
        factor.photon.add_sources(-Real(2. / 3.) * H, Real(4. / 3.) * scattering * velocity, SHEAR_H * H + SHEAR_E * E + Real(0.1) * P, F);
        factor.polarization.add_sources(Real(0.5) * P, Real(0), Real(0.1) * P, G);
        factor.neutrino.add_sources(-Real(2. / 3.) * H, Real(0), NEUTRINO_SHEAR_H * H + NEUTRINO_SHEAR_E * E, N);
        factor.photon.substitute(F);
        factor.polarization.substitute(G);
        factor.neutrino.substitute(N);
    }
};

// Radiation streaming: photons and neutrinos oscillate too fast to matter, and only their mean velocity, -h' / 2, is kept.
template <typename RealType>
struct Streaming {
    using Real = RealType;
    static constexpr int SIZE = NCORE, SIZE_PHOTON = 0, SIZE_POLARIZATION = 0, SIZE_NEUTRINO = 0;

    struct Factor {
        Real inverse_shift, border[3][3];
    };

    HOSTDEVICE static Real metric_rate(Real k, const Real *column, const Real *y) {
        return Real(2) * (k * k * column[INVERSE_RATE2] * y[ETA] + column[DENSITY_CDM] * y[CDM] + column[DENSITY_BARYON] * y[BARYON]);
    }

    HOSTDEVICE static void derivative(Real k, const Real *column, Real unit, const Real *y, Real *out) {
        const Real H = metric_rate(k, column, y);
        out[ETA] = column[FLUX_BARYON] * y[VELOCITY] / k - Real(2. / 3.) * column[RADIATION] / (k * k) * H;
        out[CDM] = -Real(0.5) * H;
        out[BARYON] = -k * column[INVERSE_RATE] * y[VELOCITY] - Real(0.5) * H;
        out[VELOCITY] = -unit * y[VELOCITY] + k * column[SOUND_SPEED2] * y[BARYON] - column[DRAG] * y[VELOCITY]
                        - Real(0.5) * column[DRAG_CONFORMAL] / k * H;
    }

    // (dA / dln(a)) y, with the product rule for the terms where the streaming velocity multiplies a column.
    HOSTDEVICE static void drift(Real k, const Real *column, const Real *slope, const Real *y, Real *out) {
        const Real H = metric_rate(k, column, y), slope_H = metric_rate(k, slope, y);
        out[ETA] = slope[FLUX_BARYON] * y[VELOCITY] / k - Real(2. / 3.) / (k * k) * (slope[RADIATION] * H + column[RADIATION] * slope_H);
        out[CDM] = -Real(0.5) * slope_H;
        out[BARYON] = -k * slope[INVERSE_RATE] * y[VELOCITY] - Real(0.5) * slope_H;
        out[VELOCITY] = k * slope[SOUND_SPEED2] * y[BARYON] - slope[DRAG] * y[VELOCITY]
                        - Real(0.5) / k * (slope[DRAG_CONFORMAL] * H + column[DRAG_CONFORMAL] * slope_H);
    }

    HOSTDEVICE static void factorize(Real k, const Real *column, Real shift, Factor &factor) {
        const Real inverse_shift = Real(1) / shift, wavenumber = k * column[INVERSE_RATE], pressure = k * column[SOUND_SPEED2] * inverse_shift;
        factor.inverse_shift = inverse_shift;
        Real (&border)[3][3] = factor.border;
        border[0][0] = Real(1) + (column[DENSITY_CDM] + column[DENSITY_BARYON]) * inverse_shift;
        border[0][1] = -Real(2) * k * k * column[INVERSE_RATE2] * inverse_shift;
        border[0][2] = Real(2) * column[DENSITY_BARYON] * wavenumber * inverse_shift;
        border[1][0] = Real(2. / 3.) * column[RADIATION] / (k * k);
        border[1][1] = Real(1);
        border[1][2] = -column[FLUX_BARYON] / k;
        border[2][0] = Real(0.5) * pressure + Real(0.5) * column[DRAG_CONFORMAL] / k;
        border[2][1] = Real(0);
        border[2][2] = shift + Real(1) + column[DRAG] + pressure * wavenumber;
        invert(border);
    }

    HOSTDEVICE static void solve(Real k, const Real *column, const Factor &factor, const Real *rhs, Real *z) {
        const Real inverse_shift = factor.inverse_shift;
        const Real source[3] = {
            Real(2) * inverse_shift * (k * k * column[INVERSE_RATE2] * rhs[ETA] + column[DENSITY_CDM] * rhs[CDM] + column[DENSITY_BARYON] * rhs[BARYON]),
            Real(0), rhs[VELOCITY] + k * column[SOUND_SPEED2] * inverse_shift * rhs[BARYON]};
        Real global[3];
        UNROLL
        for (int row = 0; row < 3; row++) global[row] = factor.border[row][0] * source[0] + factor.border[row][2] * source[2];
        z[ETA] = inverse_shift * (rhs[ETA] + global[1]);
        z[CDM] = inverse_shift * (rhs[CDM] - Real(0.5) * global[0]);
        z[BARYON] = inverse_shift * (rhs[BARYON] - k * column[INVERSE_RATE] * global[2] - Real(0.5) * global[0]);
        z[VELOCITY] = global[2];
    }
};

}  // namespace boltzax
