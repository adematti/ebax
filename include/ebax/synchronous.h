#pragma once
// Scalar perturbations in the synchronous gauge (Ma & Bertschinger 1995), for cdm, baryons, photons and massless neutrinos.
//
// The system is linear, dy / dln(a) = A(ln(a), k) y. Each hierarchy of multipoles is a tridiagonal chain, and chains talk to each
// other only through a few sums: H = dh / dln(a), E = deta / dln(a), the polarization source P = F_2 + G_0 + G_2 and the slip between
// baryons and photons. A solve with (shift - A) therefore eliminates each chain, solves a small dense system for H, E, P and the baryon
// velocity, and substitutes them back.
//
// Each system declares its equations, see linear.h, and how to solve with (shift - A) and with its transpose.
//
// State: eta, delta_c, delta_b, theta_b / k, then photon temperature F_l, polarization G_l and neutrinos N_l.
#include "linear.h"

namespace ebax {

enum State {ETA, CDM, BARYON, VELOCITY, NCORE};

template <typename Real, int LMAX>
struct Chain {
    static constexpr int SIZE = LMAX + 1;
    // (shift - A) z = r becomes z_l = a_l + link_l z_{l - 1}, with a_l = gain_l r_l - above_l a_{l + 1}
    Real gain[SIZE], link[SIZE], above[SIZE];

    HOSTDEVICE static constexpr Real below(int l) {return l == LMAX ? Real(1) : Real(l) / Real(2 * l + 1);}
    HOSTDEVICE static constexpr Real beyond(int l) {return Real(l + 1) / Real(2 * l + 1);}

    // Free streaming of the multipoles that start at the variable FIRST, cut at LMAX as in Ma & Bertschinger, eq. 51.
    template <int FIRST, class Term>
    HOSTDEVICE static void streaming(const Term &term) {
        UNROLL
        for (int l = 0; l <= LMAX; l++) {
            if (l > 0) term(FIRST + l, INVERSE_RATE, below(l), FIRST + l - 1);
            if (l < LMAX) term(FIRST + l, INVERSE_RATE, -beyond(l), FIRST + l + 1);
        }
        term(FIRST + LMAX, INVERSE_TAU, -Real(LMAX + 1), FIRST + LMAX);
    }

    // Damping by scattering, from the multipole LOWEST on.
    template <int FIRST, int LOWEST, class Term>
    HOSTDEVICE static void damping(const Term &term) {
        UNROLL
        for (int l = LOWEST; l <= LMAX; l++) term(FIRST + l, SCATTERING, -Real(1), FIRST + l);
    }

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

    // In place
    HOSTDEVICE void eliminate_adjoint(Real *z) const {
        UNROLL
        for (int l = 0; l < LMAX; l++) {
            z[l + 1] -= above[l] * z[l];
            z[l] *= gain[l];
        }
        z[LMAX] *= gain[LMAX];
    }

    // Change of the first pass due to sources in the monopole, dipole and quadrupole.
    HOSTDEVICE void add_sources(Real source0, Real source1, Real source2, Real *z) const {
        const Real change2 = gain[2] * source2;
        const Real change1 = gain[1] * source1 - above[1] * change2;
        z[0] += gain[0] * source0 - above[0] * change1;
        z[1] += change1;
        z[2] += change2;
    }

    HOSTDEVICE void add_sources_adjoint(const Real *z, Real *source) const {
        const Real change1 = z[1] - above[0] * z[0];
        const Real change2 = z[2] - above[1] * change1;
        source[0] = gain[0] * z[0];
        source[1] = gain[1] * change1;
        source[2] = gain[2] * change2;
    }

    // Second pass, from the monopole up to l = LAST.
    template <int LAST = LMAX>
    HOSTDEVICE void substitute(Real *z) const {
        UNROLL
        for (int l = 1; l <= LAST; l++) z[l] += link[l] * z[l - 1];
    }

    template <int LAST = LMAX>
    HOSTDEVICE void substitute_adjoint(Real *z) const {
        UNROLL
        for (int l = LAST; l >= 1; l--) z[l - 1] += link[l] * z[l];
    }

    HOSTDEVICE void respond(Real source0, Real source1, Real source2, Real *z) const {
        z[0] = z[1] = z[2] = Real(0);
        add_sources(source0, source1, source2, z);
        substitute<2>(z);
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
    static constexpr int H = SIZE, E = SIZE + 1, P = SIZE + 2, SLIP = SIZE + 3, NSUMS = 4;
    static constexpr bool FLUID = LNEUTRINO == 2;
    static constexpr Real SHEAR_H = Real(4. / 15.), SHEAR_E = Real(8. / 5.);
    static constexpr Real NEUTRINO_SHEAR_H = FLUID ? Real(2. / 3.) : SHEAR_H, NEUTRINO_SHEAR_E = FLUID ? Real(0) : SHEAR_E;

    using PhotonChain = Chain<Real, LPHOTON>;
    using PolarizationChain = Chain<Real, LPOLARIZATION>;
    using NeutrinoChain = Chain<Real, LNEUTRINO>;

    struct Factor {
        PhotonChain photon;
        PolarizationChain polarization;
        NeutrinoChain neutrino;
        Real inverse_shift, border[4][4];
    };

    template <class Term>
    HOSTDEVICE static void sums(const Term &term) {
        term(H, INVERSE_RATE2, Real(2), ETA);
        term(H, DENSITY_CDM, Real(2), CDM);
        term(H, DENSITY_BARYON, Real(2), BARYON);
        term(H, DENSITY_PHOTON, Real(2), PHOTON);
        term(H, DENSITY_NEUTRINO, Real(2), NEUTRINO);
        term(E, FLUX_BARYON, Real(1), VELOCITY);
        term(E, FLUX_PHOTON, Real(1), PHOTON + 1);
        term(E, FLUX_NEUTRINO, Real(1), NEUTRINO + 1);
        term(P, UNIT, Real(1), PHOTON + 2);
        term(P, UNIT, Real(1), POLARIZATION);
        term(P, UNIT, Real(1), POLARIZATION + 2);
        term(SLIP, UNIT, Real(1), VELOCITY);
        term(SLIP, UNIT, -Real(0.75), PHOTON + 1);
    }

    template <class Term>
    HOSTDEVICE static void equations(const Term &term) {
        term(ETA, UNIT, Real(1), E);
        term(CDM, UNIT, -Real(0.5), H);
        term(BARYON, UNIT, -Real(0.5), H);
        term(BARYON, INVERSE_RATE, -Real(1), VELOCITY);
        term(VELOCITY, UNIT, -Real(1), VELOCITY);
        term(VELOCITY, SOUND_SPEED2, Real(1), BARYON);
        term(VELOCITY, DRAG, -Real(1), SLIP);
        PhotonChain::template streaming<PHOTON>(term);
        PhotonChain::template damping<PHOTON, 2>(term);  // scattering conserves the photon density
        term(PHOTON, UNIT, -Real(2. / 3.), H);
        term(PHOTON + 1, SCATTERING, Real(4. / 3.), SLIP);
        term(PHOTON + 2, UNIT, SHEAR_H, H);
        term(PHOTON + 2, UNIT, SHEAR_E, E);
        term(PHOTON + 2, SCATTERING, Real(0.1), P);
        PolarizationChain::template streaming<POLARIZATION>(term);
        PolarizationChain::template damping<POLARIZATION, 0>(term);
        term(POLARIZATION, SCATTERING, Real(0.5), P);
        term(POLARIZATION + 2, SCATTERING, Real(0.1), P);
        NeutrinoChain::template streaming<NEUTRINO>(term);
        term(NEUTRINO, UNIT, -Real(2. / 3.), H);
        term(NEUTRINO + 2, UNIT, NEUTRINO_SHEAR_H, H);
        if constexpr (!FLUID) term(NEUTRINO + 2, UNIT, NEUTRINO_SHEAR_E, E);
    }

    HOSTDEVICE static void factorize(const Real *rate, Real shift, Factor &factor) {
        const Real wavenumber = rate[INVERSE_RATE], scattering = rate[SCATTERING];
        const Real inverse_shift = Real(1) / shift;
        factor.inverse_shift = inverse_shift;
        factor.photon.factorize(wavenumber, shift + scattering, rate[INVERSE_TAU]);
        // the photon monopole does not scatter
        factor.photon.gain[0] = Real(1) / (shift + wavenumber * factor.photon.link[1]);
        factor.photon.above[0] = wavenumber * factor.photon.gain[0];
        factor.polarization.factorize(wavenumber, shift + scattering, rate[INVERSE_TAU]);
        factor.neutrino.factorize(wavenumber, shift, rate[INVERSE_TAU]);

        // Multipoles 0, 1, 2 of each chain for a unit value of each global quantity.
        Real FH[3], FE[3], FP[3], FV[3], GP[3], NH[3], NE[3];
        factor.photon.respond(-Real(2. / 3.), Real(0), SHEAR_H, FH);
        factor.photon.respond(Real(0), Real(0), SHEAR_E, FE);
        factor.photon.respond(Real(0), Real(0), Real(0.1) * scattering, FP);
        factor.photon.respond(Real(0), Real(4. / 3.) * scattering, Real(0), FV);
        factor.polarization.respond(Real(0.5) * scattering, Real(0), Real(0.1) * scattering, GP);
        factor.neutrino.respond(-Real(2. / 3.), Real(0), NEUTRINO_SHEAR_H, NH);
        factor.neutrino.respond(Real(0), Real(0), NEUTRINO_SHEAR_E, NE);

        const Real curvature = Real(2) * rate[INVERSE_RATE2] * inverse_shift;
        const Real cdm = rate[DENSITY_CDM], baryon = rate[DENSITY_BARYON];
        const Real photon = Real(2) * rate[DENSITY_PHOTON], neutrino = Real(2) * rate[DENSITY_NEUTRINO];
        const Real photon_flux = rate[FLUX_PHOTON], neutrino_flux = rate[FLUX_NEUTRINO];
        const Real pressure = rate[SOUND_SPEED2] * inverse_shift;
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
        border[1][3] = -rate[FLUX_BARYON] - photon_flux * FV[1];
        // polarization source
        border[2][0] = -FH[2];
        border[2][1] = -FE[2];
        border[2][2] = Real(1) - FP[2] - GP[0] - GP[2];
        border[2][3] = -FV[2];
        // Baryon velocity. The scattering term is the one of the photon dipole, so that adding the two equations removes it: without
        // this, tight coupling is a difference of large numbers.
        const Real inertia = Real(0.75) * rate[DRAG] / scattering, third = Real(1. / 3.) * wavenumber;
        border[3][0] = inertia * (shift * FH[1] - third * (FH[0] - Real(2) * FH[2])) + Real(0.5) * pressure;
        border[3][1] = inertia * (shift * FE[1] - third * (FE[0] - Real(2) * FE[2]));
        border[3][2] = inertia * (shift * FP[1] - third * (FP[0] - Real(2) * FP[2]));
        border[3][3] = inertia * (shift * FV[1] - third * (FV[0] - Real(2) * FV[2])) + shift + Real(1) + pressure * wavenumber;
        invert(border);
    }

    // (shift - A) z = rhs
    HOSTDEVICE static void solve(const Real *rate, const Factor &factor, const Real *rhs, Real *z) {
        Real *F = z + PHOTON, *G = z + POLARIZATION, *N = z + NEUTRINO;
        factor.photon.eliminate(rhs + PHOTON, F);
        factor.polarization.eliminate(rhs + POLARIZATION, G);
        factor.neutrino.eliminate(rhs + NEUTRINO, N);
        Real lowF[3] = {F[0], F[1], F[2]}, lowG[3] = {G[0], G[1], G[2]}, lowN[2] = {N[0], N[1]};
        factor.photon.template substitute<2>(lowF);
        factor.polarization.template substitute<2>(lowG);
        factor.neutrino.template substitute<1>(lowN);
        const Real inverse_shift = factor.inverse_shift, scattering = rate[SCATTERING];
        const Real source[4] = {
            Real(2) * (inverse_shift * (rate[INVERSE_RATE2] * rhs[ETA] + rate[DENSITY_CDM] * rhs[CDM] + rate[DENSITY_BARYON] * rhs[BARYON])
                       + rate[DENSITY_PHOTON] * lowF[0] + rate[DENSITY_NEUTRINO] * lowN[0]),
            rate[FLUX_PHOTON] * lowF[1] + rate[FLUX_NEUTRINO] * lowN[1],
            lowF[2] + lowG[0] + lowG[2],
            rhs[VELOCITY] + Real(0.75) * rate[DRAG] * lowF[1] + rate[SOUND_SPEED2] * inverse_shift * rhs[BARYON]};
        Real global[4];
        UNROLL
        for (int row = 0; row < 4; row++) {
            const Real *border = factor.border[row];
            global[row] = border[0] * source[0] + border[1] * source[1] + border[2] * source[2] + border[3] * source[3];
        }
        const Real sum_H = global[0], sum_E = global[1], sum_P = scattering * global[2], velocity = global[3];
        z[ETA] = inverse_shift * (rhs[ETA] + sum_E);
        z[CDM] = inverse_shift * (rhs[CDM] - Real(0.5) * sum_H);
        z[BARYON] = inverse_shift * (rhs[BARYON] - rate[INVERSE_RATE] * velocity - Real(0.5) * sum_H);
        z[VELOCITY] = velocity;
        factor.photon.add_sources(-Real(2. / 3.) * sum_H, Real(4. / 3.) * scattering * velocity, SHEAR_H * sum_H + SHEAR_E * sum_E + Real(0.1) * sum_P, F);
        factor.polarization.add_sources(Real(0.5) * sum_P, Real(0), Real(0.1) * sum_P, G);
        factor.neutrino.add_sources(-Real(2. / 3.) * sum_H, Real(0), NEUTRINO_SHEAR_H * sum_H + NEUTRINO_SHEAR_E * sum_E, N);
        factor.photon.substitute(F);
        factor.polarization.substitute(G);
        factor.neutrino.substitute(N);
    }

    // transpose(shift - A) z = rhs: the operations of solve, transposed, from the last one to the first one
    HOSTDEVICE static void solve_adjoint(const Real *rate, const Factor &factor, const Real *rhs, Real *z) {
        Real *F = z + PHOTON, *G = z + POLARIZATION, *N = z + NEUTRINO;
        UNROLL
        for (int i = PHOTON; i < SIZE; i++) z[i] = rhs[i];
        factor.photon.substitute_adjoint(F);
        factor.polarization.substitute_adjoint(G);
        factor.neutrino.substitute_adjoint(N);
        Real sourceF[3], sourceG[3], sourceN[3];
        factor.photon.add_sources_adjoint(F, sourceF);
        factor.polarization.add_sources_adjoint(G, sourceG);
        factor.neutrino.add_sources_adjoint(N, sourceN);
        const Real inverse_shift = factor.inverse_shift, scattering = rate[SCATTERING];
        const Real global[4] = {
            -Real(2. / 3.) * (sourceF[0] + sourceN[0]) + SHEAR_H * sourceF[2] + NEUTRINO_SHEAR_H * sourceN[2] - Real(0.5) * inverse_shift * (rhs[CDM] + rhs[BARYON]),
            SHEAR_E * sourceF[2] + NEUTRINO_SHEAR_E * sourceN[2] + inverse_shift * rhs[ETA],
            scattering * (Real(0.1) * (sourceF[2] + sourceG[2]) + Real(0.5) * sourceG[0]),
            Real(4. / 3.) * scattering * sourceF[1] - inverse_shift * rate[INVERSE_RATE] * rhs[BARYON] + rhs[VELOCITY]};
        Real source[4];
        UNROLL
        for (int column = 0; column < 4; column++)
            source[column] = factor.border[0][column] * global[0] + factor.border[1][column] * global[1] + factor.border[2][column] * global[2] + factor.border[3][column] * global[3];
        const Real density = Real(2) * source[0];
        z[ETA] = inverse_shift * (rhs[ETA] + rate[INVERSE_RATE2] * density);
        z[CDM] = inverse_shift * (rhs[CDM] + rate[DENSITY_CDM] * density);
        z[BARYON] = inverse_shift * (rhs[BARYON] + rate[DENSITY_BARYON] * density + rate[SOUND_SPEED2] * source[3]);
        z[VELOCITY] = source[3];
        Real lowF[3] = {rate[DENSITY_PHOTON] * density, rate[FLUX_PHOTON] * source[1] + Real(0.75) * rate[DRAG] * source[3], source[2]};
        Real lowG[3] = {source[2], Real(0), source[2]}, lowN[2] = {rate[DENSITY_NEUTRINO] * density, rate[FLUX_NEUTRINO] * source[1]};
        factor.photon.template substitute_adjoint<2>(lowF);
        factor.polarization.template substitute_adjoint<2>(lowG);
        factor.neutrino.template substitute_adjoint<1>(lowN);
        UNROLL
        for (int l = 0; l < 3; l++) {
            F[l] += lowF[l];
            G[l] += lowG[l];
            if (l < 2) N[l] += lowN[l < 2 ? l : 0];
        }
        factor.photon.eliminate_adjoint(F);
        factor.polarization.eliminate_adjoint(G);
        factor.neutrino.eliminate_adjoint(N);
    }
};

// Radiation streaming: photons and neutrinos oscillate too fast to matter, and only their mean velocity, -h' / 2, is kept.
template <typename RealType>
struct Streaming {
    using Real = RealType;
    static constexpr int SIZE = NCORE, SIZE_PHOTON = 0, SIZE_POLARIZATION = 0, SIZE_NEUTRINO = 0;
    static constexpr int H = SIZE, NSUMS = 1;

    struct Factor {
        Real inverse_shift, border[3][3];
    };

    template <class Term>
    HOSTDEVICE static void sums(const Term &term) {
        term(H, INVERSE_RATE2, Real(2), ETA);
        term(H, DENSITY_CDM, Real(2), CDM);
        term(H, DENSITY_BARYON, Real(2), BARYON);
    }

    template <class Term>
    HOSTDEVICE static void equations(const Term &term) {
        term(ETA, FLUX_BARYON, Real(1), VELOCITY);
        term(ETA, RADIATION, -Real(2. / 3.), H);
        term(CDM, UNIT, -Real(0.5), H);
        term(BARYON, UNIT, -Real(0.5), H);
        term(BARYON, INVERSE_RATE, -Real(1), VELOCITY);
        term(VELOCITY, UNIT, -Real(1), VELOCITY);
        term(VELOCITY, SOUND_SPEED2, Real(1), BARYON);
        term(VELOCITY, DRAG, -Real(1), VELOCITY);
        term(VELOCITY, DRAG_CONFORMAL, -Real(0.5), H);
    }

    HOSTDEVICE static void factorize(const Real *rate, Real shift, Factor &factor) {
        const Real inverse_shift = Real(1) / shift, pressure = rate[SOUND_SPEED2] * inverse_shift;
        factor.inverse_shift = inverse_shift;
        Real (&border)[3][3] = factor.border;
        border[0][0] = Real(1) + (rate[DENSITY_CDM] + rate[DENSITY_BARYON]) * inverse_shift;
        border[0][1] = -Real(2) * rate[INVERSE_RATE2] * inverse_shift;
        border[0][2] = Real(2) * rate[DENSITY_BARYON] * rate[INVERSE_RATE] * inverse_shift;
        border[1][0] = Real(2. / 3.) * rate[RADIATION];
        border[1][1] = Real(1);
        border[1][2] = -rate[FLUX_BARYON];
        border[2][0] = Real(0.5) * pressure + Real(0.5) * rate[DRAG_CONFORMAL];
        border[2][1] = Real(0);
        border[2][2] = shift + Real(1) + rate[DRAG] + pressure * rate[INVERSE_RATE];
        invert(border);
    }

    HOSTDEVICE static void solve(const Real *rate, const Factor &factor, const Real *rhs, Real *z) {
        const Real inverse_shift = factor.inverse_shift;
        const Real source0 = Real(2) * inverse_shift * (rate[INVERSE_RATE2] * rhs[ETA] + rate[DENSITY_CDM] * rhs[CDM] + rate[DENSITY_BARYON] * rhs[BARYON]);
        const Real source2 = rhs[VELOCITY] + rate[SOUND_SPEED2] * inverse_shift * rhs[BARYON];
        Real global[3];
        UNROLL
        for (int row = 0; row < 3; row++) global[row] = factor.border[row][0] * source0 + factor.border[row][2] * source2;
        z[ETA] = inverse_shift * (rhs[ETA] + global[1]);
        z[CDM] = inverse_shift * (rhs[CDM] - Real(0.5) * global[0]);
        z[BARYON] = inverse_shift * (rhs[BARYON] - rate[INVERSE_RATE] * global[2] - Real(0.5) * global[0]);
        z[VELOCITY] = global[2];
    }

    HOSTDEVICE static void solve_adjoint(const Real *rate, const Factor &factor, const Real *rhs, Real *z) {
        const Real inverse_shift = factor.inverse_shift;
        const Real global[3] = {-Real(0.5) * inverse_shift * (rhs[CDM] + rhs[BARYON]), inverse_shift * rhs[ETA], rhs[VELOCITY] - inverse_shift * rate[INVERSE_RATE] * rhs[BARYON]};
        Real source0 = Real(0), source2 = Real(0);
        UNROLL
        for (int row = 0; row < 3; row++) {
            source0 += factor.border[row][0] * global[row];
            source2 += factor.border[row][2] * global[row];
        }
        z[ETA] = inverse_shift * (rhs[ETA] + Real(2) * rate[INVERSE_RATE2] * source0);
        z[CDM] = inverse_shift * (rhs[CDM] + Real(2) * rate[DENSITY_CDM] * source0);
        z[BARYON] = inverse_shift * (rhs[BARYON] + Real(2) * rate[DENSITY_BARYON] * source0 + rate[SOUND_SPEED2] * source2);
        z[VELOCITY] = source2;
    }
};

}  // namespace ebax
