#pragma once
// Code shared by the CPU and CUDA backends: everything marked HOSTDEVICE is compiled for both.

#ifdef __CUDACC__
#define HOSTDEVICE __host__ __device__ __forceinline__
#define HOSTDEVICE_CALL __host__ __device__ __noinline__  // for large functions called from several places
#else
#define HOSTDEVICE inline __attribute__((always_inline))
#define HOSTDEVICE_CALL inline
#endif

// UNROLL is for loops whose body simplifies when the index is known. ELEMENTWISE is for the same operation on each variable. UNROLL_STAGES is for the
// loops over the stages of a step: unrolled on a GPU, where the arrays then become registers, but not on a CPU.
#if defined(__CUDA_ARCH__)
#define UNROLL _Pragma("unroll")
#define ELEMENTWISE _Pragma("unroll")
#define UNROLL_STAGES _Pragma("unroll")
#elif defined(__CUDACC__)  // host pass of nvcc, whose code is not used
#define UNROLL
#define ELEMENTWISE
#define UNROLL_STAGES
#else
#define UNROLL _Pragma("GCC unroll 64")
#define ELEMENTWISE _Pragma("omp simd")
#define UNROLL_STAGES _Pragma("GCC unroll 1")
#endif

namespace ebax {

// Functions of ln(a) that enter the coefficients of the linear system. aH is the conformal Hubble rate in 1/Mpc, and
// g_x = 4 pi G a^2 rho_x in 1/Mpc^2.
enum Column {
    INVERSE_RATE,        // 1 / aH
    INVERSE_RATE2,       // 1 / aH^2
    SCATTERING,          // kappa' / aH
    INVERSE_TAU,         // 1 / (aH tau)
    SOUND_SPEED2,        // c_b^2 / aH
    DENSITY_CDM,         // g_c / aH^2
    DENSITY_BARYON,
    DENSITY_PHOTON,
    DENSITY_NEUTRINO,
    FLUX_BARYON,         // g_b / aH
    FLUX_PHOTON,
    FLUX_NEUTRINO,
    DRAG,                // R kappa' / aH, R = 4 rho_g / (3 rho_b)
    RADIATION,           // g_g + g_nu
    DRAG_CONFORMAL,      // R kappa'
    NCOLUMNS,
    UNIT = NCOLUMNS      // stands for a column equal to 1, which is not in the table
};

// The equations depend on the wavenumber k only through products of a column and a power of k, called rates.
HOSTDEVICE constexpr int wavenumber_power(int column) {
    switch (column) {
        case INVERSE_RATE: case SOUND_SPEED2: return 1;
        case INVERSE_RATE2: return 2;
        case FLUX_BARYON: case FLUX_PHOTON: case FLUX_NEUTRINO: case DRAG_CONFORMAL: return -1;
        case RADIATION: return -2;
        default: return 0;
    }
}

template <typename Real>
struct Wavenumber {
    Real powers[5];  // from k^-2 to k^2

    HOSTDEVICE explicit Wavenumber(double k) : powers{Real(1. / (k * k)), Real(1. / k), Real(1), Real(k), Real(k * k)} {}
    HOSTDEVICE Real scale(int column) const {return powers[2 + wavenumber_power(column)];}
};

// Table of the columns on a uniform grid of ln(a), with their derivatives with respect to ln(a).
template <typename Stored>
struct Table {
    const Stored *values, *slopes;
    double start, spacing;
    int size;

    // Row before x, and position of x between this row and the next one
    template <typename Real>
    HOSTDEVICE int locate(double x, Real &fraction) const {
        const double position = (x - start) / spacing;
        int index = (int) position;
        index = index < 0 ? 0 : (index > size - 2 ? size - 2 : index);
        fraction = (Real) (position - index);
        return index;
    }
};

// Rates at x, or their slopes: rows is table.values or table.slopes.
template <typename Stored, typename Real>
HOSTDEVICE void interpolate(const Stored *rows, const Table<Stored> &table, const Wavenumber<Real> &wavenumber, double x, Real *rate) {
    Real fraction;
    const Stored *row = rows + table.locate(x, fraction) * NCOLUMNS;
    UNROLL
    for (int column = 0; column < NCOLUMNS; column++)
        rate[column] = wavenumber.scale(column) * (Real(row[column]) + fraction * Real(row[column + NCOLUMNS] - row[column]));
}

// *target += value, for a target shared by several threads
template <typename Real>
HOSTDEVICE void add_shared(Real *target, Real value) {
#if defined(__CUDA_ARCH__)
    atomicAdd(target, value);
#else
    #pragma omp atomic
    *target += value;
#endif
}

// Transpose of interpolate: rows_bar += its transpose applied to rate_bar
template <typename Stored, typename Real>
HOSTDEVICE void interpolate_adjoint(Stored *rows_bar, const Table<Stored> &table, const Wavenumber<Real> &wavenumber, double x, const Real *rate_bar) {
    Real fraction;
    Stored *row = rows_bar + table.locate(x, fraction) * NCOLUMNS;
    UNROLL
    for (int column = 0; column < NCOLUMNS; column++) {
        const Real value = wavenumber.scale(column) * rate_bar[column];
        add_shared(row + column, Stored((Real(1) - fraction) * value));
        add_shared(row + column + NCOLUMNS, Stored(fraction * value));
    }
}

}  // namespace ebax
