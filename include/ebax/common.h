#pragma once
// Code shared by the CPU and CUDA backends: everything marked HOSTDEVICE is compiled for both.

#ifdef __CUDACC__
#define HOSTDEVICE __host__ __device__ __forceinline__
#define HOSTDEVICE_CALL __host__ __device__ __noinline__  // for large functions called from several places
#else
#define HOSTDEVICE inline __attribute__((always_inline))
#define HOSTDEVICE_CALL inline
#endif

#if defined(__CUDA_ARCH__)
#define UNROLL _Pragma("unroll")
#elif defined(__CUDACC__)  // host pass of nvcc, whose code is not used
#define UNROLL
#else
#define UNROLL _Pragma("GCC unroll 64")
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
    NCOLUMNS
};

// Table of the columns on a uniform grid of ln(a), with their derivatives with respect to ln(a).
template <typename Stored>
struct Table {
    const Stored *values, *slopes;
    double start, spacing;
    int size;
};

template <typename Stored, typename Real>
HOSTDEVICE void interpolate(const Stored *rows, const Table<Stored> &table, double x, Real *out) {
    const double position = (x - table.start) / table.spacing;
    int index = (int) position;
    index = index < 0 ? 0 : (index > table.size - 2 ? table.size - 2 : index);
    const Real fraction = (Real) (position - index);
    const Stored *row = rows + index * NCOLUMNS;
    UNROLL
    for (int column = 0; column < NCOLUMNS; column++) out[column] = Real(row[column]) + fraction * Real(row[column + NCOLUMNS] - row[column]);
}

}  // namespace ebax
