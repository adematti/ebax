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
#define UNROLL _Pragma("GCC unroll 256")
#define ELEMENTWISE _Pragma("omp simd")
#define UNROLL_STAGES _Pragma("GCC unroll 1")
#endif

namespace ebax {

// operation.run<FIRST>(), operation.run<FIRST + 1>(), ..., operation.run<LAST - 1>(): a loop whose index is a constant for the compiler.
template <int FIRST, int LAST, class Operation>
HOSTDEVICE void repeat(const Operation &operation) {
    if constexpr (LAST - FIRST == 1) operation.template run<FIRST>();
    else if constexpr (LAST > FIRST) {
        constexpr int MIDDLE = (FIRST + LAST) / 2;
        repeat<FIRST, MIDDLE>(operation);
        repeat<MIDDLE, LAST>(operation);
    }
}

template <int SIZE, typename Real>
HOSTDEVICE void set_zero(Real *out) {
    UNROLL
    for (int i = 0; i < SIZE; i++) out[i] = Real(0);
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

}  // namespace ebax
