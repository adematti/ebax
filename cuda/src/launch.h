#pragma once
// The kernels run on the stream of JAX.
#include <string>
#include <cuda_runtime.h>
#include "ebax/calls.h"

#define EBAX_STREAM .Ctx<ebax::ffi::PlatformStream<cudaStream_t>>()

namespace ebax {

// Runs work(item) for each item, with one thread per item
template <class Work>
__global__ void work_kernel(Work work, size_t size) {
    const size_t item = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (item < size) work(item);
}

template <class Work>
ffi::Error launch(cudaStream_t stream, size_t size, int threads_per_block, Work work) {
    work_kernel<<<(size + threads_per_block - 1) / threads_per_block, threads_per_block, 0, stream>>>(work, size);
    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(error));
}

// Sets an array to 0, before threads add to it
template <typename Element>
void clear(cudaStream_t stream, Output<Element> output) {cudaMemsetAsync(output->typed_data(), 0, output->element_count() * sizeof(Element), stream);}

// One thread per wavenumber. The number of threads per block is the fastest on an A100.
template <int DOUBLE_PHASES, class Call>
struct WavenumberWork {
    Call call;
    __device__ __forceinline__ void operator()(size_t item) const {call.template run<DOUBLE_PHASES>(item);}
};

template <int DOUBLE_PHASES, class Call>
ffi::Error launch_wavenumbers(cudaStream_t stream, const Call &call) {
    return launch(stream, call.size(), call.inputs.nbatch > 1 ? 32 : 8, WavenumberWork<DOUBLE_PHASES, Call>{call});
}

}  // namespace ebax
