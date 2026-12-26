// CUDA backend: one thread per wavenumber, or per cosmology for recombination. The kernels run on the stream of JAX.
#include <string>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include "ebax/calls.h"

namespace py = pybind11;
using namespace ebax;

static ffi::Error status(cudaError_t error) {
    return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(error));
}

template <int DOUBLE_PHASES, typename Stored>
__global__ void perturbations_kernel(PerturbationsCall<Stored> call) {
    const size_t item = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (item < call.size()) call.template run<DOUBLE_PHASES>(item);
}

__global__ void recombination_kernel(RecombinationCall call) {
    const size_t item = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (item < call.size()) call.run(item);
}

template <typename Stored, int DOUBLE_PHASES>
static ffi::Error perturbations(cudaStream_t stream, ffi::Buffer<ffi::F64> k, ffi::Buffer<DTYPE<Stored>> values, ffi::Buffer<DTYPE<Stored>> slopes,
                                ffi::Buffer<ffi::F64> x_start, ffi::Buffer<ffi::F64> initial, ffi::Buffer<ffi::F64> step_ends,
                                ffi::Buffer<ffi::S32> phase_ends, ffi::ResultBuffer<DTYPE<Stored>> output, double start, double spacing) {
    PerturbationsCall<Stored> call;
    const ffi::Error error = make_call<Stored>(k, values, slopes, x_start, initial, step_ends, phase_ends, output, start, spacing, call);
    if (error.failure()) return error;
    const int threads_per_block = call.nbatch > 1 ? 32 : 8;  // fastest on an A100
    perturbations_kernel<DOUBLE_PHASES, Stored><<<(call.size() + threads_per_block - 1) / threads_per_block, threads_per_block, 0, stream>>>(call);
    return status(cudaGetLastError());
}

static ffi::Error recombination_history(cudaStream_t stream, ffi::Buffer<ffi::F64> parameters, ffi::Buffer<ffi::F64> aH, ffi::Buffer<ffi::F64> step_ends,
                                        ffi::ResultBuffer<ffi::F64> output, double start, double spacing) {
    RecombinationCall call;
    const ffi::Error error = make_call(parameters, aH, step_ends, output, start, spacing, call);
    if (error.failure()) return error;
    const int threads_per_block = 32;
    recombination_kernel<<<(call.size() + threads_per_block - 1) / threads_per_block, threads_per_block, 0, stream>>>(call);
    return status(cudaGetLastError());
}

constexpr auto perturbations_standard = &perturbations<float, 1>;  // double precision in the first phase, tight coupling
constexpr auto perturbations_double = &perturbations<double, 0>;

XLA_FFI_DEFINE_HANDLER_SYMBOL(perturbations_standard_handler, perturbations_standard, EBAX_BIND_PERTURBATIONS(float, .Ctx<ffi::PlatformStream<cudaStream_t>>()));
XLA_FFI_DEFINE_HANDLER_SYMBOL(perturbations_double_handler, perturbations_double, EBAX_BIND_PERTURBATIONS(double, .Ctx<ffi::PlatformStream<cudaStream_t>>()));
XLA_FFI_DEFINE_HANDLER_SYMBOL(recombination_handler, recombination_history, EBAX_BIND_RECOMBINATION(.Ctx<ffi::PlatformStream<cudaStream_t>>()));

PYBIND11_MODULE(cuda, module) {
    module.def("perturbations_standard", []() {return py::capsule(reinterpret_cast<void *>(perturbations_standard_handler));});
    module.def("perturbations_double", []() {return py::capsule(reinterpret_cast<void *>(perturbations_double_handler));});
    module.def("recombination", []() {return py::capsule(reinterpret_cast<void *>(recombination_handler));});
}
