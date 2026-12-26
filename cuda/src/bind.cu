// CUDA backend: one thread per wavenumber.
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "boltzax/integrate.h"

namespace py = pybind11;
using namespace boltzax;

template <typename T> using Array = py::array_t<T, py::array::c_style>;

static void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(error));
}

template <typename T>
struct DeviceArray {
    T *data = nullptr;
    size_t size;
    explicit DeviceArray(size_t size) : size(size) {check(cudaMalloc(&data, size * sizeof(T)));}
    explicit DeviceArray(const Array<T> &host) : DeviceArray((size_t) host.size()) {check(cudaMemcpy(data, host.data(), size * sizeof(T), cudaMemcpyHostToDevice));}
    DeviceArray(const DeviceArray &) = delete;
    ~DeviceArray() {cudaFree(data);}
};

template <typename Real, int DOUBLE_PHASES>
__global__ void integrate_kernel(int nmodes, int max_steps, const double *k, Table<Real> table, const double *x_start, const double *initial,
                                 const double *step_ends, const int *phase_ends, Real *output) {
    // the largest wavenumbers, which take the most steps, start first
    const int imode = nmodes - 1 - (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (imode < 0) return;
    integrate_mode<DOUBLE_PHASES>(k[imode], table, x_start[imode], initial + imode * STATE_SIZE, step_ends + imode * max_steps,
                         phase_ends + imode * NPHASES, output + (size_t) imode * (max_steps + 1) * NOUTPUTS);
}

// Returns the output and the time of each repetition of the kernel in ms, transfers excluded.
template <typename Real, int DOUBLE_PHASES>
static py::tuple integrate(const Array<double> &k, const Array<Real> &values, const Array<Real> &slopes, double start, double spacing,
                           const Array<double> &x_start, const Array<double> &initial, const Array<double> &step_ends, const Array<int> &phase_ends,
                           int threads_per_block, int nrepeats) {
    const int nmodes = k.shape(0), max_steps = step_ends.shape(1);
    DeviceArray<Real> device_values(values), device_slopes(slopes);
    DeviceArray<double> device_k(k), device_initial(initial), device_x(x_start), device_ends(step_ends);
    DeviceArray<int> device_phases(phase_ends);
    Array<Real> output({(size_t) nmodes, (size_t) max_steps + 1, (size_t) NOUTPUTS});
    DeviceArray<Real> device_output((size_t) output.size());
    check(cudaMemset(device_output.data, 0, device_output.size * sizeof(Real)));
    const Table<Real> table = {device_values.data, device_slopes.data, start, spacing, (int) values.shape(0)};
    std::vector<double> timings;
    for (int irepeat = 0; irepeat < nrepeats; irepeat++) {
        check(cudaDeviceSynchronize());
        const auto begin = std::chrono::steady_clock::now();
        integrate_kernel<Real, DOUBLE_PHASES><<<(nmodes + threads_per_block - 1) / threads_per_block, threads_per_block>>>(
            nmodes, max_steps, device_k.data, table, device_x.data, device_initial.data, device_ends.data, device_phases.data, device_output.data);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        timings.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
    }
    check(cudaMemcpy(output.mutable_data(), device_output.data, device_output.size * sizeof(Real), cudaMemcpyDeviceToHost));
    return py::make_tuple(output, timings);
}

PYBIND11_MODULE(cuda, module) {
    module.def("integrate_double", &integrate<double, 0>, "Integrate on given steps, in double precision.");
    module.def("integrate_float", &integrate<float, 1>, "Integrate on given steps, in single precision except for the first phase, tight coupling.");
}
