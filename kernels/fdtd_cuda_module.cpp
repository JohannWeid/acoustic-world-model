// pybind11 module of the CUDA kernels; plain C++, the CUDA code is in fdtd_cuda.cu.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <climits>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "fdtd_cuda.h"

namespace py = pybind11;

namespace {

template <class T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

int kernel_id(const std::string& kernel) {
    if (kernel == "naive") return awm_cuda::KERNEL_NAIVE;
    if (kernel == "tiled") return awm_cuda::KERNEL_TILED;
    throw std::invalid_argument("kernel must be 'naive' or 'tiled'");
}

py::array_t<float> run(py::array_t<float, py::array::c_style> p_arr, py::array_t<float, py::array::c_style> q_arr,
                       int n_steps, double lam2, double s, std::int64_t source, std::optional<Array<float>> signal,
                       Array<std::int64_t> receivers, const std::string& kernel) {
    if (p_arr.ndim() != 2 || q_arr.ndim() != 2 || p_arr.shape(0) != q_arr.shape(0) || p_arr.shape(1) != q_arr.shape(1))
        throw std::invalid_argument("p and p_prev must be 2D arrays of the same shape");
    const py::ssize_t ny = p_arr.shape(0), nx = p_arr.shape(1);
    if (ny < 3 || nx < 3) throw std::invalid_argument("the grid needs at least 3 x 3 cells");
    if (ny * nx >= INT_MAX) throw std::invalid_argument("grid too large for 32-bit indices");
    if (n_steps < 0) throw std::invalid_argument("n_steps must be >= 0");
    const py::ssize_t cells = ny * nx;
    if (source >= cells) throw std::invalid_argument("source outside the grid");
    if (signal && source < 0) throw std::invalid_argument("a signal needs a source");
    if (signal && signal->size() < n_steps) throw std::invalid_argument("signal shorter than n_steps");
    const int id = kernel_id(kernel);
    std::vector<int> rec(static_cast<size_t>(receivers.size()));
    for (py::ssize_t r = 0; r < receivers.size(); ++r) {
        const std::int64_t k = receivers.data()[r];
        if (k < 0 || k >= cells) throw std::invalid_argument("receiver outside the grid");
        rec[static_cast<size_t>(r)] = static_cast<int>(k);
    }
    // The same float32 coefficients as the C++ kernel.
    const float d = static_cast<float>(2.0 * s / (1.0 + s));
    const float c = static_cast<float>(lam2 / (1.0 + s));
    float* p = p_arr.mutable_data();
    float* q = q_arr.mutable_data();
    py::array_t<float> traces({static_cast<py::ssize_t>(rec.size()), static_cast<py::ssize_t>(n_steps)});
    float* tr = traces.mutable_data();
    const float* sig = signal ? signal->data() : nullptr;
    {
        py::gil_scoped_release release;
        awm_cuda::run(p, q, static_cast<int>(ny), static_cast<int>(nx), n_steps, d, c, static_cast<int>(source),
                      sig, rec.data(), static_cast<int>(rec.size()), tr, id);
    }
    return traces;
}

double bench_step(int ny, int nx, int n_steps, const std::string& kernel) {
    if (ny < 3 || nx < 3 || n_steps <= 0) throw std::invalid_argument("bad grid or step count");
    const int id = kernel_id(kernel);
    py::gil_scoped_release release;
    return awm_cuda::bench_step(ny, nx, n_steps, id);
}

double triad(long long n, int reps) {
    if (n <= 0 || reps <= 0) throw std::invalid_argument("n and reps must be positive");
    py::gil_scoped_release release;
    return awm_cuda::triad(n, reps);
}

py::dict device() {
    py::dict d;
    d["name"] = awm_cuda::device_name();
    d["spec_peak_gbs"] = awm_cuda::spec_peak_gbs();
    d["cuda_runtime"] = awm_cuda::runtime_version();
    d["l2_cache_bytes"] = awm_cuda::l2_cache_bytes();
    return d;
}

}  // namespace

PYBIND11_MODULE(_fdtd_cuda, m) {
    m.doc() = "CUDA kernels of the 2D FDTD solver (float32, plain case). Use them through awm.kernels.";
    m.def("run", &run, py::arg("p").noconvert(), py::arg("p_prev").noconvert(), py::arg("n_steps"), py::arg("lam2"),
          py::arg("s"), py::arg("source") = -1, py::arg("signal") = py::none(),
          py::arg("receivers") = py::array_t<std::int64_t>(0), py::arg("kernel") = "tiled");
    m.def("bench_step", &bench_step, py::arg("ny"), py::arg("nx"), py::arg("n_steps"), py::arg("kernel") = "tiled",
          "Milliseconds per step on the device (per-step launches included, no transfers).");
    m.def("triad", &triad, py::arg("n"), py::arg("reps") = 20, "Best in-place triad bandwidth in GB/s.");
    m.def("device_count", &awm_cuda::device_count);
    m.def("device", &device, "Name, spec peak bandwidth (GB/s) and CUDA runtime version of the current GPU.");
}
