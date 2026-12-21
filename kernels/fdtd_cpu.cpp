// C++ kernels of the 2D FDTD solver in awm.fdtd, float32, parallel over grid rows with OpenMP.
//
//   p[n+1] = (2 p[n] - (1 - s) p[n-1] + lam^2 L p[n]) / (1 + s)
//
// computed as p[n+1] = p + D - d D + c L p with D = p[n] - p[n-1], d = 2 s / (1 + s), c = lam^2 / (1 + s).
// The damping enters only through the small d, so rounding d to float32 changes the decay rate by a
// negligible amount; with the form a p - b p[n-1] + c L p, the rounding of b alone changed the amplitude
// by about 1e-4 after 3000 steps (milestone 5.1).
//
// Two buffers are enough: p[n+1] overwrites p[n-1] cell by cell, because the update of a cell reads
// p[n-1] only at that cell. Two kernels:
//
//   plain    uniform damping, pressure-release outer ring (p = 0), no obstacles: the RIR solver of
//            milestones 1 and 2. Per cell it reads p[n] and p[n-1] and writes p[n+1] in place of p[n-1],
//            so at best 12 bytes of memory traffic per cell and step.
//   general  damping map, air mask (rigid solid cells), soft or rigid outer walls: the worlds of
//            milestones 3 and 4. A cell sums (p_nb - p) over its air neighbours inside the grid only,
//            as awm.fdtd.laplacian does; solid cells stay 0.
//
// One OpenMP parallel region spans all steps; the threads meet at a barrier after each step, where one
// thread zeroes the outer ring (soft walls), adds the source, records the receivers and swaps the buffers.
// Rows are split statically, so the result does not depend on the number of threads.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_MSC_VER)
#define AWM_RESTRICT __restrict
#else
#define AWM_RESTRICT __restrict__
#endif

#ifndef AWM_NATIVE_FLAG
#define AWM_NATIVE_FLAG 0
#endif

namespace py = pybind11;

namespace {

using Index = std::ptrdiff_t;  // signed, as OpenMP 2.0 (MSVC) requires for loop variables

int resolve_threads(int threads) {
#ifdef _OPENMP
    return threads > 0 ? threads : omp_get_max_threads();
#else
    (void)threads;
    return 1;
#endif
}

// One interior row of the plain kernel; out holds p[n-1] on entry and p[n+1] on exit.
inline void plain_row(const float* AWM_RESTRICT up, const float* AWM_RESTRICT mid, const float* AWM_RESTRICT dn,
                      float* AWM_RESTRICT out, Index nx, float d, float c) {
    for (Index j = 1; j < nx - 1; ++j) {
        const float lap = up[j] + dn[j] + mid[j - 1] + mid[j + 1] - 4.0f * mid[j];
        const float dp = mid[j] - out[j];
        out[j] = mid[j] + dp - d * dp + c * lap;
    }
    out[0] = 0.0f;
    out[nx - 1] = 0.0f;
}

// General update of one cell with bounds checks, for the outer ring with rigid walls.
inline float general_cell(const float* p, const std::uint8_t* air, const float* s, float old, Index i, Index j,
                          Index ny, Index nx, double lam2) {
    const Index k = i * nx + j;
    if (!air[k]) return 0.0f;
    const float pc = p[k];
    float lap = 0.0f;
    if (i > 0 && air[k - nx]) lap += p[k - nx] - pc;
    if (i < ny - 1 && air[k + nx]) lap += p[k + nx] - pc;
    if (j > 0 && air[k - 1]) lap += p[k - 1] - pc;
    if (j < nx - 1 && air[k + 1]) lap += p[k + 1] - pc;
    const double inv = 1.0 / (1.0 + static_cast<double>(s[k]));
    const float d = static_cast<float>(2.0 * s[k] * inv), c = static_cast<float>(lam2 * inv);
    const float dp = pc - old;
    return pc + dp - d * dp + c * lap;
}

// One row of the general kernel: interior cells without branches, the two end cells with bounds checks.
inline void general_row(const float* p, const std::uint8_t* air, const float* s, float* out, Index i, Index ny,
                        Index nx, double lam2, bool rigid) {
    const Index row = i * nx;
    float* AWM_RESTRICT o = out + row;
    if (i == 0 || i == ny - 1) {
        for (Index j = 0; j < nx; ++j) o[j] = rigid ? general_cell(p, air, s, o[j], i, j, ny, nx, lam2) : 0.0f;
        return;
    }
    const float* AWM_RESTRICT up = p + row - nx;
    const float* AWM_RESTRICT mid = p + row;
    const float* AWM_RESTRICT dn = p + row + nx;
    const std::uint8_t* AWM_RESTRICT aup = air + row - nx;
    const std::uint8_t* AWM_RESTRICT amid = air + row;
    const std::uint8_t* AWM_RESTRICT adn = air + row + nx;
    const float* AWM_RESTRICT sr = s + row;
    for (Index j = 1; j < nx - 1; ++j) {
        const float pc = mid[j];
        const float lap = float(aup[j]) * (up[j] - pc) + float(adn[j]) * (dn[j] - pc) +
                          float(amid[j - 1]) * (mid[j - 1] - pc) + float(amid[j + 1]) * (mid[j + 1] - pc);
        const double inv = 1.0 / (1.0 + static_cast<double>(sr[j]));
        const float d = static_cast<float>(2.0 * sr[j] * inv), c = static_cast<float>(lam2 * inv);
        const float dp = pc - o[j];
        o[j] = float(amid[j]) * (pc + dp - d * dp + c * lap);
    }
    o[0] = rigid ? general_cell(p, air, s, o[0], i, 0, ny, nx, lam2) : 0.0f;
    o[nx - 1] = rigid ? general_cell(p, air, s, o[nx - 1], i, nx - 1, ny, nx, lam2) : 0.0f;
}

template <class T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

void check_grid(const py::array& a, Index ny, Index nx, const char* name) {
    if (a.ndim() != 2 || a.shape(0) != ny || a.shape(1) != nx)
        throw std::invalid_argument(std::string(name) + " must have the grid's shape");
}

// Advance (p, q) = (p[n], p[n-1]) by n_steps in place. Returns the receiver traces (n_rec, n_steps).
py::array_t<float> run(py::array_t<float, py::array::c_style> p_arr, py::array_t<float, py::array::c_style> q_arr,
                       int n_steps, double lam2, double s_uniform, std::optional<Array<float>> s_map,
                       std::optional<Array<std::uint8_t>> air_arr, bool rigid, std::int64_t source,
                       std::optional<Array<float>> signal, Array<std::int64_t> receivers, int threads) {
    if (p_arr.ndim() != 2) throw std::invalid_argument("p must be 2D");
    const Index ny = p_arr.shape(0), nx = p_arr.shape(1);
    if (ny < 3 || nx < 3) throw std::invalid_argument("the grid needs at least 3 x 3 cells");
    check_grid(q_arr, ny, nx, "p_prev");
    if (n_steps < 0) throw std::invalid_argument("n_steps must be >= 0");
    const Index cells = ny * nx;
    if (s_map) check_grid(*s_map, ny, nx, "s");
    if (air_arr) check_grid(*air_arr, ny, nx, "air");
    if (source >= cells) throw std::invalid_argument("source outside the grid");
    if (signal && source < 0) throw std::invalid_argument("a signal needs a source");
    if (signal && signal->size() < n_steps) throw std::invalid_argument("signal shorter than n_steps");
    const Index n_rec = receivers.size();
    const std::int64_t* rec = receivers.data();
    for (Index r = 0; r < n_rec; ++r)
        if (rec[r] < 0 || rec[r] >= cells) throw std::invalid_argument("receiver outside the grid");

    float* p = p_arr.mutable_data();
    float* q = q_arr.mutable_data();
    py::array_t<float> traces({static_cast<py::ssize_t>(n_rec), static_cast<py::ssize_t>(n_steps)});
    float* tr = traces.mutable_data();
    const float* sig = signal ? signal->data() : nullptr;

    const bool plain = !s_map && !air_arr && !rigid;
    std::vector<float> s_fill;
    std::vector<std::uint8_t> air_fill;
    const float* s = nullptr;
    const std::uint8_t* air = nullptr;
    if (!plain) {
        if (s_map) {
            s = s_map->data();
        } else {
            s_fill.assign(cells, static_cast<float>(s_uniform));
            s = s_fill.data();
        }
        if (air_arr) {
            air = air_arr->data();
        } else {
            air_fill.assign(cells, 1);
            air = air_fill.data();
        }
    }
    const float d = static_cast<float>(2.0 * s_uniform / (1.0 + s_uniform));
    const float c = static_cast<float>(lam2 / (1.0 + s_uniform));
    const int nt = resolve_threads(threads);

    float* cur = p;  // p[n]
    float* old = q;  // p[n-1], overwritten with p[n+1]
    {
        py::gil_scoped_release release;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
        {
            for (int n = 0; n < n_steps; ++n) {
                const float* P = cur;
                float* Q = old;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (Index i = 0; i < ny; ++i) {
                    if (plain) {
                        if (i == 0 || i == ny - 1) continue;
                        const Index row = i * nx;
                        plain_row(P + row - nx, P + row, P + row + nx, Q + row, nx, d, c);
                    } else {
                        general_row(P, air, s, Q, i, ny, nx, lam2, rigid);
                    }
                }
#ifdef _OPENMP
#pragma omp single
#endif
                {
                    if (plain) {
                        std::fill(Q, Q + nx, 0.0f);
                        std::fill(Q + (ny - 1) * nx, Q + cells, 0.0f);
                    }
                    if (sig) Q[source] += sig[n];
                    for (Index r = 0; r < n_rec; ++r) tr[r * n_steps + n] = Q[rec[r]];
                    std::swap(cur, old);
                }
            }
        }
        if (cur != p) std::swap_ranges(p, p + cells, q);  // keep p = newest, q = the step before
    }
    return traces;
}

// Attainable memory bandwidth for the same access pattern as the plain kernel: two streams read, one
// of them written back in place (a += k * b), 12 bytes per element. Best of `reps`, in GB/s.
double triad(std::int64_t n, int reps, int threads) {
    if (n <= 0 || reps <= 0) throw std::invalid_argument("n and reps must be positive");
    std::vector<float> va(static_cast<size_t>(n)), vb(static_cast<size_t>(n));
    float* AWM_RESTRICT x = va.data();
    const float* AWM_RESTRICT y = vb.data();
    const int nt = resolve_threads(threads);
    double best = 0.0;
    py::gil_scoped_release release;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (Index i = 0; i < n; ++i) {  // first touch by the threads that use the pages
        va[i] = 1.0f;
        vb[i] = 0.5f;
    }
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static)
#endif
        for (Index i = 0; i < n; ++i) x[i] = x[i] + 1e-7f * y[i];
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best = std::max(best, 12.0 * static_cast<double>(n) / sec / 1e9);
    }
    return best;
}

py::dict info() {
    py::dict d;
#if defined(_MSC_VER) && !defined(__clang__)
    d["compiler"] = "MSVC " + std::to_string(_MSC_VER);
#elif defined(__clang__)
    d["compiler"] = std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
    d["compiler"] = std::string("gcc ") + __VERSION__;
#else
    d["compiler"] = "unknown";
#endif
#ifdef _OPENMP
    d["openmp"] = _OPENMP;
    d["max_threads"] = omp_get_max_threads();
#else
    d["openmp"] = 0;
    d["max_threads"] = 1;
#endif
    d["native"] = AWM_NATIVE_FLAG != 0;
    return d;
}

}  // namespace

PYBIND11_MODULE(_fdtd_cpu, m) {
    m.doc() = "C++/OpenMP kernels of the 2D FDTD solver (float32). Use them through awm.kernels.";
    m.def("run", &run, py::arg("p").noconvert(), py::arg("p_prev").noconvert(), py::arg("n_steps"), py::arg("lam2"),
          py::arg("s_uniform"), py::arg("s_map") = py::none(), py::arg("air") = py::none(), py::arg("rigid") = false,
          py::arg("source") = -1, py::arg("signal") = py::none(),
          py::arg("receivers") = py::array_t<std::int64_t>(0), py::arg("threads") = 0,
          "Advance (p, p_prev) by n_steps in place; returns the receiver traces (n_receivers, n_steps).");
    m.def("triad", &triad, py::arg("n"), py::arg("reps") = 10, py::arg("threads") = 0,
          "Best in-place triad bandwidth (a += k b, 12 bytes per element) in GB/s.");
    m.def("info", &info, "Compiler, OpenMP version, threads and whether the build targets this CPU.");
}
