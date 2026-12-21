// Host interface of the CUDA kernels (fdtd_cuda.cu). Plain case only: uniform damping, pressure-release
// outer ring, no obstacles. All pointers here are host pointers; the functions copy to and from the GPU.
#pragma once

#include <string>

namespace awm_cuda {

constexpr int KERNEL_NAIVE = 0;
constexpr int KERNEL_TILED = 1;

// Advance (p, q) = (p[n], p[n-1]) by n_steps; afterwards p = p[n+n_steps], q = p[n+n_steps-1].
// p[n+1] = p + D - d D + c L p with D = p[n] - p[n-1], d = 2 s/(1+s), c = lam^2/(1+s) (as the C++ kernel).
// signal (n_steps values) is added at the flat index `source` after every step (nullptr: none);
// traces (n_rec x n_steps) receive the field at the flat indices `receivers` after every step.
void run(float* p, float* q, int ny, int nx, int n_steps, float d, float c, int source,
         const float* signal, const int* receivers, int n_rec, float* traces, int kernel);

// Milliseconds per step on the device (CUDA events, per-step launches included, no transfers).
double bench_step(int ny, int nx, int n_steps, int kernel);

// Best in-place triad bandwidth (x += k y, 12 bytes per element) over `reps`, in GB/s.
double triad(long long n, int reps);

int device_count();
std::string device_name();
double spec_peak_gbs();  // 2 x memory clock x bus width, from the device attributes
int runtime_version();
long long l2_cache_bytes();

}  // namespace awm_cuda
