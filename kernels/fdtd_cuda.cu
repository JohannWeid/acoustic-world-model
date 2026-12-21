// CUDA kernels of the 2D FDTD solver, plain case (uniform damping, pressure-release ring, no obstacles).
//
// naive  one thread per cell, the five values of p[n] read from global memory (the caches catch reuse);
// tiled  a block of 32 x 8 threads first loads its tile of p[n] plus a one-cell halo into shared memory,
//        so each value of p[n] is read from global memory about once.
// Both write p[n+1] in place of p[n-1], as the C++ kernel does: 12 bytes of traffic per cell at best.
#include "fdtd_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace awm_cuda {
namespace {

constexpr int TX = 32;
constexpr int TY = 8;

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

struct DeviceBuffer {
    void* ptr = nullptr;
    explicit DeviceBuffer(size_t bytes) {
        if (bytes) check(cudaMalloc(&ptr, bytes), "cudaMalloc");
    }
    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    template <class T>
    T* as() const {
        return static_cast<T*>(ptr);
    }
};

struct Event {
    cudaEvent_t e{};
    Event() { check(cudaEventCreate(&e), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(e); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

__global__ void step_naive(const float* __restrict__ p, float* __restrict__ q, int ny, int nx, float d, float c,
                           int src, float value) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= ny || j >= nx) return;
    const int k = i * nx + j;
    if (i == 0 || j == 0 || i == ny - 1 || j == nx - 1) {
        q[k] = (k == src) ? value : 0.0f;
        return;
    }
    const float pc = p[k];
    const float lap = p[k - nx] + p[k + nx] + p[k - 1] + p[k + 1] - 4.0f * pc;
    const float dp = pc - q[k];
    float out = pc + dp - d * dp + c * lap;
    if (k == src) out += value;
    q[k] = out;
}

__device__ __forceinline__ float load_or_zero(const float* __restrict__ p, int i, int j, int ny, int nx) {
    return (i >= 0 && i < ny && j >= 0 && j < nx) ? p[i * nx + j] : 0.0f;
}

__global__ void step_tiled(const float* __restrict__ p, float* __restrict__ q, int ny, int nx, float d, float c,
                           int src, float value) {
    __shared__ float tile[TY + 2][TX + 2];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int j = blockIdx.x * TX + tx;
    const int i = blockIdx.y * TY + ty;
    tile[ty + 1][tx + 1] = load_or_zero(p, i, j, ny, nx);
    if (tx == 0) tile[ty + 1][0] = load_or_zero(p, i, j - 1, ny, nx);
    if (tx == TX - 1) tile[ty + 1][TX + 1] = load_or_zero(p, i, j + 1, ny, nx);
    if (ty == 0) tile[0][tx + 1] = load_or_zero(p, i - 1, j, ny, nx);
    if (ty == TY - 1) tile[TY + 1][tx + 1] = load_or_zero(p, i + 1, j, ny, nx);
    __syncthreads();
    if (i >= ny || j >= nx) return;
    const int k = i * nx + j;
    if (i == 0 || j == 0 || i == ny - 1 || j == nx - 1) {
        q[k] = (k == src) ? value : 0.0f;
        return;
    }
    const float pc = tile[ty + 1][tx + 1];
    const float lap = tile[ty][tx + 1] + tile[ty + 2][tx + 1] + tile[ty + 1][tx] + tile[ty + 1][tx + 2] - 4.0f * pc;
    const float dp = pc - q[k];
    float out = pc + dp - d * dp + c * lap;
    if (k == src) out += value;
    q[k] = out;
}

__global__ void record(const float* __restrict__ q, const int* __restrict__ rec, float* __restrict__ traces,
                       int n_rec, int n_steps, int n) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n_rec) traces[static_cast<long long>(r) * n_steps + n] = q[rec[r]];
}

__global__ void triad_kernel(float* __restrict__ x, const float* __restrict__ y, long long n, float k) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        x[i] = x[i] + k * y[i];
}

void launch_step(int kernel, const float* cur, float* old, int ny, int nx, float d, float c, int src,
                 float value) {
    const dim3 block(TX, TY);
    const dim3 grid((nx + TX - 1) / TX, (ny + TY - 1) / TY);
    if (kernel == KERNEL_NAIVE)
        step_naive<<<grid, block>>>(cur, old, ny, nx, d, c, src, value);
    else
        step_tiled<<<grid, block>>>(cur, old, ny, nx, d, c, src, value);
}

}  // namespace

void run(float* p, float* q, int ny, int nx, int n_steps, float d, float c, int source,
         const float* signal, const int* receivers, int n_rec, float* traces, int kernel) {
    const size_t cells = static_cast<size_t>(ny) * nx;
    DeviceBuffer dp(cells * sizeof(float)), dq(cells * sizeof(float));
    DeviceBuffer drec(static_cast<size_t>(n_rec) * sizeof(int));
    DeviceBuffer dtr(static_cast<size_t>(n_rec) * n_steps * sizeof(float));
    check(cudaMemcpy(dp.ptr, p, cells * sizeof(float), cudaMemcpyHostToDevice), "copy p");
    check(cudaMemcpy(dq.ptr, q, cells * sizeof(float), cudaMemcpyHostToDevice), "copy p_prev");
    if (n_rec > 0)
        check(cudaMemcpy(drec.ptr, receivers, n_rec * sizeof(int), cudaMemcpyHostToDevice), "copy receivers");
    float* cur = dp.as<float>();
    float* old = dq.as<float>();
    const int src = signal ? source : -1;
    for (int n = 0; n < n_steps; ++n) {
        launch_step(kernel, cur, old, ny, nx, d, c, src, signal ? signal[n] : 0.0f);
        if (n_rec > 0) record<<<(n_rec + 127) / 128, 128>>>(old, drec.as<int>(), dtr.as<float>(), n_rec, n_steps, n);
        std::swap(cur, old);
    }
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "kernel run");
    check(cudaMemcpy(p, cur, cells * sizeof(float), cudaMemcpyDeviceToHost), "copy back p");
    check(cudaMemcpy(q, old, cells * sizeof(float), cudaMemcpyDeviceToHost), "copy back p_prev");
    if (n_rec > 0 && n_steps > 0)
        check(cudaMemcpy(traces, dtr.ptr, static_cast<size_t>(n_rec) * n_steps * sizeof(float),
                         cudaMemcpyDeviceToHost),
              "copy traces");
}

double bench_step(int ny, int nx, int n_steps, int kernel) {
    const size_t cells = static_cast<size_t>(ny) * nx;
    std::vector<float> host(cells);
    unsigned int state = 12345u;  // fixed pseudo-random start field in [-1, 1]
    for (auto& v : host) {
        state = state * 1664525u + 1013904223u;
        v = (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 2.0f;
    }
    DeviceBuffer dp(cells * sizeof(float)), dq(cells * sizeof(float));
    check(cudaMemcpy(dp.ptr, host.data(), cells * sizeof(float), cudaMemcpyHostToDevice), "copy");
    check(cudaMemcpy(dq.ptr, host.data(), cells * sizeof(float), cudaMemcpyHostToDevice), "copy");
    const double s = 1e-5, lam2 = 0.5;  // weak damping: no decay into denormals during a timing
    const float d = static_cast<float>(2.0 * s / (1.0 + s)), c = static_cast<float>(lam2 / (1.0 + s));
    float* cur = dp.as<float>();
    float* old = dq.as<float>();
    for (int n = 0; n < 20; ++n) {  // warm-up
        launch_step(kernel, cur, old, ny, nx, d, c, -1, 0.0f);
        std::swap(cur, old);
    }
    Event start, stop;
    check(cudaEventRecord(start.e), "event");
    for (int n = 0; n < n_steps; ++n) {
        launch_step(kernel, cur, old, ny, nx, d, c, -1, 0.0f);
        std::swap(cur, old);
    }
    check(cudaEventRecord(stop.e), "event");
    check(cudaEventSynchronize(stop.e), "event");
    check(cudaGetLastError(), "kernel launch");
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, start.e, stop.e), "elapsed");
    return static_cast<double>(ms) / std::max(n_steps, 1);
}

double triad(long long n, int reps) {
    DeviceBuffer dx(static_cast<size_t>(n) * sizeof(float)), dy(static_cast<size_t>(n) * sizeof(float));
    check(cudaMemset(dx.ptr, 0, static_cast<size_t>(n) * sizeof(float)), "memset");
    check(cudaMemset(dy.ptr, 0, static_cast<size_t>(n) * sizeof(float)), "memset");
    int dev = 0, sms = 0;
    check(cudaGetDevice(&dev), "device");
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "attribute");
    const int blocks = sms * 8, threads = 256;
    triad_kernel<<<blocks, threads>>>(dx.as<float>(), dy.as<float>(), n, 1e-7f);  // warm-up
    double best = 0.0;
    Event start, stop;
    for (int r = 0; r < reps; ++r) {
        check(cudaEventRecord(start.e), "event");
        triad_kernel<<<blocks, threads>>>(dx.as<float>(), dy.as<float>(), n, 1e-7f);
        check(cudaEventRecord(stop.e), "event");
        check(cudaEventSynchronize(stop.e), "event");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, start.e, stop.e), "elapsed");
        best = std::max(best, 12.0 * static_cast<double>(n) / (ms * 1e-3) / 1e9);
    }
    check(cudaGetLastError(), "kernel launch");
    return best;
}

int device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

std::string device_name() {
    int dev = 0;
    check(cudaGetDevice(&dev), "device");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, dev), "properties");
    return prop.name;
}

double spec_peak_gbs() {
    int dev = 0, clock_khz = 0, bus_bits = 0;
    check(cudaGetDevice(&dev), "device");
    check(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, dev), "memory clock");
    check(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev), "bus width");
    return 2.0 * clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;
}

long long l2_cache_bytes() {
    int dev = 0, bytes = 0;
    check(cudaGetDevice(&dev), "device");
    check(cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, dev), "L2 cache size");
    return bytes;
}

int runtime_version() {
    int v = 0;
    check(cudaRuntimeGetVersion(&v), "runtime version");
    return v;
}

}  // namespace awm_cuda
