#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <omp.h>

static inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(
        high_resolution_clock::now().time_since_epoch()
    ).count();
}

// Baseline scalar loop
__attribute__((noinline))
void saxpy_baseline(float a, const float* __restrict x, float* __restrict y, size_t n) {
    for (size_t i = 0; i < n; i++) {
        y[i] = a * x[i] + y[i];
    }
}

// SIMD-only vectorization
__attribute__((noinline))
void saxpy_simd(float a, const float* __restrict x, float* __restrict y, size_t n) {
    #pragma omp simd
    for (size_t i = 0; i < n; i++) {
        y[i] = a * x[i] + y[i];
    }
}

// Thread-level + SIMD parallelism
__attribute__((noinline))
void saxpy_parallel_simd(float a, const float* __restrict x, float* __restrict y, size_t n) {
    #pragma omp parallel for simd
    for (long long i = 0; i < (long long)n; i++) {
        y[i] = a * x[i] + y[i];
    }
}

int main() {
    const size_t n = 1 << 24;   // ~16 million elements
    const int iters = 30;

    std::vector<float> x(n), y(n);
    for (size_t i = 0; i < n; i++) {
        x[i] = std::sin((double)i * 0.001);
        y[i] = std::cos((double)i * 0.001);
    }

    float a = 2.5f;

    // Warm-up
    saxpy_baseline(a, x.data(), y.data(), n);

    double t0 = now_ms();
    for (int k = 0; k < iters; k++)
        saxpy_baseline(a, x.data(), y.data(), n);
    double t1 = now_ms();
    double base_ms = (t1 - t0) / iters;

    t0 = now_ms();
    for (int k = 0; k < iters; k++)
        saxpy_simd(a, x.data(), y.data(), n);
    t1 = now_ms();
    double simd_ms = (t1 - t0) / iters;

    t0 = now_ms();
    for (int k = 0; k < iters; k++)
        saxpy_parallel_simd(a, x.data(), y.data(), n);
    t1 = now_ms();
    double parsimd_ms = (t1 - t0) / iters;

    double checksum = 0.0;
    for (size_t i = 0; i < n; i += (n / 1024))
        checksum += y[i];

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Part 5: Loop-Level Parallelism (OpenMP)\n";
    std::cout << "Max threads available: " << omp_get_max_threads() << "\n";
    std::cout << "Baseline avg ms: " << base_ms << "\n";
    std::cout << "OMP SIMD avg ms: " << simd_ms << "\n";
    std::cout << "OMP PAR+SIMD avg ms: " << parsimd_ms << "\n";
    std::cout << "Speedup SIMD: " << (base_ms / simd_ms) << "x\n";
    std::cout << "Speedup PAR+SIMD: " << (base_ms / parsimd_ms) << "x\n";
    std::cout << "Checksum sample: " << checksum << "\n";

    return 0;
}
