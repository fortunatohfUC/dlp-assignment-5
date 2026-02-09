#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>

static inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(
        high_resolution_clock::now().time_since_epoch()
    ).count();
}

__attribute__((noinline))
void add_scalar(const float* a, const float* b, float* c, size_t n) {
    for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i];
}

__attribute__((noinline))
void add_vectorized(const float* a, const float* b, float* c, size_t n) {
    // Same loop; compiler should vectorize at -O3 -march=native
    for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i];
}

int main() {
    const size_t n = 1 << 24;   // ~16.7M floats
    const int iters = 25;

    std::vector<float> a(n), b(n), c(n);

    for (size_t i = 0; i < n; i++) {
        a[i] = std::sin((double)i * 0.001);
        b[i] = std::cos((double)i * 0.001);
    }

    // Warm-up
    add_scalar(a.data(), b.data(), c.data(), n);

    double t0 = now_ms();
    for (int k = 0; k < iters; k++) add_scalar(a.data(), b.data(), c.data(), n);
    double t1 = now_ms();
    double scalar_ms = (t1 - t0) / iters;

    t0 = now_ms();
    for (int k = 0; k < iters; k++) add_vectorized(a.data(), b.data(), c.data(), n);
    t1 = now_ms();
    double vec_ms = (t1 - t0) / iters;

    // tiny checksum so compiler can't drop work
    double checksum = 0.0;
    for (size_t i = 0; i < n; i += (n / 1024)) checksum += c[i];

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Part 2: Vector Add\n";
    std::cout << "Scalar avg ms: " << scalar_ms << "\n";
    std::cout << "Vectorized avg ms: " << vec_ms << "\n";
    std::cout << "Speedup: " << (scalar_ms / vec_ms) << "x\n";
    std::cout << "Checksum sample: " << checksum << "\n";
    return 0;
}
