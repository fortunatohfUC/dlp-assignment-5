#include <immintrin.h>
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
float dot_scalar(const float* a, const float* b, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

__attribute__((noinline))
float dot_avx2_fma(const float* a, const float* b, size_t n) {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;

    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }

    __m128 low  = _mm256_castps256_ps128(acc);
    __m128 high = _mm256_extractf128_ps(acc, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float sum = _mm_cvtss_f32(sum128);

    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

int main() {
    const size_t n = 1 << 24;
    const int iters = 40;

    std::vector<float> a(n), b(n);
    for (size_t i = 0; i < n; i++) {
        a[i] = std::sin((double)i * 0.001);
        b[i] = std::cos((double)i * 0.001);
    }

    volatile float warm = dot_scalar(a.data(), b.data(), n);
    (void)warm;

    double t0 = now_ms();
    float s1 = 0.0f;
    for (int k = 0; k < iters; k++) s1 += dot_scalar(a.data(), b.data(), n);
    double t1 = now_ms();
    double scalar_ms = (t1 - t0) / iters;

    t0 = now_ms();
    float s2 = 0.0f;
    for (int k = 0; k < iters; k++) s2 += dot_avx2_fma(a.data(), b.data(), n);
    t1 = now_ms();
    double avx_ms = (t1 - t0) / iters;

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Part 3: SIMD Dot Product (AVX2 + FMA)\n";
    std::cout << "Scalar avg ms: " << scalar_ms << "\n";
    std::cout << "AVX2 avg ms: " << avx_ms << "\n";
    std::cout << "Speedup: " << (scalar_ms / avx_ms) << "x\n";
    std::cout << "Acc scalar: " << s1 << "\n";
    std::cout << "Acc avx2: " << s2 << "\n";
    return 0;
}
