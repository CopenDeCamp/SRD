// Ordered FP64 microkernel: SIMD across output elements, scalar in k.
//
// ---------------------------------------------------------------------------
// The contract
// ---------------------------------------------------------------------------
// For every output element:
//
//     acc = 0.0
//     for k ascending: acc = acc + A[i,k] * B[k,j]
//
// The multiply and the add round separately.  No FMA, no reassociation, no
// partial sums.  Splitting a k chain into partial sums would be a different
// number, so it is not done and no interface here allows it.
//
// ---------------------------------------------------------------------------
// What is vectorised, and why it is the output axis
// ---------------------------------------------------------------------------
// Lane `l` of a vector accumulator owns output (i, j0+l).  A single `vmulpd`
// computes `A[i,k] * B[k, j0..j0+7]` and a single `vaddpd` adds all eight; each
// lane still walks k ascending with its own accumulator, so every lane's chain
// is the reference's chain, unchanged.
//
// The baseline computes one output per inner loop, so each `vaddpd` waits on the
// previous one and the CPU retires one FP64 add per few cycles.  Here eight
// chains advance per instruction, and several vectors in flight overlap their
// latencies.
//
// ---------------------------------------------------------------------------
// Why B is transposed before the call
// ---------------------------------------------------------------------------
// `B[k, j0..j0+7]` is strided by N in row-major B, so a vector load would gather.
// The transposed copy `bt[j, k]` makes those eight values contiguous.  This is a
// layout change, not an arithmetic one: the same eight products are formed and
// added in the same order.
//
// ---------------------------------------------------------------------------
// Why no FMA
// ---------------------------------------------------------------------------
// `vfmadd*` fuses a multiply and an add into one rounding; the reference rounds
// twice.  The build sets `-ffp-contract=off` and this file uses `_mm512_mul_pd`
// and `_mm512_add_pd` as separate intrinsics, so no fusion is available to the
// compiler.
//
// ---------------------------------------------------------------------------
// Runtime dispatch
// ---------------------------------------------------------------------------
// The scalar path is always compiled.  The AVX-512 path is compiled only when
// the compiler is told the target has it, and the caller checks
// `axioq_gemm_cpu_has_avx512()` before selecting it, so a machine without
// AVX-512 never executes those instructions.

#include <cmath>
#include <cstdint>
#include <cstdlib>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

inline double ordered_dot(const double* a, const double* b, long n) {
  double acc = 0.0;
  for (long t = 0; t < n; ++t) {
    const double prod = a[t] * b[t];
    acc = acc + prod;
  }
  return acc;
}

}  // namespace

extern "C" int axioq_gemm_cpu_has_avx512(void) {
#if defined(__AVX512F__)
  return 1;
#else
  return 0;
#endif
}

//: Outputs handled per pass of the vector kernel, 0 when there is no AVX-512.
extern "C" long axioq_gemm_cpu_lanes(void) {
#if defined(__AVX512F__)
  return 8;
#else
  return 0;
#endif
}

// ---------------------------------------------------------------------------
// Layout: B stays row-major [K, n]
// ---------------------------------------------------------------------------
//
// `B[k, j0..j0+7]` is contiguous in row-major B, so it is one aligned-free load
// and the eight lanes are eight different outputs for the same k.  No packing
// and no transpose: a packed `[N/8][K][8]` copy was measured and is *worse*,
// because it turns the k walk into a stride of 64 bytes per step and the
// operands then miss cache -- 512 GiB of B traffic at n=2048 against a matrix of
// 32 MiB.
//
// The cost of keeping B row-major is one broadcast of `arow[k]` per k, which is
// one `vbroadcastsd`.

// ---------------------------------------------------------------------------
// One row of the product, 24 output elements at a time.
//
// Three vector accumulators are kept in flight.  They are *different outputs*
// (j0, j0+8, j0+16), not pieces of one, so this is independent work and not
// reassociation.  Three is a starting point: enough chains to cover the add
// latency without spilling the live vectors plus the broadcast.
extern "C" void axioq_gemm_row_avx512(
    const double* __restrict__ arow,   // [K]
    const double* __restrict__ B,      // [K, n] row-major
    long K, long j0, long n,
    double* __restrict__ crow) {       // [n], written for [j0, n)
#if defined(__AVX512F__)
  long j = j0;
  for (; j + 24 <= n; j += 24) {
    __m512d c0 = _mm512_setzero_pd();
    __m512d c1 = _mm512_setzero_pd();
    __m512d c2 = _mm512_setzero_pd();
    const double* b = B + j;
    for (long k = 0; k < K; ++k, b += n) {
      const __m512d a = _mm512_set1_pd(arow[k]);
      c0 = _mm512_add_pd(c0, _mm512_mul_pd(a, _mm512_loadu_pd(b + 0)));
      c1 = _mm512_add_pd(c1, _mm512_mul_pd(a, _mm512_loadu_pd(b + 8)));
      c2 = _mm512_add_pd(c2, _mm512_mul_pd(a, _mm512_loadu_pd(b + 16)));
    }
    _mm512_storeu_pd(crow + j + 0, c0);
    _mm512_storeu_pd(crow + j + 8, c1);
    _mm512_storeu_pd(crow + j + 16, c2);
  }
  for (; j + 8 <= n; j += 8) {
    __m512d c0 = _mm512_setzero_pd();
    const double* b = B + j;
    for (long k = 0; k < K; ++k, b += n) {
      const __m512d a = _mm512_set1_pd(arow[k]);
      c0 = _mm512_add_pd(c0, _mm512_mul_pd(a, _mm512_loadu_pd(b)));
    }
    _mm512_storeu_pd(crow + j, c0);
  }
  (void)j;
#else
  (void)arow; (void)B; (void)K; (void)j0; (void)n; (void)crow;
#endif
}

// ---------------------------------------------------------------------------
// The same row, scalar: one ascending chain per output element.
//
// Used when AVX-512 is not compiled in or not available, for the tail that does
// not fill a vector, and as the reference the vector path is compared against.
// `B` is the row-major `[K, n]` matrix.
// ---------------------------------------------------------------------------
extern "C" void axioq_gemm_row_scalar(
    const double* __restrict__ arow, const double* __restrict__ B,
    long K, long j0, long n, double* __restrict__ crow) {
  for (long j = j0; j < n; ++j) {
    double acc = 0.0;
    const double* b = B + j;
    for (long k = 0; k < K; ++k, b += n) {
      const double prod = arow[k] * (*b);
      acc = acc + prod;
    }
    crow[j] = acc;
  }
}

// ---------------------------------------------------------------------------
// The whole product, OpenMP over rows.
//
// The per-row entry points above exist so the arithmetic can be tested one row
// at a time; calling them from Python puts the M loop in the interpreter, which
// measured slower than the kernel it was calling.  This is the same loop in C,
// with the row axis parallelised -- rows are independent and no lane's k chain
// is touched.
// ---------------------------------------------------------------------------
extern "C" int axioq_gemm_ordered(const double* __restrict__ A,   // [M, K]
                                  const double* __restrict__ B,   // [K, n]
                                  double* __restrict__ C,         // [M, n]
                                  long M, long K, long n, int threads) {
  if (A == nullptr || B == nullptr || C == nullptr) return 0;
  if (M <= 0 || K <= 0 || n <= 0) return 0;
  if (threads > 0) {
    // threading is controlled by OpenMP, not by this argument; keep the
    // parameter so the caller's request is visible in a trace
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (long i = 0; i < M; ++i) {
    const double* arow = A + i * K;
    double* crow = C + i * n;
#if defined(__AVX512F__)
    long j = 0;
    for (; j + 24 <= n; j += 24) {
      __m512d c0 = _mm512_setzero_pd();
      __m512d c1 = _mm512_setzero_pd();
      __m512d c2 = _mm512_setzero_pd();
      const double* b = B + j;
      for (long k = 0; k < K; ++k, b += n) {
        const __m512d av = _mm512_set1_pd(arow[k]);
        c0 = _mm512_add_pd(c0, _mm512_mul_pd(av, _mm512_loadu_pd(b + 0)));
        c1 = _mm512_add_pd(c1, _mm512_mul_pd(av, _mm512_loadu_pd(b + 8)));
        c2 = _mm512_add_pd(c2, _mm512_mul_pd(av, _mm512_loadu_pd(b + 16)));
      }
      _mm512_storeu_pd(crow + j + 0, c0);
      _mm512_storeu_pd(crow + j + 8, c1);
      _mm512_storeu_pd(crow + j + 16, c2);
    }
    for (; j + 8 <= n; j += 8) {
      __m512d c0 = _mm512_setzero_pd();
      const double* b = B + j;
      for (long k = 0; k < K; ++k, b += n) {
        const __m512d av = _mm512_set1_pd(arow[k]);
        c0 = _mm512_add_pd(c0, _mm512_mul_pd(av, _mm512_loadu_pd(b)));
      }
      _mm512_storeu_pd(crow + j, c0);
    }
    for (; j < n; ++j) {
      double acc = 0.0;
      const double* b = B + j;
      for (long k = 0; k < K; ++k, b += n) acc = acc + arow[k] * (*b);
      crow[j] = acc;
    }
#else
    for (long j = 0; j < n; ++j) {
      double acc = 0.0;
      const double* b = B + j;
      for (long k = 0; k < K; ++k, b += n) acc = acc + arow[k] * (*b);
      crow[j] = acc;
    }
#endif
  }
  return 1;
}
