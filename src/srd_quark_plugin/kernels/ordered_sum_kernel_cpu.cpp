// Deterministic ascending row-sum, CPU.
//
// The reduction the reference performs is one accumulator per row, ascending:
//
//     s = 0.0
//     for v in row: s = s + v
//
// ``Tensor.sum(dim=-1)`` is not that (torch uses a vectorised reduction whose
// grouping depends on width and layout), and—measured—neither is a *batched*
// ``cumsum``: only a 1-D cumsum reproduces the ascending partial sums.
//
// ---------------------------------------------------------------------------
// What is actually constrained
// ---------------------------------------------------------------------------
// Only the sequence of additions **into a given accumulator**.  That means:
//
//   * SIMD across *rows* is fine -- different lanes hold different accumulators,
//     so no lane's adding order changes;
//   * several independent accumulators in flight is fine, and it is what gives
//     the instruction-level parallelism (one row's add cannot issue until the
//     previous one retires, so a single accumulator stalls);
//   * unrolling the *row* loop is fine;
//   * unrolling the *k* loop is NOT fine, because it would need to split one
//     row's sum across partial accumulators;
//   * changing the memory layout is fine as long as each row is still visited in
//     ascending k.
//
// So this is a 4-row-at-a-time version: four accumulators, one per row, each
// walking its own row ascending.  No accumulator sees a different order than the
// reference's loop.  ``-fno-tree-vectorize`` is *not* set any more: nothing in the
// inner loop can be vectorised without splitting an accumulator, and the compiler
// is free to unroll the outer loop.
//
// OpenMP is only entered above a threshold: a parallel region costs more than the
// whole sum for the small tensors RTN produces.

#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

//: Below this many rows the thread pool costs more than the work.
constexpr int kOmpRows = 4096;

//: Sentinel written into out[0] when a row was not finite.  Any finite sum of
//: finite values is finite, so this cannot collide with a real result.
constexpr double kNonFinite = __builtin_huge_val();

// One accumulator per row, ascending. The k loop is a single add per iteration
// by construction: there is one `acc`, and row[k] is read in order.
//
// Returns false if the row contained a non-finite value.  Checking here rather
// than in Python saves a second pass over the whole tensor, which for the small
// reductions RTN makes was most of the call.
inline bool sum_one_row(const double* __restrict row, int width, double* out) {
  double acc = 0.0;
  bool ok = true;
  for (int k = 0; k < width; ++k) {
    const double v = row[k];
    // A non-finite input poisons the accumulator; the flag is sticky so one
    // test at the end is enough, and the add itself is unchanged.
    if (!(v - v == 0.0)) ok = false;
    acc = acc + v;
  }
  *out = acc;
  return ok;
}

}  // namespace

// Four rows at a time: four independent accumulators, so the pipeline stays busy
// while each row's adds are still strictly sequential.
extern "C" void axioq_ordered_sum_f64(
    const double* x,   // [rows * width], row-major
    double* out,       // [rows]
    int rows, int width) {
  if (rows <= 0 || width <= 0) return;

  if (rows >= kOmpRows) {
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(| : bad)
    for (int r = 0; r < rows; ++r) {
      if (!sum_one_row(x + (long)r * width, width, out + r)) bad = 1;
    }
    if (bad) out[0] = kNonFinite;
    return;
  }

  const long w = width;
  int r = 0;
  for (; r + 4 <= rows; r += 4) {
    const double* r0 = x + (long)(r + 0) * w;
    const double* r1 = x + (long)(r + 1) * w;
    const double* r2 = x + (long)(r + 2) * w;
    const double* r3 = x + (long)(r + 3) * w;
    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    bool ok = true;
    // One add per accumulator per iteration; each accumulator still sees k in
    // ascending order and nothing else.
    for (int k = 0; k < width; ++k) {
      const double v0 = r0[k], v1 = r1[k], v2 = r2[k], v3 = r3[k];
      if (!(v0 - v0 == 0.0) || !(v1 - v1 == 0.0) ||
          !(v2 - v2 == 0.0) || !(v3 - v3 == 0.0)) {
        ok = false;
      }
      a0 = a0 + v0;
      a1 = a1 + v1;
      a2 = a2 + v2;
      a3 = a3 + v3;
    }
    out[r + 0] = a0;
    out[r + 1] = a1;
    out[r + 2] = a2;
    out[r + 3] = a3;
    if (!ok) out[0] = kNonFinite;
  }
  for (; r < rows; ++r) {
    if (!sum_one_row(x + (long)r * w, width, out + r)) out[0] = kNonFinite;
  }
}

// Whole-tensor total in flat C order.  One accumulator, so it stays sequential.
extern "C" double axioq_ordered_sum_total_f64(
    const double* x, long count) {
  double acc = 0.0;
  for (long i = 0; i < count; ++i) {
    acc = acc + x[i];
  }
  return acc;
}

extern "C" int axioq_ordered_is_finite(int n, const double* v) {
  for (int i = 0; i < n; ++i) {
    if (!(v[i] - v[i] == 0.0)) return 0;
  }
  return 1;
}

extern "C" int axioq_ordered_openmp_threads(void) {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

//: Reported so a caller can see the threshold rather than guess it.
extern "C" int axioq_ordered_omp_rows(void) {
  return kOmpRows;
}
