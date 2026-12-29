// Deterministic ascending reductions on the GPU, matching the CPU reference.
//
// The reference reduces with one accumulator per row, ascending:
//
//     s = 0.0
//     for v in row: s = s + v
//
// and ``docs/issue.md`` records why ``torch.sum`` is not that.  The same rule is
// what ``ordered_sum_kernel_cpu.cpp`` implements, and these kernels are the GPU
// counterpart: **one thread owns one row and keeps the accumulator in a
// register**, walking the row in ascending order.  There is no cross-lane
// reduction, no tree, no shuffle -- a warp-parallel sum would reorder the adds
// and defeat the purpose.
//
// That makes the kernel bandwidth-bound and, at one thread per row, it can be
// slower than a vectorised sum.  That is the accepted cost of a reproducible
// value: the alternative is not a faster correct answer, it is a different
// answer.
//
// Flags: ``-ffp-contract=off`` (no FMA) and ``-fno-fast-math``.  There is no
// multiply here, but the flags keep a future caller from introducing one.

#include <hip/hip_runtime.h>

namespace {

constexpr int kThreads = 256;

}  // namespace

// ---------------------------------------------------------------------------
// Row sums: [rows, width] -> [rows], one accumulator per row
// ---------------------------------------------------------------------------
extern "C" __global__ void iems_ordered_sum_rows64(
    const double* __restrict__ X,
    double* __restrict__ OUT,
    int rows, int width) {
  const int r = (int)((long)blockIdx.x * blockDim.x + threadIdx.x);
  if (r >= rows) return;
  const double* row = X + (long)r * width;
  double acc = 0.0;
  for (int k = 0; k < width; ++k) {
    acc = __dadd_rn(acc, row[k]);
  }
  OUT[r] = acc;
}

// ---------------------------------------------------------------------------
// Whole-tensor sum: ascending in flat C order
// ---------------------------------------------------------------------------
// One block, one thread: a parallel reduction here would reorder the additions,
// which is exactly what must not happen.  Only used for scalars.
extern "C" __global__ void iems_ordered_sum_total64(
    const double* __restrict__ X,
    double* __restrict__ OUT,
    long count) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  double acc = 0.0;
  for (long i = 0; i < count; ++i) {
    acc = __dadd_rn(acc, X[i]);
  }
  OUT[0] = acc;
}

extern "C" int iems_ordered_sum_rows64_launch(
    int device, const double* X, double* OUT, int rows, int width, int threads, void* stream) {
  if (int rc = (int)hipSetDevice(device)) return rc;
  if (rows <= 0 || width <= 0) return 1;
  const int block = threads > 0 ? threads : kThreads;
  const long blocks = ((long)rows + block - 1) / block;
  hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
  iems_ordered_sum_rows64<<<(unsigned)blocks, (unsigned)block, 0, hip_stream>>>(X, OUT, rows, width);
  return (int)hipGetLastError();
}

extern "C" int iems_ordered_sum_total64_launch(
    int device, const double* X, double* OUT, long count, void* stream) {
  if (int rc = (int)hipSetDevice(device)) return rc;
  if (count <= 0) return 1;
  hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
  iems_ordered_sum_total64<<<1, 1, 0, hip_stream>>>(X, OUT, count);
  return (int)hipGetLastError();
}
