// Deterministic ascending FP64 GEMM on ROCm/HIP GPUs, bit-identical to
// ``ordered_gemm_kernel_cpu.cpp`` and to a scalar ascending FP64 loop.
//
// Contract for every output element C[i, j]:
//
//     acc = 0.0
//     for k in 0 .. K - 1:
//         prod = __dmul_rn(A[i, k], B[k, j])
//         acc  = __dadd_rn(acc, prod)
//     C[i, j] = acc
//
// Multiply and add round separately in IEEE-754 round-to-nearest-even (no FMA,
// no k-splitting, no reassociation).  Tiling in LDS only reuses operand loads
// across independent (i, j) outputs; every output (i, j) is owned by a single
// thread that advances k strictly ascending from 0 to K - 1.
//
// Supports arbitrary row-major leading-dimension strides (lda, ldb, ldc) so
// column-sliced views such as E_raw[:, c1:K] and L[c1:K, c0:c1] require zero
// intermediate copies.
//
// Build flags: ``-ffp-contract=off -fno-fast-math -fPIC -shared -O3``.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

template <int BM, int BN, int BK, int TM, int TN>
__global__ void srd_ordered_gemm64_tiled(
    const double* __restrict__ A,
    const double* __restrict__ B,
    double* __restrict__ C,
    long M,
    long K,
    long N,
    long lda,
    long ldb,
    long ldc) {
  constexpr int TY = BM / TM;  // 16
  constexpr int TX = BN / TN;  // 16
  constexpr int NUM_THREADS = TY * TX;  // 256

  __shared__ double As[BK][BM + 1];
  __shared__ double Bs[BK][BN + 1];

  const long row0 = (long)blockIdx.y * BM;
  const long col0 = (long)blockIdx.x * BN;
  const int tx = (int)threadIdx.x;
  const int ty = (int)threadIdx.y;
  const int tid = ty * TX + tx;

  double acc[TM][TN];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      acc[tm][tn] = 0.0;
    }
  }

  for (long k0 = 0; k0 < K; k0 += BK) {
    const long rem = K - k0;
    const int k_len = rem < BK ? (int)rem : BK;

    // Coalesced load of A tile [BM, BK] -> transposed As[BK][BM + 1].
#pragma unroll
    for (int idx = tid; idx < BM * BK; idx += NUM_THREADS) {
      const int r = idx / BK;
      const int c = idx % BK;
      const long gr = row0 + r;
      const long gc = k0 + c;
      double val = 0.0;
      if (gr < M && gc < K) {
        val = A[gr * lda + gc];
      }
      As[c][r] = val;
    }

    // Coalesced load of B tile [BK, BN] -> Bs[BK][BN + 1].
#pragma unroll
    for (int idx = tid; idx < BK * BN; idx += NUM_THREADS) {
      const int r = idx / BN;
      const int c = idx % BN;
      const long gr = k0 + r;
      const long gc = col0 + c;
      double val = 0.0;
      if (gr < K && gc < N) {
        val = B[gr * ldb + gc];
      }
      Bs[r][c] = val;
    }

    __syncthreads();

    // Strictly ascending k accumulation with separate IEEE-754 RN mul & add.
#pragma unroll 1
    for (int kk = 0; kk < k_len; ++kk) {
      double a_reg[TM];
      double b_reg[TN];
#pragma unroll
      for (int tm = 0; tm < TM; ++tm) {
        a_reg[tm] = As[kk][ty + tm * TY];
      }
#pragma unroll
      for (int tn = 0; tn < TN; ++tn) {
        b_reg[tn] = Bs[kk][tx + tn * TX];
      }
#pragma unroll
      for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
          const double prod = __dmul_rn(a_reg[tm], b_reg[tn]);
          acc[tm][tn] = __dadd_rn(acc[tm][tn], prod);
        }
      }
    }

    __syncthreads();
  }

  // Coalesced store of C tile [BM, BN].
#pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
    const long gr = row0 + ty + tm * TY;
    if (gr >= M) continue;
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      const long gc = col0 + tx + tn * TX;
      if (gc >= N) continue;
      C[gr * ldc + gc] = acc[tm][tn];
    }
  }
}

}  // namespace

extern "C" int srd_ordered_gemm64_launch(
    int device,
    const double* A,
    const double* B,
    double* C,
    long M,
    long K,
    long N,
    long lda,
    long ldb,
    long ldc,
    void* stream_ptr) {
  if (int rc = (int)hipSetDevice(device)) return rc;
  if (M <= 0 || K <= 0 || N <= 0) return 0;
  if (A == nullptr || B == nullptr || C == nullptr) return 1;
  if (lda < K || ldb < N || ldc < N) return 2;

  hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  dim3 block(16, 16, 1);

  if (N <= 32) {
    // Skinny-N path (e.g. LDLQ sweep N=32, block_ldl L_conv N=32).
    dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 63) / 64), 1);
    hipLaunchKernelGGL(
        (srd_ordered_gemm64_tiled<64, 32, 16, 4, 2>),
        grid, block, 0, stream,
        A, B, C, M, K, N, lda, ldb, ldc);
  } else if (M <= 32) {
    // Skinny-M path.
    dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 31) / 32), 1);
    hipLaunchKernelGGL(
        (srd_ordered_gemm64_tiled<32, 64, 16, 2, 4>),
        grid, block, 0, stream,
        A, B, C, M, K, N, lda, ldb, ldc);
  } else {
    // General 64x64 tiled path (X^T X, W @ H, Q @ H, rotate_hessian).
    dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1);
    hipLaunchKernelGGL(
        (srd_ordered_gemm64_tiled<64, 64, 16, 4, 4>),
        grid, block, 0, stream,
        A, B, C, M, K, N, lda, ldb, ldc);
  }

  return (int)hipGetLastError();
}
