// SRD-3b (Seeded Residual Dither, 3.000 payload bpw -> signed i4 W4A4 WMMA)
// for AMD RDNA 4 (gfx1201 / Wave32, v_wmma_i32_16x16x32_iu4).
//
// Format: 32 weights per 12-byte payload = strictly 3.000 payload bpw, stateless decode.
// Contiguous iu4-aligned 96-bit payload (3 x uint32 little-endian):
//   w0 = U = local_a (10b) | shared_g (12b) | local_b (10b)
//            s_a = U & 0x3FFFFFu (22b, k = 0..15,  sub_half = 0)
//            s_b = U >> 10       (22b, k = 16..31, sub_half = 1)
//   w1 = p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24)  (sub_half = 0, k = 0..15)
//   w2 = p[4] | (p[5] << 8) | (p[6] << 16) | (p[7] << 24)  (sub_half = 1, k = 16..31)
//
// GPU SoA Tile Layout (16 rows x 32 cols = 192 B = 48 x uint32):
//   tile[ 0..15] = w0[r]  (r = 0..15)
//   tile[16..31] = w1[r]  (sub_half = 0, lanes  0..15)
//   tile[32..47] = w2[r]  (sub_half = 1, lanes 16..31)
//   Each Wave32 lane loads tile[col] and tile[16 + lane] (2 coalesced u32 loads).
//
// Codebook: T_nibble[256] of uint16_t (512 B total in LDS).
//   4 nibbles packed little-endian per uint16_t, each nibble t in [0, 12]
//   (quantization center +6.5 -> signed t_s = t - 6.5 in [-6.5, +5.5]).
//
// SWAR 8-weight nibble decode (per8 d_u2 raw2 + ^0x88888888u signed i4, ~1.000 inst/w):
//   d_lo8 = (__umul24(s, M0[0]) >> 2) & 0x33333333u  (each nibble d in [0, 3])
//   d_hi8 = (__umul24(s, M0[1]) >> 2) & 0x33333333u
//   i4_lo8 = (t_lo8 + d_lo8) ^ 0x88888888u           (each nibble signed i4 in [-8, +7], carry = 0)
//   i4_hi8 = (t_hi8 + d_hi8) ^ 0x88888888u           (exact 2's complement, zero row_sum_A!)

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

static constexpr uint32_t kSRD3B_M0_0 = 0x9E3779u;
static constexpr uint32_t kSRD3B_M0_1 = 0x85EBCDu;

__device__ __forceinline__ uint32_t bfe_u32(uint32_t x, uint32_t off, uint32_t width) {
    uint32_t r;
    asm("v_bfe_u32 %0, %1, %2, %3" : "=v"(r) : "v"(x), "v"(off), "v"(width));
    return r;
}

__device__ __forceinline__ int bfe_i32_4(uint32_t x, uint32_t off) {
    int r;
    asm("v_bfe_i32 %0, %1, %2, 4" : "=v"(r) : "v"(x), "v"(off));
    return r;
}

// =========================================================================
// 1. Standalone Bit-Exact Decoder (12 B payload -> 32 signed int8 in [-8, +7])
// =========================================================================
__global__ void srd3b_decode_standalone(
    const uint32_t * __restrict__ payload_u32, // [nb, 3]
    const uint16_t * __restrict__ t_nibble,    // [256]
    int8_t * __restrict__ out_i8,              // [nb, 32]
    int nb
) {
    __shared__ uint16_t s_tp[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_tp[i] = t_nibble[i];
    }
    __syncthreads();

    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;

    const uint32_t *w = payload_u32 + (size_t)b * 3;
    uint32_t U  = w[0];
    uint32_t w1 = w[1];
    uint32_t w2 = w[2];

    uint32_t sA = U & 0x3FFFFFu;
    uint32_t sB = U >> 10;

    auto unpack_8 = [&](uint32_t i4_x8, int8_t *dst) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[j] = (int8_t)bfe_i32_4(i4_x8, (uint32_t)(4 * j));
        }
    };

    int8_t *dst = out_i8 + (size_t)b * 32;

    // Half A (k = 0..15)
    {
        uint32_t d0 = (__umul24(sA, kSRD3B_M0_0) >> 2) & 0x33333333u;
        uint32_t d1 = (__umul24(sA, kSRD3B_M0_1) >> 2) & 0x33333333u;
        uint32_t p0 = w1 & 0xFFu;
        uint32_t p1 = (w1 >> 8) & 0xFFu;
        uint32_t p2 = (w1 >> 16) & 0xFFu;
        uint32_t p3 = (w1 >> 24) & 0xFFu;
        uint32_t t0 = ((uint32_t)s_tp[p1] << 16) | (uint32_t)s_tp[p0];
        uint32_t t1 = ((uint32_t)s_tp[p3] << 16) | (uint32_t)s_tp[p2];
        unpack_8((t0 + d0) ^ 0x88888888u, dst + 0);
        unpack_8((t1 + d1) ^ 0x88888888u, dst + 8);
    }
    // Half B (k = 16..31)
    {
        uint32_t d0 = (__umul24(sB, kSRD3B_M0_0) >> 2) & 0x33333333u;
        uint32_t d1 = (__umul24(sB, kSRD3B_M0_1) >> 2) & 0x33333333u;
        uint32_t p4 = w2 & 0xFFu;
        uint32_t p5 = (w2 >> 8) & 0xFFu;
        uint32_t p6 = (w2 >> 16) & 0xFFu;
        uint32_t p7 = (w2 >> 24) & 0xFFu;
        uint32_t t0 = ((uint32_t)s_tp[p5] << 16) | (uint32_t)s_tp[p4];
        uint32_t t1 = ((uint32_t)s_tp[p7] << 16) | (uint32_t)s_tp[p6];
        unpack_8((t0 + d0) ^ 0x88888888u, dst + 16);
        unpack_8((t1 + d1) ^ 0x88888888u, dst + 24);
    }
}

// =========================================================================
// 2. Inline 16-Weight Signed i4 Decoder for iu4 WMMA (1 Wave32 lane = 16w)
// =========================================================================
__device__ __forceinline__ v2i srd3b_decode_16w_i4(
    uint32_t U,
    uint32_t w_p,
    int sub_half,
    const uint16_t * __restrict__ s_tp
) {
    uint32_t s = sub_half ? (U >> 10) : (U & 0x3FFFFFu);

    uint32_t d_lo8 = (__umul24(s, kSRD3B_M0_0) >> 2) & 0x33333333u;
    uint32_t d_hi8 = (__umul24(s, kSRD3B_M0_1) >> 2) & 0x33333333u;

    uint32_t p0 = w_p & 0xFFu;
    uint32_t p1 = bfe_u32(w_p, 8u, 8u);
    uint32_t p2 = bfe_u32(w_p, 16u, 8u);
    uint32_t p3 = w_p >> 24;

    uint32_t t_lo8 = ((uint32_t)s_tp[p1] << 16) | (uint32_t)s_tp[p0];
    uint32_t t_hi8 = ((uint32_t)s_tp[p3] << 16) | (uint32_t)s_tp[p2];

    v2i b;
    b[0] = (int)((t_lo8 + d_lo8) ^ 0x88888888u);
    b[1] = (int)((t_hi8 + d_hi8) ^ 0x88888888u);
    return b;
}

// =========================================================================
// 3. Pure INT32 Fused SRD-3b iu4 WMMA GEMM: C[M, N] = A_i4[M, K] @ B_deq[N, K]^T
//    A_packed: [M, K / 8] uint32 (8 signed i4 nibbles per uint32, k contiguous)
//    W_tiles:  [N / 16, K / 32, 48] uint32 SoA tiles
//    T_nibble: [256] uint16 (512 B LDS)
// =========================================================================
template<int MT, int NT>
__global__ void srd3b_wmma_gemm_i32_kernel(
    const uint32_t * __restrict__ A_packed,
    const uint32_t * __restrict__ W_tiles,
    const uint16_t * __restrict__ t_nibble,
    int * __restrict__ C,
    int M, int N, int K
) {
    __shared__ uint16_t s_tp[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_tp[i] = t_nibble[i];
    }
    __syncthreads();

    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col = lane & 15;
    int sub_half = lane >> 4;

    int m_block = blockIdx.y * (MT * 16);
    int n_tile_base = (blockIdx.x * 4 + wave_id) * NT;
    int n_base = n_tile_base * 16;
    if (n_base >= N) return;

    v8i acc[MT][NT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int K32 = K >> 5;
    int K8  = K >> 3;
    const uint32_t *w_base = W_tiles + (size_t)n_tile_base * K32 * 48;

    for (int k32 = 0; k32 < K32; ++k32) {
        // Load A for all MT tiles (each lane loads 2 uint32 = 16 i4 nibbles)
        v2i a_reg[MT];
        int k_u32 = (k32 << 2) + (sub_half << 1);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int row = m_block + mt * 16 + col;
            const uint32_t *ap = A_packed + (size_t)row * K8 + k_u32;
            a_reg[mt][0] = (int)ap[0];
            a_reg[mt][1] = (int)ap[1];
        }

        // Decode B for each NT tile and issue iu4 WMMA (signed A, signed B)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const uint32_t *tp = w_base + ((size_t)nt * K32 + k32) * 48;
            uint32_t U   = tp[col];
            uint32_t w_p = tp[16 + lane];
            v2i b_reg = srd3b_decode_16w_i4(U, w_p, sub_half, s_tp);

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                acc[mt][nt] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                    true, a_reg[mt], true, b_reg, acc[mt][nt], false
                );
            }
        }
    }

    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int out_col = n_base + nt * 16 + col;
        if (out_col >= N) continue;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int row0 = m_block + mt * 16 + sub_half * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                C[(size_t)(row0 + i) * N + out_col] = acc[mt][nt][i];
            }
        }
    }
}

// =========================================================================
// 4. Production Fused SRD-3b iu4 WMMA GEMM with:
//      - Optional group K=128 or K=64 FP32 activation-scale accumulation (GROUP_K)
//      - Register-fused had_n=32 inverse Walsh-Hadamard (0 B LDS!)
//      - Exact §5.3 epilogue order:
//          1. scale_W[n] (after group K=128 / K=64 or per-token scale_A)
//          2. had_n=32 inverse FWHT (shfl_xor 1,2,4,8 + (v0 +/- v1) * 1/sqrt(32))
//          3. sv[n]
//          4. + mean_bias[n]
//          5. row_perm[n] scatter store
//    Fixed NT = 2 (each Wave32 owns 32 contiguous N columns = 1 had_n=32 block).
// =========================================================================
template<int MT, int GROUP_K, bool HAS_HAD32, bool HAS_SV, bool HAS_BIAS, bool HAS_PERM>
__global__ void srd3b_wmma_fused_had32_kernel(
    const uint32_t * __restrict__ A_packed,  // [M, K / 8] uint32
    const float    * __restrict__ scale_A,   // [M, K / GROUP_K] (GROUP_K>0) or [M] (per-token)
    const uint32_t * __restrict__ W_tiles,   // [N / 16, K / 32, 48] uint32 SoA
    const uint16_t * __restrict__ t_nibble,  // [256] uint16 (512 B LDS)
    const float    * __restrict__ scale_W,   // [N] float32
    const float    * __restrict__ sv,        // [N] float32 (or nullptr)
    const float    * __restrict__ mean_bias, // [N] float32 (or nullptr)
    const int32_t  * __restrict__ row_perm,  // [N] int32 perm_n -> orig_n (or nullptr)
    float          * __restrict__ out,       // [M, N] float32
    int M, int N, int K
) {
    static_assert(GROUP_K == 0 || GROUP_K == 64 || GROUP_K == 128, "GROUP_K must be 0, 64, or 128");
    constexpr int NT = 2; // 2 x 16 = 32 columns per Wave32 (exact had_n=32 pair!)
    __shared__ uint16_t s_tp[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_tp[i] = t_nibble[i];
    }
    __syncthreads();

    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col = lane & 15;
    int sub_half = lane >> 4;

    int m_block = blockIdx.y * (MT * 16);
    int n_tile_base = (blockIdx.x * 4 + wave_id) * NT;
    int n_base = n_tile_base * 16;
    if (n_base >= N) return;

    int K32 = K >> 5;
    int K8  = K >> 3;
    const uint32_t *w_base = W_tiles + (size_t)n_tile_base * K32 * 48;

    float acc_f[MT][NT][8];

    if constexpr (GROUP_K > 0) {
        constexpr int K_BLOCKS_PER_GROUP = GROUP_K / 32; // 2 for K=64, 4 for K=128
        constexpr int K_SHIFT = (GROUP_K == 64) ? 6 : 7;
        int n_groups = K >> K_SHIFT;

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc_f[mt][nt][i] = 0.0f;

        for (int kg = 0; kg < n_groups; ++kg) {
            v8i acc_i[MT][NT];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt)
                    acc_i[mt][nt] = {0, 0, 0, 0, 0, 0, 0, 0};

            int k32_base = kg * K_BLOCKS_PER_GROUP;
            #pragma unroll
            for (int kk = 0; kk < K_BLOCKS_PER_GROUP; ++kk) {
                int k32 = k32_base + kk;
                v2i a_reg[MT];
                int k_u32 = (k32 << 2) + (sub_half << 1);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int row = m_block + mt * 16 + col;
                    const uint32_t *ap = A_packed + (size_t)row * K8 + k_u32;
                    a_reg[mt][0] = (int)ap[0];
                    a_reg[mt][1] = (int)ap[1];
                }

                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint32_t *tp = w_base + ((size_t)nt * K32 + k32) * 48;
                    v2i b_reg = srd3b_decode_16w_i4(tp[col], tp[16 + lane], sub_half, s_tp);
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        acc_i[mt][nt] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                            true, a_reg[mt], true, b_reg, acc_i[mt][nt], false
                        );
                    }
                }
            }

            // Accumulate group K=64/128 integer tile into FP32 with scale_A[row, kg]
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int row0 = m_block + mt * 16 + sub_half * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float sa = scale_A[(size_t)(row0 + i) * n_groups + kg];
                    acc_f[mt][0][i] += (float)acc_i[mt][0][i] * sa;
                    acc_f[mt][1][i] += (float)acc_i[mt][1][i] * sa;
                }
            }
        }
    } else {
        v8i acc_i[MT][NT];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                acc_i[mt][nt] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int k32 = 0; k32 < K32; ++k32) {
            v2i a_reg[MT];
            int k_u32 = (k32 << 2) + (sub_half << 1);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int row = m_block + mt * 16 + col;
                const uint32_t *ap = A_packed + (size_t)row * K8 + k_u32;
                a_reg[mt][0] = (int)ap[0];
                a_reg[mt][1] = (int)ap[1];
            }

            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint32_t *tp = w_base + ((size_t)nt * K32 + k32) * 48;
                v2i b_reg = srd3b_decode_16w_i4(tp[col], tp[16 + lane], sub_half, s_tp);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    acc_i[mt][nt] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                        true, a_reg[mt], true, b_reg, acc_i[mt][nt], false
                    );
                }
            }
        }

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int row0 = m_block + mt * 16 + sub_half * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float sa = scale_A[row0 + i];
                acc_f[mt][0][i] = (float)acc_i[mt][0][i] * sa;
                acc_f[mt][1][i] = (float)acc_i[mt][1][i] * sa;
            }
        }
    }

    // Epilogue (strict §5.3 order, 0 B LDS!)
    int n0 = n_base + col;
    int n1 = n_base + 16 + col;
    float sw0 = scale_W[n0];
    float sw1 = scale_W[n1];
    float sv0 = HAS_SV ? sv[n0] : 1.0f;
    float sv1 = HAS_SV ? sv[n1] : 1.0f;
    float mb0 = HAS_BIAS ? mean_bias[n0] : 0.0f;
    float mb1 = HAS_BIAS ? mean_bias[n1] : 0.0f;
    int dst0 = HAS_PERM ? row_perm[n0] : n0;
    int dst1 = HAS_PERM ? row_perm[n1] : n1;
    constexpr float kInvSqrt32 = 0.17677669529663689f;

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int row0 = m_block + mt * 16 + sub_half * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            // 1. Weight scale (strictly BEFORE had_n=32!)
            float v0 = acc_f[mt][0][i] * sw0;
            float v1 = acc_f[mt][1][i] * sw1;

            // 2. Register-fused had_n=32 inverse FWHT (0 B LDS)
            if constexpr (HAS_HAD32) {
                #pragma unroll
                for (int bit = 1; bit <= 8; bit <<= 1) {
                    float o0 = __shfl_xor(v0, bit, 32);
                    float o1 = __shfl_xor(v1, bit, 32);
                    float sgn = (col & bit) ? -1.0f : 1.0f;
                    v0 = o0 + sgn * v0;
                    v1 = o1 + sgn * v1;
                }
                float h0 = (v0 + v1) * kInvSqrt32;
                float h1 = (v0 - v1) * kInvSqrt32;
                v0 = h0;
                v1 = h1;
            }

            // 3. Output sign/scale sv
            if constexpr (HAS_SV) {
                v0 *= sv0;
                v1 *= sv1;
            }

            // 4. Mean-subtraction bias (strictly AFTER had_n=32 and sv!)
            if constexpr (HAS_BIAS) {
                v0 += mb0;
                v1 += mb1;
            }

            // 5. Scatter store to original column order
            size_t row_off = (size_t)(row0 + i) * N;
            out[row_off + dst0] = v0;
            out[row_off + dst1] = v1;
        }
    }
}

// =========================================================================
// 5. Compute-Bound Decode Proxy for SRD-3b i4 (ISA & ps/w measurement)
// =========================================================================
__global__ void srd3b_proxy_i4_kernel(
    const uint32_t * __restrict__ pay_w0,
    const uint32_t * __restrict__ pay_wp,
    const uint16_t * __restrict__ t_nibble,
    const uint32_t * __restrict__ act,
    int * __restrict__ out,
    int nb, int reps
) {
    __shared__ uint16_t s_tp[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_tp[i] = t_nibble[i];
    __syncthreads();

    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    int sub_half = (threadIdx.x >> 4) & 1;
    uint32_t U = pay_w0[b];
    uint32_t wp = pay_wp[b];
    uint32_t a0 = act[0], a1 = act[1];
    int acc = 0;
    for (int r = 0; r < reps; ++r) {
        U  += 0x9E3779B1u;
        wp += 0x85EBCA77u;
        v2i b_reg = srd3b_decode_16w_i4(U, wp, sub_half, s_tp);
        acc ^= (b_reg[0] * (int)a0) ^ (b_reg[1] * (int)a1);
    }
    out[b] = acc;
}

// =========================================================================
// 6. Exact Deterministic GPU Encoder for SRD-3b (Full 2 x 2^22 x 256 search!)
//    Exploits the exact 4^4 = 256 dither-state space of 2-bit 4D dither:
//      1) Precompute exact 256-entry weighted/unweighted FP32 minimum codebook
//         cost table s_cost[4][256] (only 4 KiB LDS) per half-block in 1 step
//         (1024 threads = 4 groups x 256 dither states in parallel).
//      2) Sweep all G_lim shared seeds x 1024 local seeds (default 4096 x 1024
//         = full 2^22 Half A and full 2^22 Half B) with exact 4-LDS-load cost
//         evaluation and deterministic (cost, idx) tie-breaking.
//      3) Recover exact winning p[0..7] over all 256 entries and pack 12 B.
//    Result: 0.00% approximation loss vs exhaustive 2^32 search, 100% bit-
//    deterministic across runs, supports optional col_weights_32 (LDLQ).
// =========================================================================
template<bool WEIGHTED>
__global__ void __launch_bounds__(1024, 1)
srd3b_encode_exact_kernel(
    const float    * __restrict__ X_in,       // [B, 32] in scale units (x / scale)
    const uint16_t * __restrict__ t_nibble,   // [256] packed 4-nibble codebook [0..12]
    int B,
    int G_lim,
    uint32_t * __restrict__ out_payload,      // [B, 3] uint32
    float    * __restrict__ out_err,          // [B] exact min squared error in scale units
    const float * __restrict__ col_weights_32 = nullptr
) {
    int b = blockIdx.x;
    if (b >= B) return;

    int tid = threadIdx.x;       // 0..1023
    int wid = tid >> 5;          // 0..31
    int lane = tid & 31;         // 0..31

    __shared__ uint16_t s_tp[256];            // 0.5 KiB
    __shared__ float    s_x[32];              // 0.125 KiB
    __shared__ float    s_w[WEIGHTED ? 32 : 1];
    __shared__ float    s_cost[4][256];       // 4 KiB
    __shared__ float    s_minA[4096];         // 16 KiB
    __shared__ uint16_t s_bestA[4096];        // 8 KiB
    __shared__ float    s_wval[32];           // 0.125 KiB
    __shared__ uint32_t s_wU[32];             // 0.125 KiB
    __shared__ uint32_t s_win_U;
    __shared__ float    s_win_err;
    __shared__ uint8_t  s_win_p[8];
    // Total LDS: ~29 KiB <= 64 KiB

    if (tid < 256) s_tp[tid] = t_nibble[tid];
    if (tid < 32)  s_x[tid]  = X_in[(size_t)b * 32 + tid];
    if constexpr (WEIGHTED) {
        if (tid < 32) s_w[tid] = col_weights_32[tid];
    }
    __syncthreads();

    // Helper: build exact s_cost[0..3][0..255] for half h in {0, 1}
    auto build_half_cost = [&](int h) {
        int q = tid >> 8;        // 0..3
        int didx = tid & 255;    // 0..255: d0 | (d1<<2) | (d2<<4) | (d3<<6)
        float d0 = (float)((didx >> 0) & 3) - 1.5f;
        float d1 = (float)((didx >> 2) & 3) - 1.5f;
        float d2 = (float)((didx >> 4) & 3) - 1.5f;
        float d3 = (float)((didx >> 6) & 3) - 1.5f;

        int base = (h * 4 + q) * 4;
        float y0 = s_x[base + 0] - d0 + 6.5f;
        float y1 = s_x[base + 1] - d1 + 6.5f;
        float y2 = s_x[base + 2] - d2 + 6.5f;
        float y3 = s_x[base + 3] - d3 + 6.5f;

        float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
        if constexpr (WEIGHTED) {
            w0 = s_w[base + 0];
            w1 = s_w[base + 1];
            w2 = s_w[base + 2];
            w3 = s_w[base + 3];
        }

        float best = 1e30f;
        for (int p = 0; p < 256; ++p) {
            uint32_t tp = (uint32_t)s_tp[p];
            float e0 = y0 - (float)((tp >> 0) & 0xFu);
            float e1 = y1 - (float)((tp >> 4) & 0xFu);
            float e2 = y2 - (float)((tp >> 8) & 0xFu);
            float e3 = y3 - (float)((tp >> 12) & 0xFu);
            float c;
            if constexpr (WEIGHTED) {
                c = w0 * (e0 * e0) + w1 * (e1 * e1) + w2 * (e2 * e2) + w3 * (e3 * e3);
            } else {
                c = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
            }
            if (c < best) best = c;
        }
        s_cost[q][didx] = best;
        __syncthreads();
    };

    // Compress 8 scattered 2-bit nibbles in d_u32 into two 8-bit indices (idx_lo, idx_hi)
    auto pack_pair_idx = [](uint32_t d_u32, uint32_t &idx_lo, uint32_t &idx_hi) {
        uint32_t t = (d_u32 | (d_u32 >> 2)) & 0x0F0F0F0Fu;
        uint32_t p = t | (t >> 4);
        idx_lo = p & 0xFFu;
        idx_hi = (p >> 16) & 0xFFu;
    };

    // Wave-per-g Half A: 32 waves process g = wid, wid+32, ... with ZERO CTA barriers!
    build_half_cost(0);
    for (int g = wid; g < G_lim; g += 32) {
        float best_v = 1e30f;
        uint32_t best_a = 0u;
        uint32_t g_hi = (uint32_t)g << 10;
        #pragma unroll 4
        for (uint32_t a = (uint32_t)lane; a < 1024u; a += 32u) {
            uint32_t sA = g_hi | a;
            uint32_t d0 = (__umul24(sA, kSRD3B_M0_0) >> 2) & 0x33333333u;
            uint32_t d1 = (__umul24(sA, kSRD3B_M0_1) >> 2) & 0x33333333u;
            uint32_t i0, i1, i2, i3;
            pack_pair_idx(d0, i0, i1);
            pack_pair_idx(d1, i2, i3);
            float cA = s_cost[0][i0] + s_cost[1][i1] + s_cost[2][i2] + s_cost[3][i3];
            if (cA < best_v || (cA == best_v && a < best_a)) {
                best_v = cA;
                best_a = a;
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            uint32_t oa = (uint32_t)__shfl_xor((int)best_a, off, 32);
            if (ov < best_v || (ov == best_v && oa < best_a)) {
                best_v = ov;
                best_a = oa;
            }
        }
        if (lane == 0) {
            s_minA[g]  = best_v;
            s_bestA[g] = (uint16_t)best_a;
        }
    }
    __syncthreads();

    // Wave-per-g Half B: ZERO CTA barriers inside loop!
    build_half_cost(1);
    float w_best_tot = 1e30f;
    uint32_t w_best_U = 0u;

    for (int g = wid; g < G_lim; g += 32) {
        float cA_min = s_minA[g];
        // Broadcast wave-local upper bound from lane 0 for exact branch-and-bound prune
        float w_ub = __shfl(w_best_tot, 0, 32);
        if (cA_min >= w_ub) continue;

        float best_v = 1e30f;
        uint32_t best_b = 0u;
        uint32_t g_lo = (uint32_t)g;
        #pragma unroll 4
        for (uint32_t hb = (uint32_t)lane; hb < 1024u; hb += 32u) {
            uint32_t sB = (hb << 12) | g_lo;
            uint32_t d0 = (__umul24(sB, kSRD3B_M0_0) >> 2) & 0x33333333u;
            uint32_t d1 = (__umul24(sB, kSRD3B_M0_1) >> 2) & 0x33333333u;
            uint32_t i0, i1, i2, i3;
            pack_pair_idx(d0, i0, i1);
            pack_pair_idx(d1, i2, i3);
            float cB = s_cost[0][i0] + s_cost[1][i1] + s_cost[2][i2] + s_cost[3][i3];
            if (cB < best_v || (cB == best_v && hb < best_b)) {
                best_v = cB;
                best_b = hb;
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            uint32_t ob = (uint32_t)__shfl_xor((int)best_b, off, 32);
            if (ov < best_v || (ov == best_v && ob < best_b)) {
                best_v = ov;
                best_b = ob;
            }
        }
        if (lane == 0) {
            float tot = cA_min + best_v;
            uint32_t cand_U = (uint32_t)s_bestA[g] | ((uint32_t)g << 10) | (best_b << 22);
            if (tot < w_best_tot || (tot == w_best_tot && cand_U < w_best_U)) {
                w_best_tot = tot;
                w_best_U   = cand_U;
            }
        }
    }

    if (lane == 0) {
        s_wval[wid] = w_best_tot;
        s_wU[wid]   = w_best_U;
    }
    __syncthreads();

    if (wid == 0) {
        float bv = s_wval[lane];
        uint32_t bU = s_wU[lane];
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            uint32_t oU = (uint32_t)__shfl_xor((int)bU, off, 32);
            if (ov < bv || (ov == bv && oU < bU)) {
                bv = ov;
                bU = oU;
            }
        }
        if (lane == 0) {
            s_win_err = bv;
            s_win_U   = bU;
        }
    }
    __syncthreads();

    // --- Recover exact p[0..7] for winning U (8 threads, 1 per group) ---
    if (tid < 8) {
        int g_idx = tid;
        int h = g_idx >> 2;
        int q = g_idx & 3;
        uint32_t U = s_win_U;
        uint32_t s = (h == 0) ? (U & 0x3FFFFFu) : (U >> 10);
        uint32_t mult = (q < 2) ? kSRD3B_M0_0 : kSRD3B_M0_1;
        uint32_t d_u32 = (__umul24(s, mult) >> 2) & 0x33333333u;
        uint32_t shift_half = (q & 1) ? 16u : 0u;
        uint32_t dh = (d_u32 >> shift_half) & 0xFFFFu;

        int base = g_idx * 4;
        float y0 = s_x[base + 0] - ((float)((dh >> 0) & 3u) - 1.5f) + 6.5f;
        float y1 = s_x[base + 1] - ((float)((dh >> 4) & 3u) - 1.5f) + 6.5f;
        float y2 = s_x[base + 2] - ((float)((dh >> 8) & 3u) - 1.5f) + 6.5f;
        float y3 = s_x[base + 3] - ((float)((dh >> 12) & 3u) - 1.5f) + 6.5f;

        float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
        if constexpr (WEIGHTED) {
            w0 = s_w[base + 0]; w1 = s_w[base + 1]; w2 = s_w[base + 2]; w3 = s_w[base + 3];
        }

        float best = 1e30f;
        uint8_t best_p = 0;
        for (int p = 0; p < 256; ++p) {
            uint32_t tp = (uint32_t)s_tp[p];
            float e0 = y0 - (float)((tp >> 0) & 0xFu);
            float e1 = y1 - (float)((tp >> 4) & 0xFu);
            float e2 = y2 - (float)((tp >> 8) & 0xFu);
            float e3 = y3 - (float)((tp >> 12) & 0xFu);
            float c;
            if constexpr (WEIGHTED) {
                c = w0 * (e0 * e0) + w1 * (e1 * e1) + w2 * (e2 * e2) + w3 * (e3 * e3);
            } else {
                c = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
            }
            if (c < best) {
                best = c;
                best_p = (uint8_t)p;
            }
        }
        s_win_p[g_idx] = best_p;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t *dst = out_payload + (size_t)b * 3;
        dst[0] = s_win_U;
        dst[1] = (uint32_t)s_win_p[0] | ((uint32_t)s_win_p[1] << 8)
               | ((uint32_t)s_win_p[2] << 16) | ((uint32_t)s_win_p[3] << 24);
        dst[2] = (uint32_t)s_win_p[4] | ((uint32_t)s_win_p[5] << 8)
               | ((uint32_t)s_win_p[6] << 16) | ((uint32_t)s_win_p[7] << 24);
        out_err[b] = s_win_err;
    }
}

// =========================================================================
// 7. True 1-Pass Group K=128 Online Activation Preprocessor & A4/A8 Quantizer
//    Each Wave32 processes one 128-element had_k=128 block (4 elems/lane):
//      1) (x - mu) * su_whitened  (1 FMA: mean-sub + sqrt(sigma) whitening + sign)
//      2) In-register 128-point Sylvester FWHT (4-elem local + 5x shfl_xor)
//      3) In-register block amax (zero global/LDS sync!)
//      4) Pack signed A4 in [-7, +7] (with clip_ratio) -> [M, K/8] uint32 + scale_A4[M, K/128]
//         and optionally A8 in [-127, +127] -> [M, K] int8 + scale_A8[M, K/128]
// =========================================================================
__global__ void srd3b_quantize_act_k128_kernel(
    const float * __restrict__ X,             // [M, K] float32
    const float * __restrict__ mu,            // [K] float32 (or nullptr)
    const float * __restrict__ su_whitened,   // [K] float32 (or nullptr)
    float clip_ratio_a4,                      // legacy amax ratio when rms_alpha_a4 <= 0
    float rms_alpha_a4,                       // >0: bound4 = min(rms * rms_alpha_a4, amax)
    float rms_alpha_a8,                       // >0: bound8 = min(rms * rms_alpha_a8, amax)
    uint32_t * __restrict__ out_A4_packed,    // [M, K / 8] uint32
    float    * __restrict__ out_scale_A4,     // [M, K / 128] float32
    int8_t   * __restrict__ out_A8,           // [M, K] int8 (or nullptr)
    float    * __restrict__ out_scale_A8,     // [M, K / 128] float32 (or nullptr)
    int M, int K
) {
    int K128 = K >> 7;
    int wave_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int total_blocks = M * K128;
    if (wave_global >= total_blocks) return;

    int m = wave_global / K128;
    int kg = wave_global - m * K128;
    int lane = threadIdx.x & 31;
    int k_base = kg << 7;

    // Each lane holds 4 contiguous elements: k = k_base + lane*4 + {0,1,2,3}
    float v[4];
    int k0 = k_base + (lane << 2);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float xval = X[(size_t)m * K + k0 + j];
        if (mu != nullptr) xval -= mu[k0 + j];
        if (su_whitened != nullptr) xval *= su_whitened[k0 + j];
        v[j] = xval;
    }

    // 1. Local 4-point Sylvester FWHT (stages 1 & 2, stride 1 & 2)
    {
        float a0 = v[0] + v[1], a1 = v[0] - v[1];
        float a2 = v[2] + v[3], a3 = v[2] - v[3];
        v[0] = a0 + a2; v[1] = a1 + a3;
        v[2] = a0 - a2; v[3] = a1 - a3;
    }
    // 2. Across-lane 32-point Sylvester FWHT (stages 3..7, shfl_xor 1,2,4,8,16)
    #pragma unroll
    for (int bit = 1; bit <= 16; bit <<= 1) {
        float sgn = (lane & bit) ? -1.0f : 1.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __shfl_xor(v[j], bit, 32);
            v[j] = o + sgn * v[j];
        }
    }
    // Normalize by 1 / sqrt(128)
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float amax = 0.0f;
    float sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] *= kInvSqrt128;
        amax = fmaxf(amax, fabsf(v[j]));
        sum_sq += v[j] * v[j];
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        sum_sq += __shfl_xor(sum_sq, off, 32);
    }
    float rms = sqrtf(sum_sq * (1.0f / 128.0f));
    float bound4 = (rms_alpha_a4 > 0.0f) ? fminf(rms * rms_alpha_a4, amax) : (amax * clip_ratio_a4);
    float scale4 = fmaxf(bound4, 1e-8f) / 7.0f;
    float inv_s4 = 1.0f / scale4;

    uint32_t nib4 = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q = __float2int_rn(v[j] * inv_s4);
        q = q < -7 ? -7 : (q > 7 ? 7 : q);
        nib4 |= ((uint32_t)(q & 0xF)) << (4 * j);
    }
    // Pair even lane (4 nibbles) + odd lane (4 nibbles) into one uint32 (8 nibbles)
    uint32_t hi4 = __shfl_xor(nib4, 1, 32);
    if ((lane & 1) == 0) {
        uint32_t packed8 = nib4 | (hi4 << 16);
        out_A4_packed[(size_t)m * (K >> 3) + (k0 >> 3)] = packed8;
    }
    if (lane == 0) {
        out_scale_A4[(size_t)m * K128 + kg] = scale4;
    }

    if (out_A8 != nullptr && out_scale_A8 != nullptr) {
        float bound8 = (rms_alpha_a8 > 0.0f) ? fminf(rms * rms_alpha_a8, amax) : amax;
        float scale8 = fmaxf(bound8, 1e-8f) / 127.0f;
        float inv_s8 = 1.0f / scale8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = __float2int_rn(v[j] * inv_s8);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            out_A8[(size_t)m * K + k0 + j] = (int8_t)q;
        }
        if (lane == 0) {
            out_scale_A8[(size_t)m * K128 + kg] = scale8;
        }
    }
}

// =========================================================================
// 7b. True 1-Pass Group K=64 Online Activation Preprocessor & A4/A8 Quantizer
//     Supports K % 64 == 0 (e.g. K_shard = 320 from 1:1 TP=2 split of K = 640).
//     Each Wave32 processes one 64-element had_k=64 block (2 elems/lane):
//       1) (x - mu) * su_whitened  (1 FMA: mean-sub + sqrt(sigma) whitening + sign)
//       2) In-register 64-point Sylvester FWHT (2-elem local + 5x shfl_xor)
//       3) In-register block amax (zero global/LDS sync!)
//       4) Pack signed A4 in [-7, +7] (with clip_ratio) -> [M, K/8] uint32 + scale_A4[M, K/64]
//          and optionally A8 in [-127, +127] -> [M, K] int8 + scale_A8[M, K/64]
// =========================================================================
__global__ void srd3b_quantize_act_k64_kernel(
    const float * __restrict__ X,             // [M, K] float32
    const float * __restrict__ mu,            // [K] float32 (or nullptr)
    const float * __restrict__ su_whitened,   // [K] float32 (or nullptr)
    float clip_ratio_a4,                      // legacy amax ratio when rms_alpha_a4 <= 0
    float rms_alpha_a4,                       // >0: bound4 = min(rms * rms_alpha_a4, amax)
    float rms_alpha_a8,                       // >0: bound8 = min(rms * rms_alpha_a8, amax)
    uint32_t * __restrict__ out_A4_packed,    // [M, K / 8] uint32
    float    * __restrict__ out_scale_A4,     // [M, K / 64] float32
    int8_t   * __restrict__ out_A8,           // [M, K] int8 (or nullptr)
    float    * __restrict__ out_scale_A8,     // [M, K / 64] float32 (or nullptr)
    int M, int K
) {
    int K64 = K >> 6;
    int wave_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int total_blocks = M * K64;
    if (wave_global >= total_blocks) return;

    int m = wave_global / K64;
    int kg = wave_global - m * K64;
    int lane = threadIdx.x & 31;
    int k_base = kg << 6;

    // Each lane holds 2 contiguous elements: k = k_base + lane*2 + {0, 1}
    float v[2];
    int k0 = k_base + (lane << 1);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float xval = X[(size_t)m * K + k0 + j];
        if (mu != nullptr) xval -= mu[k0 + j];
        if (su_whitened != nullptr) xval *= su_whitened[k0 + j];
        v[j] = xval;
    }

    // 1. Local 2-point Sylvester FWHT (stage 1, stride 1)
    {
        float a0 = v[0] + v[1];
        float a1 = v[0] - v[1];
        v[0] = a0;
        v[1] = a1;
    }
    // 2. Across-lane 32-point Sylvester FWHT (stages 2..6, shfl_xor 1,2,4,8,16)
    #pragma unroll
    for (int bit = 1; bit <= 16; bit <<= 1) {
        float sgn = (lane & bit) ? -1.0f : 1.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float o = __shfl_xor(v[j], bit, 32);
            v[j] = o + sgn * v[j];
        }
    }
    // Normalize by 1 / sqrt(64) = 0.125 (exact binary float)
    constexpr float kInvSqrt64 = 0.125f;
    float amax = 0.0f;
    float sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        v[j] *= kInvSqrt64;
        amax = fmaxf(amax, fabsf(v[j]));
        sum_sq += v[j] * v[j];
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        sum_sq += __shfl_xor(sum_sq, off, 32);
    }
    float rms = sqrtf(sum_sq * (1.0f / 64.0f));
    float bound4 = (rms_alpha_a4 > 0.0f) ? fminf(rms * rms_alpha_a4, amax) : (amax * clip_ratio_a4);
    float scale4 = fmaxf(bound4, 1e-8f) / 7.0f;
    float inv_s4 = 1.0f / scale4;

    uint32_t nib2 = 0u;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int q = __float2int_rn(v[j] * inv_s4);
        q = q < -7 ? -7 : (q > 7 ? 7 : q);
        nib2 |= ((uint32_t)(q & 0xF)) << (4 * j);
    }
    // Combine 4 consecutive lanes (2 nibbles each = 8 nibbles) into one uint32
    uint32_t nib2_odd = __shfl_xor(nib2, 1, 32);
    uint32_t nib4 = nib2 | (nib2_odd << 8);
    uint32_t nib4_hi = __shfl_xor(nib4, 2, 32);
    if ((lane & 3) == 0) {
        uint32_t packed8 = nib4 | (nib4_hi << 16);
        out_A4_packed[(size_t)m * (K >> 3) + (k0 >> 3)] = packed8;
    }
    if (lane == 0) {
        out_scale_A4[(size_t)m * K64 + kg] = scale4;
    }

    if (out_A8 != nullptr && out_scale_A8 != nullptr) {
        float bound8 = (rms_alpha_a8 > 0.0f) ? fminf(rms * rms_alpha_a8, amax) : amax;
        float scale8 = fmaxf(bound8, 1e-8f) / 127.0f;
        float inv_s8 = 1.0f / scale8;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int q = __float2int_rn(v[j] * inv_s8);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            out_A8[(size_t)m * K + k0 + j] = (int8_t)q;
        }
        if (lane == 0) {
            out_scale_A8[(size_t)m * K64 + kg] = scale8;
        }
    }
}

extern "C" {

int srd3b_encode_exact_launch(
    const void *X_in, const void *t_nibble, int B, int G_lim,
    void *out_payload, void *out_err, const void *col_weights_32
) {
    if (B <= 0) return 0;
    if (col_weights_32 != nullptr) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(srd3b_encode_exact_kernel<true>), dim3(B), dim3(1024), 0, 0,
            (const float*)X_in, (const uint16_t*)t_nibble, B, G_lim,
            (uint32_t*)out_payload, (float*)out_err, (const float*)col_weights_32
        );
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(srd3b_encode_exact_kernel<false>), dim3(B), dim3(1024), 0, 0,
            (const float*)X_in, (const uint16_t*)t_nibble, B, G_lim,
            (uint32_t*)out_payload, (float*)out_err, (const float*)nullptr
        );
    }
    return (int)hipGetLastError();
}

int srd3b_quantize_act_k128_launch(
    const void *X, const void *mu, const void *su_whitened,
    float clip_ratio_a4, float rms_alpha_a4, float rms_alpha_a8,
    void *out_A4_packed, void *out_scale_A4, void *out_A8, void *out_scale_A8,
    int M, int K
) {
    int total_blocks = M * (K >> 7);
    if (total_blocks <= 0) return 0;
    int waves_per_cta = 4; // 128 threads/CTA
    int grid = (total_blocks + waves_per_cta - 1) / waves_per_cta;
    hipLaunchKernelGGL(
        srd3b_quantize_act_k128_kernel, dim3(grid), dim3(waves_per_cta * 32), 0, 0,
        (const float*)X, (const float*)mu, (const float*)su_whitened,
        clip_ratio_a4, rms_alpha_a4, rms_alpha_a8,
        (uint32_t*)out_A4_packed, (float*)out_scale_A4, (int8_t*)out_A8, (float*)out_scale_A8,
        M, K
    );
    return (int)hipGetLastError();
}

int srd3b_quantize_act_k64_launch(
    const void *X, const void *mu, const void *su_whitened,
    float clip_ratio_a4, float rms_alpha_a4, float rms_alpha_a8,
    void *out_A4_packed, void *out_scale_A4, void *out_A8, void *out_scale_A8,
    int M, int K
) {
    int total_blocks = M * (K >> 6);
    if (total_blocks <= 0) return 0;
    int waves_per_cta = 4; // 128 threads/CTA
    int grid = (total_blocks + waves_per_cta - 1) / waves_per_cta;
    hipLaunchKernelGGL(
        srd3b_quantize_act_k64_kernel, dim3(grid), dim3(waves_per_cta * 32), 0, 0,
        (const float*)X, (const float*)mu, (const float*)su_whitened,
        clip_ratio_a4, rms_alpha_a4, rms_alpha_a8,
        (uint32_t*)out_A4_packed, (float*)out_scale_A4, (int8_t*)out_A8, (float*)out_scale_A8,
        M, K
    );
    return (int)hipGetLastError();
}

int srd3b_decode_launch(
    const void *payload_u32, const void *t_nibble, void *out_i8, int nb, int block
) {
    if (nb <= 0) return 0;
    int grid = (nb + block - 1) / block;
    hipLaunchKernelGGL(
        srd3b_decode_standalone, dim3(grid), dim3(block), 0, 0,
        (const uint32_t*)payload_u32, (const uint16_t*)t_nibble, (int8_t*)out_i8, nb
    );
    return (int)hipGetLastError();
}

int srd3b_wmma_i32_launch(
    int mt, int nt,
    const void *A_packed, const void *W_tiles, const void *t_nibble,
    void *C, int M, int N, int K
) {
    dim3 g((N + 64 * nt - 1) / (64 * nt), M / (mt * 16)), b(128);
#define LAUNCH_I32(MT_, NT_) \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(srd3b_wmma_gemm_i32_kernel<MT_, NT_>), g, b, 0, 0, \
        (const uint32_t*)A_packed, (const uint32_t*)W_tiles, (const uint16_t*)t_nibble, \
        (int*)C, M, N, K)
    if (nt == 1) {
        if (mt == 1) LAUNCH_I32(1, 1);
        else if (mt == 2) LAUNCH_I32(2, 1);
        else LAUNCH_I32(4, 1);
    } else {
        if (mt == 1) LAUNCH_I32(1, 2);
        else if (mt == 2) LAUNCH_I32(2, 2);
        else LAUNCH_I32(4, 2);
    }
#undef LAUNCH_I32
    return (int)hipGetLastError();
}

int srd3b_wmma_fused_launch(
    int mt, int group_k128, int flags,
    const void *A_packed, const void *scale_A, const void *W_tiles,
    const void *t_nibble, const void *scale_W, const void *sv,
    const void *mean_bias, const void *row_perm, void *out,
    int M, int N, int K
) {
    // group_k128 (backward-compatible ABI):
    //   0           -> per-token (GROUP_K = 0)
    //   1 or 128    -> group K=128 (GROUP_K = 128)
    //   2 or 64     -> group K=64  (GROUP_K = 64)
    // flags: bit0=HAS_HAD32, bit1=HAS_SV, bit2=HAS_BIAS, bit3=HAS_PERM
    // NT = 2 -> 4 waves x 32 cols = 128 cols per CTA
    dim3 g((N + 127) / 128, M / (mt * 16)), b(128);
#define LAUNCH_FUSED(MT_, GK_, H32_, SV_, BI_, PM_) \
    hipLaunchKernelGGL( \
        HIP_KERNEL_NAME(srd3b_wmma_fused_had32_kernel<MT_, GK_, H32_, SV_, BI_, PM_>), \
        g, b, 0, 0, \
        (const uint32_t*)A_packed, (const float*)scale_A, (const uint32_t*)W_tiles, \
        (const uint16_t*)t_nibble, (const float*)scale_W, (const float*)sv, \
        (const float*)mean_bias, (const int32_t*)row_perm, (float*)out, M, N, K)

#define DISPATCH_FUSED_GK(GK_) \
    do { \
        if (mt == 1) { \
            if (flags == 15) LAUNCH_FUSED(1, GK_, true, true, true, true); \
            else if (flags == 7) LAUNCH_FUSED(1, GK_, true, true, true, false); \
            else if (flags == 1) LAUNCH_FUSED(1, GK_, true, false, false, false); \
            else LAUNCH_FUSED(1, GK_, false, false, false, false); \
        } else if (mt == 2) { \
            if (flags == 15) LAUNCH_FUSED(2, GK_, true, true, true, true); \
            else if (flags == 7) LAUNCH_FUSED(2, GK_, true, true, true, false); \
            else if (flags == 1) LAUNCH_FUSED(2, GK_, true, false, false, false); \
            else LAUNCH_FUSED(2, GK_, false, false, false, false); \
        } else { \
            if (flags == 15) LAUNCH_FUSED(4, GK_, true, true, true, true); \
            else if (flags == 7) LAUNCH_FUSED(4, GK_, true, true, true, false); \
            else if (flags == 1) LAUNCH_FUSED(4, GK_, true, false, false, false); \
            else LAUNCH_FUSED(4, GK_, false, false, false, false); \
        } \
    } while (0)

    // Common fast paths:
    //   flags == 15: full epilogue (had32 + sv + mean_bias + row_perm)
    //   flags == 7:  had32 + sv + mean_bias (no perm)
    //   flags == 1:  had32 only
    //   flags == 0:  scale only
    if (group_k128 == 1 || group_k128 == 128) {
        DISPATCH_FUSED_GK(128);
    } else if (group_k128 == 2 || group_k128 == 64) {
        DISPATCH_FUSED_GK(64);
    } else {
        DISPATCH_FUSED_GK(0);
    }
#undef DISPATCH_FUSED_GK
#undef LAUNCH_FUSED
    return (int)hipGetLastError();
}

}
