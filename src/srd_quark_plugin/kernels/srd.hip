// SRD (Seeded Residual Dither) for AMD RDNA4 (gfx1201).
//
// Format: 32 weights per 16-byte payload = strictly 4.000 payload bpw, stateless decode.
// Symmetric WMMA-aligned 128-bit payload (4 x uint32 little-endian):
//   w.x = U     = local_a (10b) | shared_g (12b) | local_b (10b)
//                 sA = U & 0x3FFFFF (22b, groups q=0..3 / weights 0..15)
//                 sB = U >> 10      (22b, groups q=4..7 / weights 16..31)
//   w.y = p0 (12b) | p1 (12b) | p4_lo (8b)
//   w.z = p4_hi (4b) | p5 (12b) | p6_hi (4b) | p7 (12b)
//   w.w = p2 (12b) | p3 (12b) | p6_lo (8b)
//
// Codebook: Tp[4096] of 4 packed biased uint8 bytes (16 KiB total, fits in LDS or L1).
//   Each byte stores (tp_i8 + 128 - 31) = tp_i8 + 97 in [2..192], where tp_i8 in [-95..+95].
//
// SWAR 4-weight dither (1 v_mul_u32_u24 per 4 weights = 0.25 mul24/w, zero pre-mix, zero xor):
//   raw0 (dmode=0): d = __umul24(s_half, kM0[q]) & 0x3F3F3F3Fu          (6-bit/byte in [0..63])
//   raw2 (dmode=1): d = (__umul24(s_half, kM0[q]) >> 2) & 0x3F3F3F3Fu   (6-bit/byte in [0..63])
//
// Reconstruction (4 weights in parallel per uint32 DWORD, zero inter-byte carry):
//   u8x4 = Tp_biased[p_g] + d           (unsigned uint8x4 = q + 128 in [2..255], direct WMMA iu8 B!)
//   i8x4 = u8x4 ^ 0x80808080u           (signed int8x4 in [-126..+127])
//
// On gfx1201 Wave32 (v_wmma_i32_16x16x16_iu8):
//   - Lanes 0..15  (sub_half=0) decode (p0, p1) for k=0..7  and (p4, p5) for k=16..23
//   - Lanes 16..31 (sub_half=1) decode (p2, p3) for k=8..15 and (p6, p7) for k=24..31
//   - Both sub-halves execute identical branchless bit extraction with zero lane shuffles.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

// Frozen 24-bit odd multipliers for SRD (4 groups per 16-weight half-block).
static constexpr uint32_t kSRD_M0_0 = 0x9E3779u;
static constexpr uint32_t kSRD_M0_1 = 0x85EBCDu;
static constexpr uint32_t kSRD_M0_2 = 0xC2B2AFu;
static constexpr uint32_t kSRD_M0_3 = 0x6B43A9u;

__device__ __constant__ uint32_t kSRD_M0[4] = {
    kSRD_M0_0, kSRD_M0_1, kSRD_M0_2, kSRD_M0_3
};

// Frozen G12 A mod 2^22 constants (from Overlap32-G12 format.json) for paired baseline.
__device__ __constant__ uint32_t kG12_A22[16] = {
    3591097u, 371795u, 2727405u, 98857u, 200039u, 3440885u,
    250395u, 3080427u, 860819u, 2920173u, 716825u, 1826835u,
    489555u, 409997u, 4058405u, 1840773u,
};

__device__ __forceinline__ uint32_t bfe_u32(uint32_t x, uint32_t off, uint32_t width) {
    uint32_t r;
    asm("v_bfe_u32 %0, %1, %2, %3" : "=v"(r) : "v"(x), "v"(off), "v"(width));
    return r;
}

__device__ __forceinline__ int bfe_i32_8(uint32_t x, uint32_t off) {
    int r;
    asm("v_bfe_i32 %0, %1, %2, 8" : "=v"(r) : "v"(x), "v"(off));
    return r;
}

__device__ __forceinline__ uint32_t alignbit_b32(uint32_t hi, uint32_t lo, uint32_t sh) {
    uint32_t r;
    asm("v_alignbit_b32 %0, %1, %2, %3" : "=v"(r) : "v"(hi), "v"(lo), "v"(sh));
    return r;
}

__device__ __forceinline__ uint32_t udot4_u8(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("v_dot4_u32_u8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

__device__ __forceinline__ int sdot4_i8(uint32_t a, uint32_t b, int c) {
    int r;
    asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

// =========================================================================
// 1. Standalone Bit-Exact Decoder (16 B symmetric payload -> 32 signed INT8)
// =========================================================================
template<int DMODE>
__global__ void srd_decode_standalone(
    const uint4 * __restrict__ payload,
    const uint32_t * __restrict__ tp_biased,
    uint32_t * __restrict__ out_u32,
    int nb
) {
    __shared__ uint32_t s_tp[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_tp[i] = tp_biased[i];
    }
    __syncthreads();

    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    uint4 w = payload[b];

    uint32_t sA = w.x & 0x3FFFFFu;
    uint32_t sB = w.x >> 10;

    uint32_t p[8];
    p[0] = w.y & 0xFFFu;
    p[1] = (w.y >> 12) & 0xFFFu;
    p[2] = w.w & 0xFFFu;
    p[3] = (w.w >> 12) & 0xFFFu;
    p[4] = ((w.y >> 24) | ((w.z & 0xFu) << 8)) & 0xFFFu;
    p[5] = (w.z >> 4) & 0xFFFu;
    p[6] = ((w.w >> 24) | (((w.z >> 16) & 0xFu) << 8)) & 0xFFFu;
    p[7] = (w.z >> 20) & 0xFFFu;

    uint32_t *dst = out_u32 + (size_t)b * 8;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint32_t s = (g < 4) ? sA : sB;
        uint32_t prod = __umul24(s, kSRD_M0[g & 3]);
        uint32_t d = (DMODE == 0) ? (prod & 0x3F3F3F3Fu) : ((prod >> 2) & 0x3F3F3F3Fu);
        dst[g] = (s_tp[p[g]] + d) ^ 0x80808080u;
    }
}

// =========================================================================
// 2. Exact Overlap32 (2 x 2^22) x 4096 GPU Encoder for SRD
//    Uses hi+lo FP16 split (22-bit mantissa precision -> exact match to FP32)
//    with hardware fdot2 against exact integer Half4 codebook in LDS.
// =========================================================================
struct alignas(8) Half4 {
    __half2 a;
    __half2 b;
};

__device__ __forceinline__ float dot2_f16(float acc, __half2 u, __half2 v) {
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__)
    return __builtin_amdgcn_fdot2(*reinterpret_cast<const _Float16_2*>(&u),
                                  *reinterpret_cast<const _Float16_2*>(&v),
                                  acc, false);
#else
    float2 uf = __half22float2(u);
    float2 vf = __half22float2(v);
    return acc + uf.x * vf.x + uf.y * vf.y;
#endif
}

template<int DMODE>
__global__ void srd_encode_exact(
    const float * __restrict__ X_in,       // [B, 8, 4] in scale units (x / scale)
    const Half4 * __restrict__ tp_h4,      // [4096] exact signed integers in fp16
    const float * __restrict__ tp_n2_f,    // [4096] exact ||tp||^2 in float
    int B,
    uint32_t * __restrict__ best_U,
    float * __restrict__ best_err_sq_units
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    __shared__ Half4 s_tp[4096];       // 32 KiB
    __shared__ float bestA[4096];      // 16 KiB
    __shared__ uint16_t argA[4096];    //  8 KiB
    __shared__ float r_err[256];       //  1 KiB
    __shared__ uint32_t r_U[256];      //  1 KiB -> Total 58 KiB <= 64 KiB LDS

    for (int i = tid; i < 4096; i += bdim) {
        s_tp[i] = tp_h4[i];
    }
    __syncthreads();

    float xh[4][4];
    auto load_x = [&](int h) {
        const float *xp = X_in + ((size_t)b * 8 + h * 4) * 4;
        for (int q = 0; q < 4; ++q)
            for (int j = 0; j < 4; ++j)
                xh[q][j] = xp[q * 4 + j];
    };

    auto eval_half = [&](uint32_t s) -> float {
        float tot = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t prod = __umul24(s, kSRD_M0[q]);
            uint32_t du = (DMODE == 0) ? (prod & 0x3F3F3F3Fu) : ((prod >> 2) & 0x3F3F3F3Fu);
            float y0 = xh[q][0] - (float)((int)( du        & 0xFFu) - 31);
            float y1 = xh[q][1] - (float)((int)((du >>  8) & 0xFFu) - 31);
            float y2 = xh[q][2] - (float)((int)((du >> 16) & 0xFFu) - 31);
            float y3 = xh[q][3] - (float)((int)((du >> 24) & 0xFFu) - 31);
            float y_norm2 = y0*y0 + y1*y1 + y2*y2 + y3*y3;
            float m0 = -2.0f * y0, m1 = -2.0f * y1, m2 = -2.0f * y2, m3 = -2.0f * y3;
            __half2 hi01 = __floats2half2_rn(m0, m1);
            __half2 hi23 = __floats2half2_rn(m2, m3);
            float2 hf01 = __half22float2(hi01);
            float2 hf23 = __half22float2(hi23);
            __half2 lo01 = __floats2half2_rn(m0 - hf01.x, m1 - hf01.y);
            __half2 lo23 = __floats2half2_rn(m2 - hf23.x, m3 - hf23.y);
            float best_q = 1e30f;
            #pragma unroll 8
            for (int k = 0; k < 4096; ++k) {
                Half4 t = s_tp[k];
                float e = dot2_f16(tp_n2_f[k], hi01, t.a);
                e = dot2_f16(e, hi23, t.b);
                e = dot2_f16(e, lo01, t.a);
                e = dot2_f16(e, lo23, t.b);
                best_q = fminf(best_q, e);
            }
            tot += y_norm2 + best_q;
        }
        return tot;
    };

    load_x(0);
    for (int g = tid; g < 4096; g += bdim) {
        float bmin = 1e30f;
        uint16_t ba = 0;
        uint32_t gb = ((uint32_t)g) << 10;
        for (uint32_t a = 0; a < 1024; ++a) {
            float e = eval_half(gb | a);
            if (e < bmin) { bmin = e; ba = (uint16_t)a; }
        }
        bestA[g] = bmin;
        argA[g] = ba;
    }
    __syncthreads();

    load_x(1);
    float tb = 1e30f;
    uint32_t tu = 0;
    for (int g = tid; g < 4096; g += bdim) {
        float bmin = 1e30f;
        uint32_t bb = 0;
        for (uint32_t bl = 0; bl < 1024; ++bl) {
            float e = eval_half((bl << 12) | (uint32_t)g);
            if (e < bmin) { bmin = e; bb = bl; }
        }
        float tot = bestA[g] + bmin;
        if (tot < tb) {
            tb = tot;
            tu = ((uint32_t)argA[g]) | (((uint32_t)g) << 10) | (bb << 22);
        }
    }

    r_err[tid] = tb;
    r_U[tid] = tu;
    __syncthreads();
    for (int st = bdim / 2; st > 0; st >>= 1) {
        if (tid < st && r_err[tid + st] < r_err[tid]) {
            r_err[tid] = r_err[tid + st];
            r_U[tid] = r_U[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        best_err_sq_units[b] = r_err[0];
        best_U[b] = r_U[0];
    }
}

// =========================================================================
// 2b. Fast Deterministic GPU Encoder for SRD (1,500x-2,400x vs exact)
//     Architecture (1024 threads = 32 waves/CU on gfx1201, <= 82 VGPRs):
//       1) Non-uniform 32^4 4D grid LUT storing K_GRID in {1, 2} nearest
//          int8x4 codebook vectors (4 MB for K=1, 8 MB for K=2; shift-indexed).
//       2) Pure-LDS 16^4 2-bit strict lower-bound bitmap (N_BM=3, 48 KiB LDS)
//          with parallel s_bm[0]+s_bm[1] loads and Wave32 survivor compaction.
//       3) Deterministic single-thread 20-iter TA calibration + deterministic
//          bitonic sort of surviving shared-g candidates by (eA, g) ascending
//          + round-synchronized Half B branch-and-bound.
//       4) Exact 4096-point FP32 refinement over top-M U candidates and direct
//          16-byte symmetric WMMA payload packing on GPU.
// =========================================================================
__device__ __forceinline__ int srd_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ int srd_dist2_q1_u32(int y0, int y1, int y2, int y3, uint32_t tp) {
    int d0 = y0 - (bfe_i32_8(tp, 0u) << 1);
    int d1 = y1 - (bfe_i32_8(tp, 8u) << 1);
    int d2 = y2 - (bfe_i32_8(tp, 16u) << 1);
    int d3 = y3 - (bfe_i32_8(tp, 24u) << 1);
    return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
}

__device__ __forceinline__ float srd_dist2_f32_u32(float y0, float y1, float y2, float y3, uint32_t tp) {
    float d0 = y0 - (float)bfe_i32_8(tp, 0u);
    float d1 = y1 - (float)bfe_i32_8(tp, 8u);
    float d2 = y2 - (float)bfe_i32_8(tp, 16u);
    float d3 = y3 - (float)bfe_i32_8(tp, 24u);
    return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
}

__device__ __forceinline__ float srd_dist2_weighted_f32_u32(
    float y0, float y1, float y2, float y3,
    float w0, float w1, float w2, float w3,
    uint32_t tp
) {
    float d0 = y0 - (float)bfe_i32_8(tp, 0u);
    float d1 = y1 - (float)bfe_i32_8(tp, 8u);
    float d2 = y2 - (float)bfe_i32_8(tp, 16u);
    float d3 = y3 - (float)bfe_i32_8(tp, 24u);
    return w0 * (d0 * d0) + w1 * (d1 * d1) + w2 * (d2 * d2) + w3 * (d3 * d3);
}

__device__ __forceinline__ int srd_wave_min_i32(int v) {
    v = min(v, __shfl_xor(v, 16, 32));
    v = min(v, __shfl_xor(v, 8, 32));
    v = min(v, __shfl_xor(v, 4, 32));
    v = min(v, __shfl_xor(v, 2, 32));
    v = min(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ int srd_wave_max_i32(int v) {
    v = max(v, __shfl_xor(v, 16, 32));
    v = max(v, __shfl_xor(v, 8, 32));
    v = max(v, __shfl_xor(v, 4, 32));
    v = max(v, __shfl_xor(v, 2, 32));
    v = max(v, __shfl_xor(v, 1, 32));
    return v;
}

template<int DMODE>
__device__ __forceinline__ uint32_t srd_bm_lookup(const uint32_t *bm, uint32_t p) {
    constexpr uint32_t sh = (DMODE == 0) ? 2u : 4u;
    uint32_t d4 = (p >> sh) & 0x0F0F0F0Fu;
    uint32_t widx = ((d4 >> 8) & 0xFu) | ((d4 >> 12) & 0xF0u) | ((d4 >> 16) & 0xF00u);
    uint32_t bsh = (d4 & 0xFu) << 1;
    return (bm[widx] >> bsh) & 3u;
}

template<int DMODE, int K_GRID, bool WEIGHTED = false>
__global__ void __launch_bounds__(1024, 1)
srd_encode_fast_kernel(
    const float * __restrict__ X_in,       // [B, 8, 4] in scale units (x / scale)
    const void * __restrict__ grid_lut,    // [32^4] uint32 (K=1) or uint2 (K=2)
    const uint8_t * __restrict__ axis_lut, // [256] mapping int8+128 -> [0..31]
    const uint32_t * __restrict__ tp_i8x4, // [4096] packed signed int8x4 codebook
    int B,
    int G_lim,
    int A_lim,
    int B_lim,
    int S_init_in,
    int K_g_target,
    int refine_M,
    uint4 * __restrict__ out_payload,
    float * __restrict__ out_err,
    const float * __restrict__ col_weights_32 = nullptr
) {
    int b = blockIdx.x;
    if (b >= B) return;

    constexpr int BDIM = 1024;
    constexpr int NWAVES = 32;
    constexpr int N_BM = 3;
    constexpr int MAX_CAND = 1536;
    static constexpr uint32_t kM0[4] = {
        kSRD_M0_0, kSRD_M0_1, kSRD_M0_2, kSRD_M0_3
    };

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ uint32_t s_bm[N_BM][4096];      // 48 KiB (also scratch for init_eA & 2048-elem sort)
    __shared__ uint8_t  s_axis[256];           // 0.25 KiB
    __shared__ float    s_x8[32];              // 0.125 KiB
    __shared__ int      s_xh_q1[4][4];         // 0.06 KiB
    __shared__ uint32_t s_m0_ord[4];           // 0.016 KiB
    __shared__ uint16_t w_q[NWAVES][64];       // 4 KiB
    __shared__ uint32_t cand_key[MAX_CAND];    // 6 KiB
    __shared__ uint16_t cand_aA[MAX_CAND];     // 3 KiB
    __shared__ int      r_err_i[NWAVES];       // 128 B
    __shared__ uint32_t r_U[NWAVES];           // 128 B
    __shared__ int      r_err2_i[NWAVES];      // 128 B
    __shared__ uint32_t r_U2[NWAVES];          // 128 B
    __shared__ uint32_t s_count;
    __shared__ int      s_TA;
    __shared__ int      s_best_tot;
    __shared__ uint32_t topU[8];
    __shared__ float    cand_tot[8];
    __shared__ uint16_t cand_priv[8][8];
    __shared__ float    s_w8[WEIGHTED ? 32 : 1]; // 0.125 KiB when WEIGHTED=true
    // Total LDS: ~62.25 KiB (WEIGHTED=false) / ~62.375 KiB (WEIGHTED=true) <= 64 KiB

    int *init_eA = reinterpret_cast<int*>(&s_bm[0][0]);
    uint16_t *init_aA = reinterpret_cast<uint16_t*>(&s_bm[0][256]);

    if (tid < 256) s_axis[tid] = axis_lut[tid];
    if (tid < 32)  s_x8[tid] = X_in[(size_t)b * 32 + tid];
    if constexpr (WEIGHTED) {
        if (tid < 32) s_w8[tid] = col_weights_32[tid];
    }
    __syncthreads();

    auto prepare_half = [&](int h) {
        if (tid == 0) {
            float norms[4];
            int ord[4] = {0, 1, 2, 3};
            for (int q = 0; q < 4; ++q) {
                float s2 = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    float v = s_x8[(h * 4 + q) * 4 + j];
                    s2 += v * v;
                }
                norms[q] = s2;
            }
            for (int i = 0; i < 4; ++i) {
                for (int j = i + 1; j < 4; ++j) {
                    if (norms[ord[j]] > norms[ord[i]]) {
                        int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp;
                    }
                }
            }
            for (int q = 0; q < 4; ++q) {
                int oq = ord[q];
                s_m0_ord[q] = kM0[oq];
                for (int j = 0; j < 4; ++j) {
                    float v = s_x8[(h * 4 + oq) * 4 + j];
                    s_xh_q1[q][j] = __float2int_rn(2.0f * v) + 62;
                }
            }
        }
        __syncthreads();
    };

    auto eval_y_q1 = [&](int y0, int y1, int y2, int y3) -> int {
        int b0 = s_axis[srd_clamp_i(((y0 + 1) >> 1) + 128, 0, 255)];
        int b1 = s_axis[srd_clamp_i(((y1 + 1) >> 1) + 128, 0, 255)];
        int b2 = s_axis[srd_clamp_i(((y2 + 1) >> 1) + 128, 0, 255)];
        int b3 = s_axis[srd_clamp_i(((y3 + 1) >> 1) + 128, 0, 255)];
        uint32_t idx = (uint32_t)((b0 << 15) | (b1 << 10) | (b2 << 5) | b3);
        if constexpr (K_GRID == 1) {
            uint32_t tp = ((const uint32_t*)grid_lut)[idx];
            return srd_dist2_q1_u32(y0, y1, y2, y3, tp);
        } else {
            uint2 tp2 = ((const uint2*)grid_lut)[idx];
            return min(srd_dist2_q1_u32(y0, y1, y2, y3, tp2.x),
                       srd_dist2_q1_u32(y0, y1, y2, y3, tp2.y));
        }
    };

    auto eval_q_i = [&](int q, uint32_t s) -> int {
        uint32_t prod = __umul24(s, s_m0_ord[q]);
        uint32_t du = (DMODE == 0) ? (prod & 0x3F3F3F3Fu) : ((prod >> 2) & 0x3F3F3F3Fu);
        int y0 = s_xh_q1[q][0] - (int)(( du        & 0xFFu) << 1);
        int y1 = s_xh_q1[q][1] - (int)(((du >>  8) & 0xFFu) << 1);
        int y2 = s_xh_q1[q][2] - (int)(((du >> 16) & 0xFFu) << 1);
        int y3 = s_xh_q1[q][3] - (int)(((du >> 24) & 0xFFu) << 1);
        return eval_y_q1(y0, y1, y2, y3);
    };

    // Bounded unroll keeps VGPRs <= 82 (zero spills, full 32-wave occupancy on gfx1201).
    auto build_bm = [&](int TA_q1sq) {
        float ta_f = (float)TA_q1sq;
        float rad = 6.4f;
        float r1 = rad + sqrtf(ta_f * (1.0f / 3.0f));
        float r2 = rad + sqrtf(ta_f * (2.0f / 3.0f));
        float r3 = rad + sqrtf(ta_f);
        int d2_t1 = (int)(r1 * r1) + 1;
        int d2_t2 = (int)(r2 * r2) + 1;
        int d2_t3 = (int)(r3 * r3) + 1;

        #pragma unroll 1
        for (int q = 0; q < N_BM; ++q) {
            int x0 = s_xh_q1[q][0];
            int x1 = s_xh_q1[q][1];
            int x2 = s_xh_q1[q][2];
            int x3 = s_xh_q1[q][3];
            for (int word_idx = tid; word_idx < 4096; word_idx += BDIM) {
                int b1 = word_idx & 15;
                int b2 = (word_idx >> 4) & 15;
                int b3 = (word_idx >> 8) & 15;
                int y1 = x1 - (b1 * 8 + 3);
                int y2 = x2 - (b2 * 8 + 3);
                int y3 = x3 - (b3 * 8 + 3);
                uint32_t packed = 0u;
                #pragma unroll 4
                for (int b0 = 0; b0 < 16; ++b0) {
                    int y0 = x0 - (b0 * 8 + 3);
                    int d2 = eval_y_q1(y0, y1, y2, y3);
                    uint32_t code = (d2 >= d2_t3) ? 3u : ((d2 >= d2_t2) ? 2u : ((d2 >= d2_t1) ? 1u : 0u));
                    packed |= (code << (b0 * 2));
                }
                s_bm[q][word_idx] = packed;
            }
        }
        __syncthreads();
    };

    auto search_one_g_plain = [&](uint32_t g, int lim, int init_cap, bool is_half_b, int &out_best_e, uint16_t &out_best_loc) {
        int bmin = init_cap;
        int lane_e = init_cap;
        uint16_t lane_loc = 0;
        for (int loc0 = 0; loc0 < lim; loc0 += 32) {
            int loc_i = loc0 + lane;
            if (loc_i < lim) {
                uint32_t loc = (uint32_t)loc_i;
                uint32_t s = is_half_b ? ((loc << 12) | g) : ((g << 10) | loc);
                int e = eval_q_i(0, s);
                if (e < bmin) {
                    e += eval_q_i(1, s);
                    if (e < bmin) {
                        e += eval_q_i(2, s);
                        if (e < bmin) {
                            e += eval_q_i(3, s);
                            if (e < lane_e) { lane_e = e; lane_loc = (uint16_t)loc; }
                        }
                    }
                }
            }
            bmin = min(bmin, srd_wave_min_i32(lane_e));
        }
        int best_e = lane_e;
        int best_loc = (int)lane_loc;
        for (int off = 16; off > 0; off >>= 1) {
            int oe = __shfl_xor(best_e, off, 32);
            int ol = __shfl_xor(best_loc, off, 32);
            if (oe < best_e || (oe == best_e && ol < best_loc)) { best_e = oe; best_loc = ol; }
        }
        out_best_e = best_e;
        out_best_loc = (uint16_t)best_loc;
    };

    auto search_one_g_bm = [&](uint32_t g, int lim, int init_cap, bool is_half_b, int &out_best_e, uint16_t &out_best_loc) {
        int bmin = init_cap;
        int lane_e = init_cap;
        uint16_t lane_loc = 0;
        int nq = 0;

        auto flush_q = [&](int take) {
            if (lane < take) {
                uint32_t loc = (uint32_t)w_q[wid][lane];
                uint32_t s = is_half_b ? ((loc << 12) | g) : ((g << 10) | loc);
                int e = eval_q_i(0, s);
                if (e < bmin) {
                    e += eval_q_i(1, s);
                    if (e < bmin) {
                        e += eval_q_i(2, s);
                        if (e < bmin) {
                            e += eval_q_i(3, s);
                            if (e < lane_e) { lane_e = e; lane_loc = (uint16_t)loc; }
                        }
                    }
                }
            }
            int rem = nq - take;
            if (lane < rem) w_q[wid][lane] = w_q[wid][lane + take];
            nq = rem;
            bmin = min(bmin, srd_wave_min_i32(lane_e));
        };

        uint32_t m0 = s_m0_ord[0];
        uint32_t m1 = s_m0_ord[1];
        uint32_t m2 = s_m0_ord[2];
        uint32_t s_base = is_half_b ? (((uint32_t)lane << 12) | g) : ((g << 10) | (uint32_t)lane);
        uint32_t s_step = is_half_b ? (32u << 12) : 32u;
        uint32_t p0 = s_base * m0;
        uint32_t p1 = s_base * m1;
        uint32_t p2 = s_base * m2;
        uint32_t dp0 = s_step * m0;
        uint32_t dp1 = s_step * m1;
        uint32_t dp2 = s_step * m2;

        for (int loc0 = 0; loc0 < lim; loc0 += 32) {
            bool alive = (loc0 + lane < lim);
            if (alive) {
                uint32_t lb = srd_bm_lookup<DMODE>(s_bm[0], p0) + srd_bm_lookup<DMODE>(s_bm[1], p1);
                alive = (lb < 3u);
                if (alive) {
                    lb += srd_bm_lookup<DMODE>(s_bm[2], p2);
                    alive = (lb < 3u);
                }
            }

            p0 += dp0; p1 += dp1; p2 += dp2;

            uint32_t mask = (uint32_t)__ballot(alive);
            if (mask) {
                int cnt = __popc(mask);
                if (alive) {
                    int pos = nq + __popc(mask & ((1u << lane) - 1u));
                    w_q[wid][pos] = (uint16_t)(loc0 + lane);
                }
                nq += cnt;
                if (nq >= 32) flush_q(32);
            }
        }
        if (nq > 0) flush_q(nq);

        int best_e = lane_e;
        int best_loc = (int)lane_loc;
        for (int off = 16; off > 0; off >>= 1) {
            int oe = __shfl_xor(best_e, off, 32);
            int ol = __shfl_xor(best_loc, off, 32);
            if (oe < best_e || (oe == best_e && ol < best_loc)) { best_e = oe; best_loc = ol; }
        }
        out_best_e = best_e;
        out_best_loc = (uint16_t)best_loc;
    };

    // ==================== HALF A ====================
    prepare_half(0);
    int S_init = srd_clamp_i(S_init_in, 1, min(G_lim, 256));

    for (int g = wid; g < S_init; g += NWAVES) {
        int be; uint16_t ba;
        search_one_g_plain((uint32_t)g, A_lim, 0x3FFFFFFF, false, be, ba);
        if (lane == 0) { init_eA[g] = be; init_aA[g] = ba; }
    }
    __syncthreads();

    // Deterministic single-thread 20-iter binary search for TA
    int want_init = (K_g_target * S_init + G_lim - 1) / G_lim;
    if (want_init < 4) want_init = 4;
    int want_margin = want_init + 8;
    if (want_margin > S_init) want_margin = S_init;

    {
        int my_lo = (tid < S_init) ? init_eA[tid] : 0x3FFFFFFF;
        int my_hi = (tid < S_init) ? init_eA[tid] : 0;
        int w_lo = srd_wave_min_i32(my_lo);
        int w_hi = srd_wave_max_i32(my_hi);
        if (lane == 0) { r_err_i[wid] = w_lo; r_U[wid] = (uint32_t)w_hi; }
        __syncthreads();
        if (tid == 0) {
            int lo = 0x3FFFFFFF, hi = 0;
            for (int w = 0; w < NWAVES; ++w) {
                lo = min(lo, r_err_i[w]);
                hi = max(hi, (int)r_U[w]);
            }
            for (int it = 0; it < 20; ++it) {
                int mid = lo + ((hi - lo) >> 1);
                int cnt = 0;
                for (int i = 0; i < S_init; ++i) {
                    if (init_eA[i] <= mid) ++cnt;
                }
                if (cnt >= want_margin) hi = mid;
                else lo = mid + 1;
            }
            s_TA = hi;
            s_count = 0u;
        }
        __syncthreads();
    }

    int TA = s_TA;
    if (tid < S_init && init_eA[tid] <= TA) {
        int pos = (int)atomicAdd(&s_count, 1u);
        if (pos < MAX_CAND) {
            uint32_t e_clamped = (uint32_t)min(init_eA[tid], 0xFFFFE);
            cand_key[pos] = (e_clamped << 12) | (uint32_t)tid;
            cand_aA[pos] = init_aA[tid];
        }
    }
    __syncthreads();

    build_bm(TA + 1);

    for (int g = S_init + wid; g < G_lim; g += NWAVES) {
        int be; uint16_t ba;
        search_one_g_bm((uint32_t)g, A_lim, TA + 1, false, be, ba);
        if (lane == 0 && be <= TA) {
            int pos = (int)atomicAdd(&s_count, 1u);
            if (pos < MAX_CAND) {
                uint32_t e_clamped = (uint32_t)min(be, 0xFFFFE);
                cand_key[pos] = (e_clamped << 12) | (uint32_t)g;
                cand_aA[pos] = ba;
            }
        }
    }
    __syncthreads();

    // Rare pathological overflow (e.g. constant/all-zero block where >MAX_CAND g's tie at eA==TA):
    // Re-collect strictly in deterministic ascending g-order so output is 100% bit-reproducible.
    if ((int)s_count > MAX_CAND) {
        if (tid == 0) s_count = 0u;
        __syncthreads();
        for (int base = 0; base < G_lim; base += NWAVES) {
            int g = base + wid;
            int be = TA + 1;
            uint16_t ba = 0;
            if (g < G_lim) {
                search_one_g_bm((uint32_t)g, A_lim, TA + 1, false, be, ba);
            }
            if (lane == 0) {
                r_err_i[wid] = be;
                r_U[wid] = (uint32_t)ba;
            }
            __syncthreads();
            if (tid == 0) {
                int cnt = (int)s_count;
                for (int w = 0; w < NWAVES && cnt < MAX_CAND; ++w) {
                    int gw = base + w;
                    if (gw < G_lim && r_err_i[w] <= TA) {
                        uint32_t e_clamped = (uint32_t)min(r_err_i[w], 0xFFFFE);
                        cand_key[cnt] = (e_clamped << 12) | (uint32_t)gw;
                        cand_aA[cnt] = (uint16_t)r_U[w];
                        ++cnt;
                    }
                }
                s_count = (uint32_t)cnt;
            }
            __syncthreads();
            if ((int)s_count >= MAX_CAND) break;
        }
    }

    int n_cand = (int)s_count;
    if (n_cand > MAX_CAND) n_cand = MAX_CAND;

    // Deterministic bitonic sort up to 2048 elements using dead s_bm[0..1] as scratch
    if (n_cand > 1) {
        uint32_t *sk = &s_bm[0][0];
        uint16_t *sa = reinterpret_cast<uint16_t*>(&s_bm[0][2048]);
        int n_sort = 1;
        while (n_sort < n_cand && n_sort < 2048) n_sort <<= 1;
        for (int i = tid; i < n_sort; i += BDIM) {
            if (i < n_cand) { sk[i] = cand_key[i]; sa[i] = cand_aA[i]; }
            else            { sk[i] = 0xFFFFFFFFu; sa[i] = 0u; }
        }
        __syncthreads();
        for (int k = 2; k <= n_sort; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < n_sort; i += BDIM) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        uint32_t ki = sk[i];
                        uint32_t kx = sk[ixj];
                        bool asc = ((i & k) == 0);
                        if ((asc && ki > kx) || (!asc && ki < kx)) {
                            sk[i] = kx; sk[ixj] = ki;
                            uint16_t ai = sa[i];
                            sa[i] = sa[ixj]; sa[ixj] = ai;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < n_cand; i += BDIM) {
            cand_key[i] = sk[i];
            cand_aA[i] = sa[i];
        }
        __syncthreads();
    }

    // ==================== HALF B (100% DETERMINISTIC) ====================
    prepare_half(1);
    if (tid == 0) s_best_tot = 0x3FFFFFFF;
    __syncthreads();

    int w_best1_e = 0x3FFFFFFF, w_best2_e = 0x3FFFFFFF;
    uint32_t w_best1_U = 0u, w_best2_U = 0u;

    auto update_w_top2 = [&](int tot, uint32_t u) {
        if (tot < w_best1_e || (tot == w_best1_e && u < w_best1_U)) {
            w_best2_e = w_best1_e; w_best2_U = w_best1_U;
            w_best1_e = tot;       w_best1_U = u;
        } else if (tot < w_best2_e || (tot == w_best2_e && u < w_best2_U)) {
            w_best2_e = tot;       w_best2_U = u;
        }
    };

    int slack = (refine_M > 1) ? 24 : 0;
    int first_b = (n_cand < NWAVES) ? n_cand : NWAVES;
    if (wid < first_b) {
        uint32_t key = cand_key[wid];
        uint32_t g = key & 0xFFFu;
        int eA = (int)(key >> 12);
        int be; uint16_t bb;
        search_one_g_plain(g, B_lim, 0x3FFFFFFF, true, be, bb);
        if (lane == 0) {
            int tot = eA + be;
            uint32_t u = ((uint32_t)cand_aA[wid]) | (g << 10) | (((uint32_t)bb) << 22);
            update_w_top2(tot, u);
            r_err_i[wid] = tot;
        }
    } else if (lane == 0) {
        r_err_i[wid] = 0x3FFFFFFF;
    }
    __syncthreads();

    if (tid == 0) {
        int bt = 0x3FFFFFFF;
        for (int w = 0; w < first_b; ++w) bt = min(bt, r_err_i[w]);
        s_best_tot = bt;
    }
    __syncthreads();

    if (n_cand > first_b) {
        int global_min_eA = (int)(cand_key[0] >> 12);
        int TB_max = s_best_tot + slack - global_min_eA;
        if (TB_max < 64) TB_max = 64;
        build_bm(TB_max);

        for (int base = first_b; base < n_cand; base += NWAVES) {
            int cur_best = s_best_tot;
            int ci = base + wid;
            int round_tot = 0x3FFFFFFF;
            if (ci < n_cand) {
                uint32_t key = cand_key[ci];
                uint32_t g = key & 0xFFFu;
                int eA = (int)(key >> 12);
                int cap = cur_best + slack - eA;
                if (cap > 0) {
                    int be; uint16_t bb;
                    search_one_g_bm(g, B_lim, cap, true, be, bb);
                    if (lane == 0 && be < cap) {
                        round_tot = eA + be;
                        uint32_t u = ((uint32_t)cand_aA[ci]) | (g << 10) | (((uint32_t)bb) << 22);
                        update_w_top2(round_tot, u);
                    }
                }
            }
            if (lane == 0) r_err_i[wid] = round_tot;
            __syncthreads();
            if (tid == 0) {
                int bt = s_best_tot;
                for (int w = 0; w < NWAVES; ++w) bt = min(bt, r_err_i[w]);
                s_best_tot = bt;
            }
            __syncthreads();
        }
    }

    if (lane == 0) {
        r_err_i[wid]  = w_best1_e; r_U[wid]  = w_best1_U;
        r_err2_i[wid] = w_best2_e; r_U2[wid] = w_best2_U;
    }
    __syncthreads();

    int m_lim = srd_clamp_i(refine_M, 1, 8);
    if (tid == 0) {
        int chosen = 0;
        for (int m = 0; m < m_lim; ++m) {
            int be = 0x3FFFFFFF;
            uint32_t bu = 0xFFFFFFFFu;
            int bi = -1, bslot = 0;
            for (int w = 0; w < NWAVES; ++w) {
                if (r_err_i[w] < be || (r_err_i[w] == be && r_U[w] < bu)) {
                    be = r_err_i[w]; bu = r_U[w]; bi = w; bslot = 1;
                }
                if (r_err2_i[w] < be || (r_err2_i[w] == be && r_U2[w] < bu)) {
                    be = r_err2_i[w]; bu = r_U2[w]; bi = w; bslot = 2;
                }
            }
            if (bi < 0 || be >= 0x3FFFFFFF) break;
            topU[chosen++] = bu;
            if (bslot == 1) r_err_i[bi] = 0x3FFFFFFF;
            else            r_err2_i[bi] = 0x3FFFFFFF;
        }
        if (chosen == 0) { topU[0] = 0u; chosen = 1; }
        s_count = (uint32_t)chosen;
    }
    __syncthreads();
    m_lim = (int)s_count;

    // Exact 4096-point FP32 refinement & 16-byte symmetric WMMA pack
    float *r_err_f = reinterpret_cast<float*>(r_err_i);
    for (int m = 0; m < m_lim; ++m) {
        uint32_t u = topU[m];
        uint32_t sA = u & 0x3FFFFFu;
        uint32_t sB = u >> 10;
        float tot_m = 0.0f;
        for (int g = 0; g < 8; ++g) {
            uint32_t s = (g < 4) ? sA : sB;
            uint32_t prod = __umul24(s, kM0[g & 3]);
            uint32_t du = (DMODE == 0) ? (prod & 0x3F3F3F3Fu) : ((prod >> 2) & 0x3F3F3F3Fu);
            float y0 = s_x8[4 * g + 0] - (float)((int)( du        & 0xFFu) - 31);
            float y1 = s_x8[4 * g + 1] - (float)((int)((du >>  8) & 0xFFu) - 31);
            float y2 = s_x8[4 * g + 2] - (float)((int)((du >> 16) & 0xFFu) - 31);
            float y3 = s_x8[4 * g + 3] - (float)((int)((du >> 24) & 0xFFu) - 31);

            float my_e = 1e30f;
            int my_p = 0;
            if constexpr (WEIGHTED) {
                float w0 = s_w8[4 * g + 0];
                float w1 = s_w8[4 * g + 1];
                float w2 = s_w8[4 * g + 2];
                float w3 = s_w8[4 * g + 3];
                for (int k = tid; k < 4096; k += BDIM) {
                    float e = srd_dist2_weighted_f32_u32(y0, y1, y2, y3, w0, w1, w2, w3, tp_i8x4[k]);
                    if (e < my_e) { my_e = e; my_p = k; }
                }
            } else {
                for (int k = tid; k < 4096; k += BDIM) {
                    float e = srd_dist2_f32_u32(y0, y1, y2, y3, tp_i8x4[k]);
                    if (e < my_e) { my_e = e; my_p = k; }
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                float oe = __shfl_xor(my_e, off, 32);
                int op = __shfl_xor(my_p, off, 32);
                if (oe < my_e || (oe == my_e && op < my_p)) { my_e = oe; my_p = op; }
            }
            if (lane == 0) { r_err_f[wid] = my_e; r_U[wid] = (uint32_t)my_p; }
            __syncthreads();
            if (tid == 0) {
                float be = r_err_f[0];
                uint32_t bp = r_U[0];
                for (int w = 1; w < NWAVES; ++w) {
                    if (r_err_f[w] < be || (r_err_f[w] == be && r_U[w] < bp)) {
                        be = r_err_f[w]; bp = r_U[w];
                    }
                }
                tot_m += be;
                cand_priv[m][g] = (uint16_t)bp;
            }
            __syncthreads();
        }
        if (tid == 0) cand_tot[m] = tot_m;
        __syncthreads();
    }

    if (tid == 0) {
        int best_m = 0;
        float best_e = cand_tot[0];
        for (int m = 1; m < m_lim; ++m) {
            if (cand_tot[m] < best_e || (cand_tot[m] == best_e && topU[m] < topU[best_m])) {
                best_e = cand_tot[m]; best_m = m;
            }
        }
        uint32_t u = topU[best_m];
        uint32_t p0 = cand_priv[best_m][0], p1 = cand_priv[best_m][1];
        uint32_t p2 = cand_priv[best_m][2], p3 = cand_priv[best_m][3];
        uint32_t p4 = cand_priv[best_m][4], p5 = cand_priv[best_m][5];
        uint32_t p6 = cand_priv[best_m][6], p7 = cand_priv[best_m][7];

        uint4 pay;
        pay.x = u;
        pay.y = p0 | (p1 << 12) | ((p4 & 0xFFu) << 24);
        pay.z = ((p4 >> 8) & 0xFu) | (p5 << 4) | (((p6 >> 8) & 0xFu) << 16) | (p7 << 20);
        pay.w = p2 | (p3 << 12) | ((p6 & 0xFFu) << 24);
        out_payload[b] = pay;
        out_err[b] = best_e;
    }
}

// Exact Overlap32-G12 GPU Encoder (for exact paired comparison on the same 2,048 blocks).
__global__ void g12_encode_exact(
    const float * __restrict__ cost_in,   // [B, 32, 512] min_p (x_i - scale*T[p,h])^2
    int B,
    uint32_t * __restrict__ best_U,
    float * __restrict__ best_err
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    __shared__ float s_cost[16 * 512];    // 32 KiB
    __shared__ float bestA[4096];         // 16 KiB
    __shared__ uint16_t argA[4096];       //  8 KiB
    __shared__ float r_err[256];
    __shared__ uint32_t r_U[256];

    auto load_half_cost = [&](int h) {
        const float *cp = cost_in + ((size_t)b * 32 + h * 16) * 512;
        for (int i = tid; i < 16 * 512; i += bdim) s_cost[i] = cp[i];
        __syncthreads();
    };

    auto eval_half = [&](uint32_t s) -> float {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t h = (__umul24(s, kG12_A22[i]) >> 13) & 511u;
            tot += s_cost[i * 512 + h];
        }
        return tot;
    };

    load_half_cost(0);
    for (int g = tid; g < 4096; g += bdim) {
        float bmin = 1e30f;
        uint16_t ba = 0;
        uint32_t gb = ((uint32_t)g) << 10;
        for (uint32_t a = 0; a < 1024; ++a) {
            float e = eval_half(gb | a);
            if (e < bmin) { bmin = e; ba = (uint16_t)a; }
        }
        bestA[g] = bmin;
        argA[g] = ba;
    }
    __syncthreads();

    load_half_cost(1);
    float tb = 1e30f;
    uint32_t tu = 0;
    for (int g = tid; g < 4096; g += bdim) {
        float bmin = 1e30f;
        uint32_t bb = 0;
        for (uint32_t bl = 0; bl < 1024; ++bl) {
            float e = eval_half((bl << 12) | (uint32_t)g);
            if (e < bmin) { bmin = e; bb = bl; }
        }
        float tot = bestA[g] + bmin;
        if (tot < tb) {
            tb = tot;
            tu = ((uint32_t)argA[g]) | (((uint32_t)g) << 10) | (bb << 22);
        }
    }

    r_err[tid] = tb;
    r_U[tid] = tu;
    __syncthreads();
    for (int st = bdim / 2; st > 0; st >>= 1) {
        if (tid < st && r_err[tid + st] < r_err[tid]) {
            r_err[tid] = r_err[tid + st];
            r_U[tid] = r_U[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        best_err[b] = r_err[0];
        best_U[b] = r_U[0];
    }
}

// =========================================================================
// 3. WMMA-Aligned 16-Weight Pair Decoders (Shared by Proxy & Fused WMMA GEMM)
//    MODE:
//      0: SRD-raw0-u8   (p & 0x3F3F3F3F, unsigned B for WMMA iu8)
//      1: SRD-raw2-u8   ((p>>2) & 0x3F3F3F3F, unsigned B for WMMA iu8)
//      2: SRD-raw0-i8   (p & 0x3F3F3F3F, signed INT8 with ^0x80808080)
//      3: SRD-raw2-i8   ((p>>2) & 0x3F3F3F3F, signed INT8 with ^0x80808080)
//      4: G12-i8          (Overlap32-G12 mul24, 4 KiB LDS, signed INT8)
//      5: EXL3-u8         (Hand-tuned EXL3-INT8 mul24, unsigned B for WMMA iu8)
//      6: EXL3-i8         (Hand-tuned EXL3-INT8 mul24, signed INT8)
//      7: INT8-dense      (Uncompressed 8 bpw INT8 baseline, GEMM only)
// =========================================================================
__device__ __forceinline__ uint32_t g12_p3(uint4 w, int i) {
    int pos = 32 + 3 * i;
    int word = pos >> 5;
    int off = pos & 31;
    uint32_t cur = (word == 1) ? w.y : ((word == 2) ? w.z : w.w);
    if (off <= 29) {
        return bfe_u32(cur, off, 3u);
    } else {
        uint32_t nxt = (word == 1) ? w.z : ((word == 2) ? w.w : 0u);
        return alignbit_b32(nxt, cur, off) & 7u;
    }
}

template<int MODE>
__device__ __forceinline__ void decode_16w_pair(
    uint4 w, uint32_t mA, uint32_t mB, int sub_half,
    const uint32_t * __restrict__ s_lut,
    v2i &b0, v2i &b1
) {
    if constexpr (MODE <= 3) {
        uint32_t lo_w = sub_half ? w.w : w.y;
        uint32_t hi_w = sub_half ? (w.z >> 16) : w.z;

        uint32_t pA0 = lo_w & 0xFFFu;
        uint32_t pA1 = (lo_w >> 12) & 0xFFFu;
        uint32_t pB0 = alignbit_b32(hi_w, lo_w, 24u) & 0xFFFu;
        uint32_t pB1 = (hi_w >> 4) & 0xFFFu;

        uint32_t vpA0 = s_lut[pA0];
        uint32_t vpA1 = s_lut[pA1];
        uint32_t vpB0 = s_lut[pB0];
        uint32_t vpB1 = s_lut[pB1];

        uint32_t sA = w.x & 0x3FFFFFu;
        uint32_t sB = w.x >> 10;

        uint32_t qA0 = __umul24(sA, mA);
        uint32_t qA1 = __umul24(sA, mB);
        uint32_t qB0 = __umul24(sB, mA);
        uint32_t qB1 = __umul24(sB, mB);

        uint32_t dA0, dA1, dB0, dB1;
        if constexpr (MODE == 0 || MODE == 2) {
            dA0 = qA0 & 0x3F3F3F3Fu;
            dA1 = qA1 & 0x3F3F3F3Fu;
            dB0 = qB0 & 0x3F3F3F3Fu;
            dB1 = qB1 & 0x3F3F3F3Fu;
        } else {
            dA0 = (qA0 >> 2) & 0x3F3F3F3Fu;
            dA1 = (qA1 >> 2) & 0x3F3F3F3Fu;
            dB0 = (qB0 >> 2) & 0x3F3F3F3Fu;
            dB1 = (qB1 >> 2) & 0x3F3F3F3Fu;
        }

        uint32_t rA0 = vpA0 + dA0;
        uint32_t rA1 = vpA1 + dA1;
        uint32_t rB0 = vpB0 + dB0;
        uint32_t rB1 = vpB1 + dB1;
        if constexpr (MODE == 2 || MODE == 3) {
            rA0 ^= 0x80808080u; rA1 ^= 0x80808080u;
            rB0 ^= 0x80808080u; rB1 ^= 0x80808080u;
        }
        b0[0] = (int)rA0; b0[1] = (int)rA1;
        b1[0] = (int)rB0; b1[1] = (int)rB1;
    } else if constexpr (MODE == 4) {
        const int8_t *tab = reinterpret_cast<const int8_t *>(s_lut);
        uint32_t sA = w.x & 0x3FFFFFu;
        uint32_t sB = w.x >> 10;
        int base_a = sub_half * 8;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t ss = (half == 0) ? sA : sB;
            int base_i = half * 16 + sub_half * 8;
            v2i out;
            #pragma unroll
            for (int d = 0; d < 2; ++d) {
                uint32_t pk = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int i = base_i + d * 4 + j;
                    uint32_t h = (__umul24(ss, kG12_A22[base_a + d * 4 + j]) >> 13) & 511u;
                    uint32_t p = g12_p3(w, i);
                    uint32_t bv = (uint8_t)tab[(p << 9) | h];
                    pk |= (bv << (8 * j));
                }
                out[d] = (int)pk;
            }
            if (half == 0) b0 = out; else b1 = out;
        }
    } else {
        uint32_t lo0 = sub_half ? w.y : w.x;
        uint32_t hi0 = sub_half ? w.z : w.y;
        uint32_t lo1 = sub_half ? w.w : w.z;
        uint32_t hi1 = sub_half ? w.x : w.w;
        auto exl3_4 = [](uint32_t lo, uint32_t hi, int sb) -> uint32_t {
            uint32_t q = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int bit = sb + 4 * j;
                uint32_t st = (bit <= 16) ? bfe_u32(lo, bit, 16u) : (alignbit_b32(hi, lo, bit) & 0xFFFFu);
                uint32_t prod = __umul24(st, 0x00DCD12Du);
                uint32_t b3 = udot4_u8(prod, 0x01010101u, 3u);
                q |= ((b3 >> 2u) << (8 * j));
            }
            if constexpr (MODE == 6) q ^= 0x80808080u;
            return q;
        };
        b0[0] = (int)exl3_4(lo0, hi0, 0);
        b0[1] = (int)exl3_4(lo0, hi0, 16);
        b1[0] = (int)exl3_4(lo1, hi1, 0);
        b1[1] = (int)exl3_4(lo1, hi1, 16);
    }
}

// =========================================================================
// 4. Compute-Bound Decode Proxy (16 weights/iter/thread, exact WMMA path)
// =========================================================================
template<int MODE>
__global__ void proxy_opt(
    const uint4 * __restrict__ pay,
    const uint32_t * __restrict__ glut,
    const uint32_t * __restrict__ act,
    int * __restrict__ out,
    int nb, int reps
) {
    __shared__ uint32_t s_lut[4096];
    if constexpr (MODE <= 3) {
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_lut[i] = glut[i];
        __syncthreads();
    } else if constexpr (MODE == 4) {
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) s_lut[i] = glut[i];
        __syncthreads();
    }
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    int sub_half = (threadIdx.x >> 4) & 1;
    uint32_t mA = sub_half ? kSRD_M0_2 : kSRD_M0_0;
    uint32_t mB = sub_half ? kSRD_M0_3 : kSRD_M0_1;
    uint4 w = pay[b];
    uint32_t a0 = act[0], a1 = act[1];
    int acc = 0;
    for (int r = 0; r < reps; ++r) {
        w.x += 0x9E3779B1u; w.y += 0x85EBCA77u; w.z += 0xC2B2AE3Du; w.w += 0x27D4EB2Fu;
        v2i b0, b1;
        decode_16w_pair<MODE>(w, mA, mB, sub_half, s_lut, b0, b1);
        acc = sdot4_i8((uint32_t)b0[0], a0, acc);
        acc = sdot4_i8((uint32_t)b0[1], a1, acc);
        acc = sdot4_i8((uint32_t)b1[0], a0, acc);
        acc = sdot4_i8((uint32_t)b1[1], a1, acc);
    }
    out[b] = acc;
}

// =========================================================================
// 5. Actual Fused WMMA GEMM: C[M, N] = A[M, K] @ B_deq[N, K]^T
// =========================================================================
template<int MODE, int MT>
__global__ void wmma_gemm_opt(
    const int8_t * __restrict__ A,
    const uint4 * __restrict__ W_blocks,
    const uint32_t * __restrict__ glut,
    const int * __restrict__ row_sum_A,
    int * __restrict__ C,
    int M, int N, int K
) {
    __shared__ uint32_t s_lut[4096];
    if constexpr (MODE <= 3) {
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_lut[i] = glut[i];
        __syncthreads();
    } else if constexpr (MODE == 4) {
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) s_lut[i] = glut[i];
        __syncthreads();
    }

    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col_in_tile = lane & 15;
    int sub_half = lane >> 4;
    uint32_t mA = sub_half ? kSRD_M0_2 : kSRD_M0_0;
    uint32_t mB = sub_half ? kSRD_M0_3 : kSRD_M0_1;

    int m_block = blockIdx.y * (MT * 16);
    int n_tile = blockIdx.x * 4 + wave_id;
    int n_base = n_tile * 16;
    if (n_base >= N) return;

    v8i acc[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt] = {0, 0, 0, 0, 0, 0, 0, 0};

    int K32 = K >> 5;
    const uint4 *w_tile = W_blocks + (size_t)n_tile * K32 * 16;
    constexpr bool B_SIGNED = (MODE == 2 || MODE == 3 || MODE == 4 || MODE == 6 || MODE == 7);

    for (int k32 = 0; k32 < K32; ++k32) {
        int k_base = k32 << 5;
        v2i b0, b1;
        if constexpr (MODE == 7) {
            const int8_t *wp = reinterpret_cast<const int8_t *>(W_blocks)
                             + ((size_t)n_tile * K32 + k32) * 16 * 32 + col_in_tile * 32;
            const int *wp0 = reinterpret_cast<const int *>(wp + sub_half * 8);
            const int *wp1 = reinterpret_cast<const int *>(wp + 16 + sub_half * 8);
            b0[0] = wp0[0]; b0[1] = wp0[1];
            b1[0] = wp1[0]; b1[1] = wp1[1];
        } else {
            uint4 w = w_tile[(size_t)k32 * 16 + col_in_tile];
            decode_16w_pair<MODE>(w, mA, mB, sub_half, s_lut, b0, b1);
        }

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int row = m_block + mt * 16 + col_in_tile;
            const int *ap0 = reinterpret_cast<const int *>(A + (size_t)row * K + k_base + sub_half * 8);
            v2i a0 = {ap0[0], ap0[1]};
            acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, B_SIGNED, b0, acc[mt], false);
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int row = m_block + mt * 16 + col_in_tile;
            const int *ap1 = reinterpret_cast<const int *>(A + (size_t)row * K + k_base + 16 + sub_half * 8);
            v2i a1 = {ap1[0], ap1[1]};
            acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, B_SIGNED, b1, acc[mt], false);
        }
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int row0 = m_block + mt * 16 + sub_half * 8;
        int col = n_base + col_in_tile;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int val = acc[mt][i];
            if constexpr (!B_SIGNED) {
                val -= 128 * row_sum_A[row0 + i];
            }
            C[(size_t)(row0 + i) * N + col] = val;
        }
    }
}

extern "C" {

int srd_decode_launch(int dmode, const void *payload, const void *tp_biased,
                        void *out_u32, int nb, int block) {
    int grid = (nb + block - 1) / block;
    if (dmode == 0) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(srd_decode_standalone<0>), dim3(grid), dim3(block), 0, 0,
            (const uint4*)payload, (const uint32_t*)tp_biased, (uint32_t*)out_u32, nb);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(srd_decode_standalone<1>), dim3(grid), dim3(block), 0, 0,
            (const uint4*)payload, (const uint32_t*)tp_biased, (uint32_t*)out_u32, nb);
    }
    return (int)hipGetLastError();
}

int srd_encode_launch(int dmode, const void *X_in, const void *tp_h4,
                        const void *tp_n2_f, int B, void *best_U, void *best_err) {
    if (dmode == 0) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(srd_encode_exact<0>), dim3(B), dim3(256), 0, 0,
            (const float*)X_in, (const Half4*)tp_h4, (const float*)tp_n2_f, B,
            (uint32_t*)best_U, (float*)best_err);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(srd_encode_exact<1>), dim3(B), dim3(256), 0, 0,
            (const float*)X_in, (const Half4*)tp_h4, (const float*)tp_n2_f, B,
            (uint32_t*)best_U, (float*)best_err);
    }
    return (int)hipGetLastError();
}

int srd_encode_fast_launch(
    int dmode, int k_grid,
    const void *X_in, const void *grid_lut, const void *axis_lut, const void *tp_i8x4,
    int B, int G_lim, int A_lim, int B_lim, int S_init, int K_g_target, int refine_M,
    void *out_payload, void *out_err
) {
    if (B <= 0) return 0;
#define LAUNCH_FAST(DM, KG) \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(srd_encode_fast_kernel<DM, KG, false>), dim3(B), dim3(1024), 0, 0, \
        (const float*)X_in, grid_lut, (const uint8_t*)axis_lut, (const uint32_t*)tp_i8x4, \
        B, G_lim, A_lim, B_lim, S_init, K_g_target, refine_M, (uint4*)out_payload, (float*)out_err, \
        (const float*)nullptr)
    if (dmode == 0) {
        if (k_grid == 1) LAUNCH_FAST(0, 1);
        else LAUNCH_FAST(0, 2);
    } else {
        if (k_grid == 1) LAUNCH_FAST(1, 1);
        else LAUNCH_FAST(1, 2);
    }
#undef LAUNCH_FAST
    return (int)hipGetLastError();
}

int srd_encode_fast_weighted_launch(
    int dmode, int k_grid,
    const void *X_in, const void *grid_lut, const void *axis_lut, const void *tp_i8x4,
    const void *col_weights_32,
    int B, int G_lim, int A_lim, int B_lim, int S_init, int K_g_target, int refine_M,
    void *out_payload, void *out_err
) {
    if (B <= 0) return 0;
    if (col_weights_32 == nullptr) {
        return srd_encode_fast_launch(
            dmode, k_grid, X_in, grid_lut, axis_lut, tp_i8x4,
            B, G_lim, A_lim, B_lim, S_init, K_g_target, refine_M, out_payload, out_err
        );
    }
#define LAUNCH_FAST_W(DM, KG) \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(srd_encode_fast_kernel<DM, KG, true>), dim3(B), dim3(1024), 0, 0, \
        (const float*)X_in, grid_lut, (const uint8_t*)axis_lut, (const uint32_t*)tp_i8x4, \
        B, G_lim, A_lim, B_lim, S_init, K_g_target, refine_M, (uint4*)out_payload, (float*)out_err, \
        (const float*)col_weights_32)
    if (dmode == 0) {
        if (k_grid == 1) LAUNCH_FAST_W(0, 1);
        else LAUNCH_FAST_W(0, 2);
    } else {
        if (k_grid == 1) LAUNCH_FAST_W(1, 1);
        else LAUNCH_FAST_W(1, 2);
    }
#undef LAUNCH_FAST_W
    return (int)hipGetLastError();
}

int g12_encode_launch(const void *cost_in, int B, void *best_U, void *best_err) {
    hipLaunchKernelGGL(g12_encode_exact, dim3(B), dim3(256), 0, 0,
        (const float*)cost_in, B, (uint32_t*)best_U, (float*)best_err);
    return (int)hipGetLastError();
}

int srd_proxy_launch(int mode, const void *pay, const void *glut, const void *act,
                       void *out, int nb, int reps) {
    dim3 g((nb + 255) / 256), b(256);
    if (mode == 0) hipLaunchKernelGGL(HIP_KERNEL_NAME(proxy_opt<0>), g, b, 0, 0, (const uint4*)pay, (const uint32_t*)glut, (const uint32_t*)act, (int*)out, nb, reps);
    else if (mode == 1) hipLaunchKernelGGL(HIP_KERNEL_NAME(proxy_opt<1>), g, b, 0, 0, (const uint4*)pay, (const uint32_t*)glut, (const uint32_t*)act, (int*)out, nb, reps);
    else if (mode == 2) hipLaunchKernelGGL(HIP_KERNEL_NAME(proxy_opt<2>), g, b, 0, 0, (const uint4*)pay, (const uint32_t*)glut, (const uint32_t*)act, (int*)out, nb, reps);
    else if (mode == 3) hipLaunchKernelGGL(HIP_KERNEL_NAME(proxy_opt<3>), g, b, 0, 0, (const uint4*)pay, (const uint32_t*)glut, (const uint32_t*)act, (int*)out, nb, reps);
    else if (mode == 4) hipLaunchKernelGGL(HIP_KERNEL_NAME(proxy_opt<4>), g, b, 0, 0, (const uint4*)pay, (const uint32_t*)glut, (const uint32_t*)act, (int*)out, nb, reps);
    else if (mode == 5) hipLaunchKernelGGL(HIP_KERNEL_NAME(proxy_opt<5>), g, b, 0, 0, (const uint4*)pay, (const uint32_t*)glut, (const uint32_t*)act, (int*)out, nb, reps);
    else if (mode == 6) hipLaunchKernelGGL(HIP_KERNEL_NAME(proxy_opt<6>), g, b, 0, 0, (const uint4*)pay, (const uint32_t*)glut, (const uint32_t*)act, (int*)out, nb, reps);
    return (int)hipGetLastError();
}

int srd_wmma_launch(int mode, int mt, const void *A, const void *W, const void *glut,
                      const void *rs, void *C, int M, int N, int K) {
    dim3 g((N + 63) / 64, M / (mt * 16)), b(128);
#define D(MOD, MTT) hipLaunchKernelGGL(HIP_KERNEL_NAME(wmma_gemm_opt<MOD, MTT>), g, b, 0, 0, (const int8_t*)A, (const uint4*)W, (const uint32_t*)glut, (const int*)rs, (int*)C, M, N, K)
    if (mt == 1) {
        if (mode == 0) D(0, 1); else if (mode == 1) D(1, 1); else if (mode == 2) D(2, 1);
        else if (mode == 3) D(3, 1); else if (mode == 4) D(4, 1); else if (mode == 5) D(5, 1);
        else if (mode == 6) D(6, 1); else if (mode == 7) D(7, 1);
    } else if (mt == 2) {
        if (mode == 0) D(0, 2); else if (mode == 1) D(1, 2); else if (mode == 2) D(2, 2);
        else if (mode == 3) D(3, 2); else if (mode == 4) D(4, 2); else if (mode == 5) D(5, 2);
        else if (mode == 6) D(6, 2); else if (mode == 7) D(7, 2);
    } else if (mt == 4) {
        if (mode == 0) D(0, 4); else if (mode == 1) D(1, 4); else if (mode == 2) D(2, 4);
        else if (mode == 3) D(3, 4); else if (mode == 4) D(4, 4); else if (mode == 5) D(5, 4);
        else if (mode == 6) D(6, 4); else if (mode == 7) D(7, 4);
    }
#undef D
    return (int)hipGetLastError();
}

}
