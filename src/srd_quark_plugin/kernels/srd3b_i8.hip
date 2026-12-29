// SRD-3b -> signed INT8 (W3A8 / iu8 WMMA) & 1-Launch Unified 3-Band iu8 WMMA GEMM
// for AMD RDNA4 (gfx1201 / Wave32).
//
// SRD-3b (i8) Format: 32 weights per 12-byte payload = strictly 3.000 payload bpw, stateless decode.
// WMMA-aligned 96-bit payload (3 x uint32 little-endian):
//   w0 = U = local_a (10b) | shared_g (12b) | local_b (10b)
//            sA = U & 0x3FFFFF (22b, groups q=0..3 / weights 0..15)
//            sB = U >> 10      (22b, groups q=4..7 / weights 16..31)
//   w1 = p0 (8b) | p1 (8b) | p4 (8b) | p5 (8b)   [sub_half=0: lanes 0..15, k=0..7 & 16..23]
//   w2 = p2 (8b) | p3 (8b) | p6 (8b) | p7 (8b)   [sub_half=1: lanes 16..31, k=8..15 & 24..31]
//
// SoA GPU Tile Layout for 16 rows x 32 cols = 192 B (48 x uint32):
//   tile[0..15]  = w0[0..15] (64 B, broadcast across half-waves by row = lane & 15)
//   tile[16..31] = w1[0..15] (64 B, read by lanes 0..15)
//   tile[32..47] = w2[0..15] (64 B, read by lanes 16..31)
//   -> Lanes 0..31 read tile[16 + lane] as ONE 128 B fully coalesced global_load_b32!
//
// Codebook: Tp_3b[256] of 4 packed biased uint8 bytes (1 KiB LDS).
//   Each byte stores (tp_i8 + 97) in [2..192], where tp_i8 in [-95..+95].
//   d = (DMODE == 0) ? (__umul24(s, M0[q]) & 0x3F3F3F3Fu) : ((__umul24(s, M0[q]) >> 2) & 0x3F3F3F3Fu)
//   i8x4 = (Tp_3b[p] + d) ^ 0x80808080u   (zero carry, signed INT8 [-126..+127])
//
// Unified 3-Band iu8 WMMA GEMM (1 launch, heavy-first wave-level dispatch, zero K-loop branches):
//   [0 .. N_dense)              : Dense INT8 (8 bpw, 512 B / 16x32 tile)
//   [N_dense .. N_dense + N_4b) : SRD-4b     (4 bpw, 256 B / 16x32 tile, 16 KiB LDS)
//   [N_dense + N_4b .. N)       : SRD-3b->i8 (3 bpw, 192 B / 16x32 tile,  1 KiB LDS)

#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

// Frozen 24-bit odd multipliers (shared with SRD-4b kernels/srd.hip).
static constexpr uint32_t kSRD3I8_M0_0 = 0x9E3779u;
static constexpr uint32_t kSRD3I8_M0_1 = 0x85EBCDu;
static constexpr uint32_t kSRD3I8_M0_2 = 0xC2B2AFu;
static constexpr uint32_t kSRD3I8_M0_3 = 0x6B43A9u;

__device__ __constant__ uint32_t kSRD3I8_M0[4] = {
    kSRD3I8_M0_0, kSRD3I8_M0_1, kSRD3I8_M0_2, kSRD3I8_M0_3
};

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

__device__ __forceinline__ int srd3i8_clamp_i(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ int srd3i8_wave_min_i32(int v) {
    v = min(v, __shfl_xor(v, 16, 32));
    v = min(v, __shfl_xor(v, 8, 32));
    v = min(v, __shfl_xor(v, 4, 32));
    v = min(v, __shfl_xor(v, 2, 32));
    v = min(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ int srd3i8_wave_max_i32(int v) {
    v = max(v, __shfl_xor(v, 16, 32));
    v = max(v, __shfl_xor(v, 8, 32));
    v = max(v, __shfl_xor(v, 4, 32));
    v = max(v, __shfl_xor(v, 2, 32));
    v = max(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ int srd3i8_dist2_q1_u32(int y0, int y1, int y2, int y3, uint32_t tp_i8x4) {
    int d0 = y0 - (bfe_i32_8(tp_i8x4,  0u) << 1);
    int d1 = y1 - (bfe_i32_8(tp_i8x4,  8u) << 1);
    int d2 = y2 - (bfe_i32_8(tp_i8x4, 16u) << 1);
    int d3 = y3 - (bfe_i32_8(tp_i8x4, 24u) << 1);
    return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
}

__device__ __forceinline__ float srd3i8_dist2_f32_u32(float y0, float y1, float y2, float y3, uint32_t tp_i8x4) {
    float d0 = y0 - (float)bfe_i32_8(tp_i8x4,  0u);
    float d1 = y1 - (float)bfe_i32_8(tp_i8x4,  8u);
    float d2 = y2 - (float)bfe_i32_8(tp_i8x4, 16u);
    float d3 = y3 - (float)bfe_i32_8(tp_i8x4, 24u);
    return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
}

__device__ __forceinline__ float srd3i8_dist2_weighted_f32_u32(
    float y0, float y1, float y2, float y3,
    float w0, float w1, float w2, float w3,
    uint32_t tp_i8x4
) {
    float d0 = y0 - (float)bfe_i32_8(tp_i8x4,  0u);
    float d1 = y1 - (float)bfe_i32_8(tp_i8x4,  8u);
    float d2 = y2 - (float)bfe_i32_8(tp_i8x4, 16u);
    float d3 = y3 - (float)bfe_i32_8(tp_i8x4, 24u);
    return w0 * (d0 * d0) + w1 * (d1 * d1) + w2 * (d2 * d2) + w3 * (d3 * d3);
}

template<int DMODE>
__device__ __forceinline__ uint32_t srd3i8_bm_lookup(const uint32_t * __restrict__ bm, uint32_t prod) {
    uint32_t b0, b1, b2, b3;
    if constexpr (DMODE == 0) {
        b0 = (prod >>  2) & 15u;
        b1 = (prod >> 10) & 15u;
        b2 = (prod >> 18) & 15u;
        b3 = (prod >> 26) & 15u;
    } else {
        b0 = (prod >>  4) & 15u;
        b1 = (prod >> 12) & 15u;
        b2 = (prod >> 20) & 15u;
        b3 = (prod >> 28) & 15u;
    }
    uint32_t word = bm[b1 | (b2 << 4) | (b3 << 8)];
    return (word >> (b0 << 1)) & 3u;
}

// =========================================================================
// 1. Standalone Bit-Exact Decoder (12 B payload [nb, 3] -> 32 signed INT8)
// =========================================================================
template<int DMODE>
__global__ void srd3b_i8_decode_standalone(
    const uint32_t * __restrict__ payload,   // [nb * 3]
    const uint32_t * __restrict__ tp_biased, // [256]
    uint32_t * __restrict__ out_u32,         // [nb * 8]
    int nb
) {
    __shared__ uint32_t s_tp[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_tp[i] = tp_biased[i];
    }
    __syncthreads();

    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;

    const uint32_t *wp = payload + (size_t)b * 3;
    uint32_t w0 = wp[0];
    uint32_t w1 = wp[1];
    uint32_t w2 = wp[2];

    uint32_t sA = w0 & 0x3FFFFFu;
    uint32_t sB = w0 >> 10;

    uint32_t p[8];
    p[0] =  w1        & 0xFFu;
    p[1] = (w1 >>  8) & 0xFFu;
    p[2] =  w2        & 0xFFu;
    p[3] = (w2 >>  8) & 0xFFu;
    p[4] = (w1 >> 16) & 0xFFu;
    p[5] = (w1 >> 24) & 0xFFu;
    p[6] = (w2 >> 16) & 0xFFu;
    p[7] = (w2 >> 24) & 0xFFu;

    uint32_t *dst = out_u32 + (size_t)b * 8;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint32_t s = (g < 4) ? sA : sB;
        uint32_t prod = __umul24(s, kSRD3I8_M0[g & 3]);
        uint32_t d = (DMODE == 0) ? (prod & 0x3F3F3F3Fu) : ((prod >> 2) & 0x3F3F3F3Fu);
        dst[g] = (s_tp[p[g]] + d) ^ 0x80808080u;
    }
}

// =========================================================================
// 2. Fast Deterministic GPU Encoder for SRD-3b -> i8 (P=256, 12 B pack)
//    Same 32^4 LUT + 16^4 LDS lower-bound + bitonic sort + Half B B&B +
//    exact 256-point FP32 refinement (with optional diagonal Hessian weights).
// =========================================================================
template<int DMODE, int K_GRID, bool WEIGHTED>
__global__ void srd3b_i8_encode_fast_kernel(
    const float * __restrict__ X_in,          // [B, 32] in scale units (x / scale)
    const void * __restrict__ grid_lut,       // [32^4] uint32 (K_GRID=1) or uint2 (K_GRID=2)
    const uint8_t * __restrict__ axis_lut,    // [256] mapping int8+128 -> bin 0..31
    const uint32_t * __restrict__ tp_i8x4,    // [256] exact signed int8x4 codebook
    int B,
    int G_lim,
    int A_lim,
    int B_lim,
    int S_init_in,
    int K_g_target,
    int refine_M,
    uint32_t * __restrict__ out_payload,      // [B * 3] packed 12 B WMMA-aligned payload
    float * __restrict__ out_err,             // [B] exact FP32 squared error in scale units
    const float * __restrict__ col_weights_32 // [32] or nullptr when WEIGHTED=false
) {
    int b = blockIdx.x;
    if (b >= B) return;

    constexpr int BDIM = 1024;
    constexpr int NWAVES = 32;
    constexpr int N_BM = 3;
    constexpr int MAX_CAND = 1536;
    static constexpr uint32_t kM0[4] = {
        kSRD3I8_M0_0, kSRD3I8_M0_1, kSRD3I8_M0_2, kSRD3I8_M0_3
    };

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ uint32_t s_bm[N_BM][4096];        // 48 KiB
    __shared__ uint32_t s_tp256[256];            //  1 KiB (exact 256-entry signed int8x4)
    __shared__ uint8_t  s_axis[256];             //  0.25 KiB
    __shared__ float    s_x8[32];                //  0.125 KiB
    __shared__ int      s_xh_q1[4][4];           //  0.06 KiB
    __shared__ uint32_t s_m0_ord[4];             //  0.016 KiB
    __shared__ uint16_t w_q[NWAVES][64];         //  4 KiB
    __shared__ uint32_t cand_key[MAX_CAND];      //  6 KiB
    __shared__ uint16_t cand_aA[MAX_CAND];       //  3 KiB
    __shared__ int      r_err_i[NWAVES];         //  128 B
    __shared__ uint32_t r_U[NWAVES];             //  128 B
    __shared__ int      r_err2_i[NWAVES];        //  128 B
    __shared__ uint32_t r_U2[NWAVES];            //  128 B
    __shared__ uint32_t s_count;
    __shared__ int      s_TA;
    __shared__ int      s_best_tot;
    __shared__ uint32_t topU[8];
    __shared__ float    cand_tot[8];
    __shared__ uint8_t  cand_priv[8][8];
    __shared__ float    s_w8[WEIGHTED ? 32 : 1]; //  0.125 KiB
    // Total LDS: ~63.25 KiB <= 64 KiB

    int *init_eA = reinterpret_cast<int*>(&s_bm[0][0]);
    uint16_t *init_aA = reinterpret_cast<uint16_t*>(&s_bm[0][256]);

    if (tid < 256) {
        s_axis[tid] = axis_lut[tid];
        s_tp256[tid] = tp_i8x4[tid];
    }
    if (tid < 32) s_x8[tid] = X_in[(size_t)b * 32 + tid];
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
        int b0 = s_axis[srd3i8_clamp_i(((y0 + 1) >> 1) + 128, 0, 255)];
        int b1 = s_axis[srd3i8_clamp_i(((y1 + 1) >> 1) + 128, 0, 255)];
        int b2 = s_axis[srd3i8_clamp_i(((y2 + 1) >> 1) + 128, 0, 255)];
        int b3 = s_axis[srd3i8_clamp_i(((y3 + 1) >> 1) + 128, 0, 255)];
        uint32_t idx = (uint32_t)((b0 << 15) | (b1 << 10) | (b2 << 5) | b3);
        if constexpr (K_GRID == 1) {
            uint32_t tp = ((const uint32_t*)grid_lut)[idx];
            return srd3i8_dist2_q1_u32(y0, y1, y2, y3, tp);
        } else {
            uint2 tp2 = ((const uint2*)grid_lut)[idx];
            return min(srd3i8_dist2_q1_u32(y0, y1, y2, y3, tp2.x),
                       srd3i8_dist2_q1_u32(y0, y1, y2, y3, tp2.y));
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
            bmin = min(bmin, srd3i8_wave_min_i32(lane_e));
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
            bmin = min(bmin, srd3i8_wave_min_i32(lane_e));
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
                uint32_t lb = srd3i8_bm_lookup<DMODE>(s_bm[0], p0) + srd3i8_bm_lookup<DMODE>(s_bm[1], p1);
                alive = (lb < 3u);
                if (alive) {
                    lb += srd3i8_bm_lookup<DMODE>(s_bm[2], p2);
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
    int S_init = srd3i8_clamp_i(S_init_in, 1, min(G_lim, 256));

    for (int g = wid; g < S_init; g += NWAVES) {
        int be; uint16_t ba;
        search_one_g_plain((uint32_t)g, A_lim, 0x3FFFFFFF, false, be, ba);
        if (lane == 0) { init_eA[g] = be; init_aA[g] = ba; }
    }
    __syncthreads();

    int want_init = (K_g_target * S_init + G_lim - 1) / G_lim;
    if (want_init < 4) want_init = 4;
    int want_margin = want_init + 8;
    if (want_margin > S_init) want_margin = S_init;

    {
        int my_lo = (tid < S_init) ? init_eA[tid] : 0x3FFFFFFF;
        int my_hi = (tid < S_init) ? init_eA[tid] : 0;
        int w_lo = srd3i8_wave_min_i32(my_lo);
        int w_hi = srd3i8_wave_max_i32(my_hi);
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

    if ((int)s_count > MAX_CAND) {
        if (tid == 0) s_count = 0u;
        __syncthreads();
        for (int base = 0; base < G_lim; base += NWAVES) {
            int g = base + wid;
            int be = TA + 1;
            uint16_t ba = 0;
            if (g < G_lim) search_one_g_bm((uint32_t)g, A_lim, TA + 1, false, be, ba);
            if (lane == 0) { r_err_i[wid] = be; r_U[wid] = (uint32_t)ba; }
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

    // ==================== HALF B ====================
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

    int m_lim = srd3i8_clamp_i(refine_M, 1, 8);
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

    // Exact 256-point FP32 refinement in LDS (single pass across tids 0..255!)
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
            if (tid < 256) {
                uint32_t tp_val = s_tp256[tid];
                if constexpr (WEIGHTED) {
                    my_e = srd3i8_dist2_weighted_f32_u32(
                        y0, y1, y2, y3,
                        s_w8[4 * g + 0], s_w8[4 * g + 1], s_w8[4 * g + 2], s_w8[4 * g + 3],
                        tp_val
                    );
                } else {
                    my_e = srd3i8_dist2_f32_u32(y0, y1, y2, y3, tp_val);
                }
                my_p = tid;
            }
            for (int off = 16; off > 0; off >>= 1) {
                float oe = __shfl_xor(my_e, off, 32);
                int op = __shfl_xor(my_p, off, 32);
                if (oe < my_e || (oe == my_e && op < my_p)) { my_e = oe; my_p = op; }
            }
            if (lane == 0 && wid < 8) { r_err_f[wid] = my_e; r_U[wid] = (uint32_t)my_p; }
            __syncthreads();
            if (tid == 0) {
                float be = r_err_f[0];
                uint32_t bp = r_U[0];
                for (int w = 1; w < 8; ++w) {
                    if (r_err_f[w] < be || (r_err_f[w] == be && r_U[w] < bp)) {
                        be = r_err_f[w]; bp = r_U[w];
                    }
                }
                tot_m += be;
                cand_priv[m][g] = (uint8_t)bp;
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

        uint32_t *dst = out_payload + (size_t)b * 3;
        dst[0] = u;
        dst[1] = p0 | (p1 << 8) | (p4 << 16) | (p5 << 24);
        dst[2] = p2 | (p3 << 8) | (p6 << 16) | (p7 << 24);
        out_err[b] = best_e;
    }
}

// =========================================================================
// 3. Inline 16-Weight Pair Decoders for iu8 WMMA (SRD-3b->i8 & SRD-4b->i8)
// =========================================================================
template<int DMODE>
__device__ __forceinline__ void decode_16w_srd3b_i8(
    uint32_t w0, uint32_t pw, uint32_t mA, uint32_t mB,
    const uint32_t * __restrict__ s_tp3b,
    v2i &b0, v2i &b1
) {
    uint32_t pA0 =  pw        & 0xFFu;
    uint32_t pA1 = (pw >>  8) & 0xFFu;
    uint32_t pB0 = (pw >> 16) & 0xFFu;
    uint32_t pB1 = (pw >> 24) & 0xFFu;

    uint32_t vpA0 = s_tp3b[pA0];
    uint32_t vpA1 = s_tp3b[pA1];
    uint32_t vpB0 = s_tp3b[pB0];
    uint32_t vpB1 = s_tp3b[pB1];

    uint32_t sA = w0 & 0x3FFFFFu;
    uint32_t sB = w0 >> 10;

    uint32_t qA0 = __umul24(sA, mA);
    uint32_t qA1 = __umul24(sA, mB);
    uint32_t qB0 = __umul24(sB, mA);
    uint32_t qB1 = __umul24(sB, mB);

    uint32_t dA0, dA1, dB0, dB1;
    if constexpr (DMODE == 0) {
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

    b0[0] = (int)((vpA0 + dA0) ^ 0x80808080u);
    b0[1] = (int)((vpA1 + dA1) ^ 0x80808080u);
    b1[0] = (int)((vpB0 + dB0) ^ 0x80808080u);
    b1[1] = (int)((vpB1 + dB1) ^ 0x80808080u);
}

template<int DMODE>
__device__ __forceinline__ void decode_16w_srd4b_i8(
    uint4 w, uint32_t mA, uint32_t mB, int sub_half,
    const uint32_t * __restrict__ s_tp4b,
    v2i &b0, v2i &b1
) {
    uint32_t lo_w = sub_half ? w.w : w.y;
    uint32_t hi_w = sub_half ? (w.z >> 16) : w.z;

    uint32_t pA0 = lo_w & 0xFFFu;
    uint32_t pA1 = (lo_w >> 12) & 0xFFFu;
    uint32_t pB0 = alignbit_b32(hi_w, lo_w, 24u) & 0xFFFu;
    uint32_t pB1 = (hi_w >> 4) & 0xFFFu;

    uint32_t vpA0 = s_tp4b[pA0];
    uint32_t vpA1 = s_tp4b[pA1];
    uint32_t vpB0 = s_tp4b[pB0];
    uint32_t vpB1 = s_tp4b[pB1];

    uint32_t sA = w.x & 0x3FFFFFu;
    uint32_t sB = w.x >> 10;

    uint32_t qA0 = __umul24(sA, mA);
    uint32_t qA1 = __umul24(sA, mB);
    uint32_t qB0 = __umul24(sB, mA);
    uint32_t qB1 = __umul24(sB, mB);

    uint32_t dA0, dA1, dB0, dB1;
    if constexpr (DMODE == 0) {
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

    b0[0] = (int)((vpA0 + dA0) ^ 0x80808080u);
    b0[1] = (int)((vpA1 + dA1) ^ 0x80808080u);
    b1[0] = (int)((vpB0 + dB0) ^ 0x80808080u);
    b1[1] = (int)((vpB1 + dB1) ^ 0x80808080u);
}

// =========================================================================
// 4. Pure SRD-3b -> i8 Fused iu8 WMMA GEMM: C[M, N] = A[M, K] @ B_deq[N, K]^T
//    Uses 1 KiB LDS (Tp_3b[256]) and 192 B SoA tiles (2 x load_b32/tile).
// =========================================================================
template<int DMODE, int MT>
__global__ void srd3b_i8_wmma_gemm(
    const int8_t * __restrict__ A,           // [M, K] signed int8
    const uint32_t * __restrict__ W_soa,     // [N/16, K/32, 48] uint32 SoA tiles
    const uint32_t * __restrict__ tp3b_u32,  // [256] biased uint8x4
    int * __restrict__ C,                    // [M, N] int32
    int M, int N, int K
) {
    __shared__ uint32_t s_tp3b[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_tp3b[i] = tp3b_u32[i];
    }
    __syncthreads();

    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col_in_tile = lane & 15;
    int sub_half = lane >> 4;
    uint32_t mA = sub_half ? kSRD3I8_M0_2 : kSRD3I8_M0_0;
    uint32_t mB = sub_half ? kSRD3I8_M0_3 : kSRD3I8_M0_1;

    int m_block = blockIdx.y * (MT * 16);
    int n_tile = blockIdx.x * 4 + wave_id;
    int n_base = n_tile * 16;
    if (n_base >= N) return;

    v8i acc[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt] = {0, 0, 0, 0, 0, 0, 0, 0};

    int K32 = K >> 5;
    const uint32_t *w_tile = W_soa + (size_t)n_tile * K32 * 48;

    for (int k32 = 0; k32 < K32; ++k32) {
        int k_base = k32 << 5;
        const uint32_t *tp = w_tile + (size_t)k32 * 48;
        uint32_t w0 = tp[col_in_tile];      // 64 B broadcast
        uint32_t pw = tp[16 + lane];        // 128 B fully coalesced across all 32 lanes
        v2i b0, b1;
        decode_16w_srd3b_i8<DMODE>(w0, pw, mA, mB, s_tp3b, b0, b1);

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int row = m_block + mt * 16 + col_in_tile;
            const int *ap0 = reinterpret_cast<const int *>(A + (size_t)row * K + k_base + sub_half * 8);
            v2i a0 = {ap0[0], ap0[1]};
            acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc[mt], false);
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int row = m_block + mt * 16 + col_in_tile;
            const int *ap1 = reinterpret_cast<const int *>(A + (size_t)row * K + k_base + 16 + sub_half * 8);
            v2i a1 = {ap1[0], ap1[1]};
            acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, acc[mt], false);
        }
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int row0 = m_block + mt * 16 + sub_half * 8;
        int col = n_base + col_in_tile;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            C[(size_t)(row0 + i) * N + col] = acc[mt][i];
        }
    }
}

// =========================================================================
// 5. 1-Launch Unified 3-Band iu8 WMMA GEMM:
//    Dense INT8 [0..N_dense) + SRD-4b [N_dense..N_dense+N_4b) + SRD-3b->i8 [N_dense+N_4b..N)
//    - Single launch, heavy-first wave-level dispatch (zero intra-wave divergence, zero K-loop branches)
//    - Conditional LDS loading (16 KiB Tp_4b / 1 KiB Tp_3b loaded ONLY by CTAs overlapping each band)
// =========================================================================
template<int DMODE, int MT>
__global__ void srd_3band_iu8_wmma_gemm(
    const int8_t * __restrict__ A,           // [M, K] signed int8
    const int8_t * __restrict__ W_dense,     // [N_dense/16, K/32, 16, 32] or nullptr if N_dense==0
    const uint4 * __restrict__ W_4b,         // [N_4b/16, K/32, 16] uint4  or nullptr if N_4b==0
    const uint32_t * __restrict__ W_3b_soa,  // [N_3b/16, K/32, 48] uint32 or nullptr if N_3b==0
    const uint32_t * __restrict__ tp4b_u32,  // [4096] or nullptr if N_4b==0
    const uint32_t * __restrict__ tp3b_u32,  // [256]  or nullptr if N_3b==0
    int * __restrict__ C,                    // [M, N] int32 (N = N_dense + N_4b + N_3b)
    int M, int N_dense, int N_4b, int N_3b, int K
) {
    __shared__ uint32_t s_tp4b[4096];        // 16 KiB
    __shared__ uint32_t s_tp3b[256];         //  1 KiB  -> Total 17 KiB LDS

    int N = N_dense + N_4b + N_3b;
    int cta_n0 = blockIdx.x * 64;
    int cta_n1 = min(cta_n0 + 64, N);

    bool need_4b = (N_4b > 0) && (cta_n0 < N_dense + N_4b) && (cta_n1 > N_dense);
    bool need_3b = (N_3b > 0) && (cta_n1 > N_dense + N_4b);

    if (need_4b) {
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
            s_tp4b[i] = tp4b_u32[i];
        }
    }
    if (need_3b) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            s_tp3b[i] = tp3b_u32[i];
        }
    }
    if (need_4b || need_3b) {
        __syncthreads();
    }

    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col_in_tile = lane & 15;
    int sub_half = lane >> 4;
    uint32_t mA = sub_half ? kSRD3I8_M0_2 : kSRD3I8_M0_0;
    uint32_t mB = sub_half ? kSRD3I8_M0_3 : kSRD3I8_M0_1;

    int m_block = blockIdx.y * (MT * 16);
    int n_tile = blockIdx.x * 4 + wave_id;
    int n_base = n_tile * 16;
    if (n_base >= N) return;

    v8i acc[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt] = {0, 0, 0, 0, 0, 0, 0, 0};

    int K32 = K >> 5;

    if (n_base < N_dense) {
        // Band 0: Dense INT8 (heavy-first)
        int d_tile = n_tile;
        const int8_t *w_base = W_dense + (size_t)d_tile * K32 * 512 + col_in_tile * 32;
        for (int k32 = 0; k32 < K32; ++k32) {
            int k_base = k32 << 5;
            const int8_t *wp = w_base + (size_t)k32 * 512;
            const int *wp0 = reinterpret_cast<const int *>(wp + sub_half * 8);
            const int *wp1 = reinterpret_cast<const int *>(wp + 16 + sub_half * 8);
            v2i b0 = {wp0[0], wp0[1]};
            v2i b1 = {wp1[0], wp1[1]};

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int row = m_block + mt * 16 + col_in_tile;
                const int *ap0 = reinterpret_cast<const int *>(A + (size_t)row * K + k_base + sub_half * 8);
                v2i a0 = {ap0[0], ap0[1]};
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc[mt], false);
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int row = m_block + mt * 16 + col_in_tile;
                const int *ap1 = reinterpret_cast<const int *>(A + (size_t)row * K + k_base + 16 + sub_half * 8);
                v2i a1 = {ap1[0], ap1[1]};
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, acc[mt], false);
            }
        }
    } else if (n_base < N_dense + N_4b) {
        // Band 1: SRD-4b (4.000 bpw, 16 KiB LDS)
        int t4 = (n_base - N_dense) >> 4;
        const uint4 *w_tile = W_4b + (size_t)t4 * K32 * 16;
        for (int k32 = 0; k32 < K32; ++k32) {
            int k_base = k32 << 5;
            uint4 w = w_tile[(size_t)k32 * 16 + col_in_tile];
            v2i b0, b1;
            decode_16w_srd4b_i8<DMODE>(w, mA, mB, sub_half, s_tp4b, b0, b1);

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int row = m_block + mt * 16 + col_in_tile;
                const int *ap0 = reinterpret_cast<const int *>(A + (size_t)row * K + k_base + sub_half * 8);
                v2i a0 = {ap0[0], ap0[1]};
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc[mt], false);
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int row = m_block + mt * 16 + col_in_tile;
                const int *ap1 = reinterpret_cast<const int *>(A + (size_t)row * K + k_base + 16 + sub_half * 8);
                v2i a1 = {ap1[0], ap1[1]};
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, acc[mt], false);
            }
        }
    } else {
        // Band 2: SRD-3b -> i8 (3.000 bpw, 1 KiB LDS, 192 B SoA)
        int t3 = (n_base - N_dense - N_4b) >> 4;
        const uint32_t *w_tile = W_3b_soa + (size_t)t3 * K32 * 48;
        for (int k32 = 0; k32 < K32; ++k32) {
            int k_base = k32 << 5;
            const uint32_t *tp = w_tile + (size_t)k32 * 48;
            uint32_t w0 = tp[col_in_tile];
            uint32_t pw = tp[16 + lane];
            v2i b0, b1;
            decode_16w_srd3b_i8<DMODE>(w0, pw, mA, mB, s_tp3b, b0, b1);

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int row = m_block + mt * 16 + col_in_tile;
                const int *ap0 = reinterpret_cast<const int *>(A + (size_t)row * K + k_base + sub_half * 8);
                v2i a0 = {ap0[0], ap0[1]};
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc[mt], false);
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int row = m_block + mt * 16 + col_in_tile;
                const int *ap1 = reinterpret_cast<const int *>(A + (size_t)row * K + k_base + 16 + sub_half * 8);
                v2i a1 = {ap1[0], ap1[1]};
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, acc[mt], false);
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int row0 = m_block + mt * 16 + sub_half * 8;
        int col = n_base + col_in_tile;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            C[(size_t)(row0 + i) * N + col] = acc[mt][i];
        }
    }
}

extern "C" {

int srd3b_i8_decode_launch(int dmode, const void *payload, const void *tp_biased,
                           void *out_u32, int nb, int block) {
    if (nb <= 0) return 0;
    int grid = (nb + block - 1) / block;
    if (dmode == 0) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(srd3b_i8_decode_standalone<0>), dim3(grid), dim3(block), 0, 0,
            (const uint32_t*)payload, (const uint32_t*)tp_biased, (uint32_t*)out_u32, nb);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(srd3b_i8_decode_standalone<1>), dim3(grid), dim3(block), 0, 0,
            (const uint32_t*)payload, (const uint32_t*)tp_biased, (uint32_t*)out_u32, nb);
    }
    return (int)hipGetLastError();
}

int srd3b_i8_encode_fast_launch(
    int dmode, int k_grid,
    const void *X_in, const void *grid_lut, const void *axis_lut, const void *tp_i8x4,
    const void *col_weights_32,
    int B, int G_lim, int A_lim, int B_lim, int S_init, int K_g_target, int refine_M,
    void *out_payload, void *out_err
) {
    if (B <= 0) return 0;
    bool weighted = (col_weights_32 != nullptr);
#define LAUNCH_3B_FAST(DM, KG, WT) \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(srd3b_i8_encode_fast_kernel<DM, KG, WT>), dim3(B), dim3(1024), 0, 0, \
        (const float*)X_in, grid_lut, (const uint8_t*)axis_lut, (const uint32_t*)tp_i8x4, \
        B, G_lim, A_lim, B_lim, S_init, K_g_target, refine_M, (uint32_t*)out_payload, (float*)out_err, \
        (const float*)col_weights_32)
    if (!weighted) {
        if (dmode == 0) {
            if (k_grid == 1) LAUNCH_3B_FAST(0, 1, false);
            else             LAUNCH_3B_FAST(0, 2, false);
        } else {
            if (k_grid == 1) LAUNCH_3B_FAST(1, 1, false);
            else             LAUNCH_3B_FAST(1, 2, false);
        }
    } else {
        if (dmode == 0) {
            if (k_grid == 1) LAUNCH_3B_FAST(0, 1, true);
            else             LAUNCH_3B_FAST(0, 2, true);
        } else {
            if (k_grid == 1) LAUNCH_3B_FAST(1, 1, true);
            else             LAUNCH_3B_FAST(1, 2, true);
        }
    }
#undef LAUNCH_3B_FAST
    return (int)hipGetLastError();
}

int srd3b_i8_wmma_launch(
    int dmode, int mt,
    const void *A, const void *W_soa, const void *tp3b_u32,
    void *C, int M, int N, int K
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    dim3 g((N + 63) / 64, M / (mt * 16)), b(128);
#define D3B(DM, MTT) hipLaunchKernelGGL(HIP_KERNEL_NAME(srd3b_i8_wmma_gemm<DM, MTT>), g, b, 0, 0, \
    (const int8_t*)A, (const uint32_t*)W_soa, (const uint32_t*)tp3b_u32, (int*)C, M, N, K)
    if (mt == 1) {
        if (dmode == 0) D3B(0, 1); else D3B(1, 1);
    } else if (mt == 2) {
        if (dmode == 0) D3B(0, 2); else D3B(1, 2);
    } else if (mt == 4) {
        if (dmode == 0) D3B(0, 4); else D3B(1, 4);
    }
#undef D3B
    return (int)hipGetLastError();
}

int srd_3band_iu8_wmma_launch(
    int dmode, int mt,
    const void *A,
    const void *W_dense, const void *W_4b, const void *W_3b_soa,
    const void *tp4b_u32, const void *tp3b_u32,
    void *C, int M, int N_dense, int N_4b, int N_3b, int K
) {
    int N = N_dense + N_4b + N_3b;
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    dim3 g((N + 63) / 64, M / (mt * 16)), b(128);
#define D3BAND(DM, MTT) hipLaunchKernelGGL(HIP_KERNEL_NAME(srd_3band_iu8_wmma_gemm<DM, MTT>), g, b, 0, 0, \
    (const int8_t*)A, (const int8_t*)W_dense, (const uint4*)W_4b, (const uint32_t*)W_3b_soa, \
    (const uint32_t*)tp4b_u32, (const uint32_t*)tp3b_u32, (int*)C, M, N_dense, N_4b, N_3b, K)
    if (mt == 1) {
        if (dmode == 0) D3BAND(0, 1); else D3BAND(1, 1);
    } else if (mt == 2) {
        if (dmode == 0) D3BAND(0, 2); else D3BAND(1, 2);
    } else if (mt == 4) {
        if (dmode == 0) D3BAND(0, 4); else D3BAND(1, 4);
    }
#undef D3BAND
    return (int)hipGetLastError();
}

}
