// SRDT (SRD-Trellis SWAR, v=16) Unified RDNA 4 (gfx1201) HIP Kernels.
//
// Wave32 32x32 Tile Architecture:
//   - Each 32-row x 32-col tile (= 1024 weights = 256 quads) is an independent
//     continuous v=16 trellis.
//   - 100% compatible with 32-col Block-LDLQ, had_n=32 N-band row slicing,
//     and arbitrary TP K_shard (any multiple of 32, e.g. K_shard=320).
//   - ONE single [K/32, N] Word-Major weight layout serves ALL inference paths:
//       1) M = 1..15    : 1-Launch 3-Band Wave32 Decode GEMV (zero w_prev load!)
//       2) M = 16..256  : 1-Launch 3-Band 1-Step Fused iu8 WMMA (zero scratch!)
//       3) M >= 512     : 1-Launch 3-Band Unpack -> Row-Major INT8 + W8A8 GEMM
//
// Supported 3-Band Families:
//   - 4b-base (16 KiB shared LDS Tp[4096] @ s=0.0320, sp=0.96):
//       Band 0: Dense INT8 (32 B / 32w)
//       Band 1: srdt5b-A   (20 B / 32w, k_t=8 bit/quad, byte-aligned slide)
//       Band 2: srdt4b     (16 B / 32w, k_t=4 bit/quad, uint4 single load)
//   - 3b-base (16 KiB Tp[4096] + 1 KiB Tp_3b[256] = 17 KiB LDS):
//       Band 0: Dense INT8 (32 B / 32w)
//       Band 1: srdt4b     (16 B / 32w)
//       Band 2: srdt3b     (12 B / 32w, uint32 + uint2)

#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int srdt_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Frozen 2-mul24 avalanche hash (bit-identical across CPU ref, Encoder, Unpack, GEMV & WMMA).
__device__ __forceinline__ uint32_t srdt_hash24(uint32_t state, uint32_t pos_salt) {
    uint32_t h = (state ^ pos_salt) & 0xFFFFFFu;
    h = __umul24(h ^ (h >> 12), 0x9E3779u) & 0xFFFFFFu;
    h = __umul24(h ^ (h >> 11), 0x85EBCDu) & 0xFFFFFFu;
    return h;
}

__device__ __forceinline__ uint32_t srdt_swar_dither6_u32(uint32_t h) {
    return (h & 0x3Fu)
         | (((h >> 6) & 0x3Fu) << 8)
         | (((h >> 12) & 0x3Fu) << 16)
         | (((h >> 18) & 0x3Fu) << 24);
}

__device__ __forceinline__ int srdt_dist2_q1_u32(int y0, int y1, int y2, int y3, uint32_t tp_i8x4) {
    int t0 = (int)(int8_t)( tp_i8x4        & 0xFFu);
    int t1 = (int)(int8_t)((tp_i8x4 >>  8) & 0xFFu);
    int t2 = (int)(int8_t)((tp_i8x4 >> 16) & 0xFFu);
    int t3 = (int)(int8_t)((tp_i8x4 >> 24) & 0xFFu);
    int d0 = y0 - (t0 << 1);
    int d1 = y1 - (t1 << 1);
    int d2 = y2 - (t2 << 1);
    int d3 = y3 - (t3 << 1);
    return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
}

// ============================================================================
// [1] Fused Batched Viterbi Encoders (v=16, 32^4 Grid LUT K_GRID=1/2/4)
// ============================================================================
__global__ void srdt_init_dp_v16_kernel(int32_t* cost, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i < 65536 && b < B) {
        cost[(size_t)b * 65536 + i] = (i == 0) ? 0 : 0x3FFFFFFF;
    }
}

template <int K_GRID>
__global__ void srdt_viterbi_step_kt4_v16_kernel(
    const int32_t* __restrict__ cost_in,   // [B, 65536]
    int32_t*       __restrict__ cost_out,  // [B, 65536]
    uint8_t*       __restrict__ bp_row,    // [B, 4096]
    const int32_t* __restrict__ x_q1_all,  // [B, T_q, 4]
    const void*    __restrict__ grid_lut,  // [32^4] uint32 / uint2 / uint4
    const uint8_t* __restrict__ axis_lut,  // [256]
    int T_q,
    int t_quad
) {
    __shared__ uint8_t s_axis[256];
    s_axis[threadIdx.x] = axis_lut[threadIdx.x];
    __syncthreads();

    const int b_idx = blockIdx.y;
    const int mid = blockIdx.x * 256 + threadIdx.x; // 0..4095
    const int32_t* cin = cost_in + (size_t)b_idx * 65536;
    int32_t* cout = cost_out + (size_t)b_idx * 65536;

    int32_t best_c = cin[mid];
    uint8_t best_p = 0;
    #pragma unroll
    for (int p = 1; p < 16; ++p) {
        int32_t c = cin[mid + (p << 12)];
        if (c < best_c) { best_c = c; best_p = (uint8_t)p; }
    }
    bp_row[(size_t)b_idx * 4096 + mid] = best_p;

    const int32_t* xp = x_q1_all + ((size_t)b_idx * T_q + t_quad) * 4;
    const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const uint32_t pos_salt = ((uint32_t)(t_quad + 1) * 0x85EBCDu) & 0xFFFFFFu;
    const uint32_t s_base = (uint32_t)mid << 4;

    #pragma unroll 4
    for (uint32_t u = 0; u < 16u; ++u) {
        uint32_t s = s_base | u;
        uint32_t h = srdt_hash24(s, pos_salt);
        int y0 = x0 - (int)(( h        & 63u) << 1);
        int y1 = x1 - (int)(((h >>  6) & 63u) << 1);
        int y2 = x2 - (int)(((h >> 12) & 63u) << 1);
        int y3 = x3 - (int)(((h >> 18) & 63u) << 1);

        int b0 = s_axis[srdt_clamp_i(((y0 + 1) >> 1) + 128, 0, 255)];
        int b1 = s_axis[srdt_clamp_i(((y1 + 1) >> 1) + 128, 0, 255)];
        int b2 = s_axis[srdt_clamp_i(((y2 + 1) >> 1) + 128, 0, 255)];
        int b3 = s_axis[srdt_clamp_i(((y3 + 1) >> 1) + 128, 0, 255)];
        uint32_t gidx = (uint32_t)((b0 << 15) | (b1 << 10) | (b2 << 5) | b3);

        int err_q1;
        if constexpr (K_GRID == 1) {
            err_q1 = srdt_dist2_q1_u32(y0, y1, y2, y3, ((const uint32_t*)grid_lut)[gidx]);
        } else if constexpr (K_GRID == 2) {
            uint2 tp2 = ((const uint2*)grid_lut)[gidx];
            int e0 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp2.x);
            int e1 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp2.y);
            err_q1 = e0 < e1 ? e0 : e1;
        } else {
            uint4 tp4 = ((const uint4*)grid_lut)[gidx];
            int e0 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp4.x);
            int e1 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp4.y);
            int e2 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp4.z);
            int e3 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp4.w);
            int m01 = e0 < e1 ? e0 : e1;
            int m23 = e2 < e3 ? e2 : e3;
            err_q1 = m01 < m23 ? m01 : m23;
        }
        cout[s] = best_c + err_q1;
    }
}

template <int K_GRID>
__global__ void srdt_viterbi_step_kt8_v16_kernel(
    const int32_t* __restrict__ cost_in,   // [B, 65536]
    int32_t*       __restrict__ cost_out,  // [B, 65536]
    uint8_t*       __restrict__ bp_row,    // [B, 256]
    const int32_t* __restrict__ x_q1_all,  // [B, T_q, 4]
    const void*    __restrict__ grid_lut,  // [32^4] uint32 / uint2 / uint4
    const uint8_t* __restrict__ axis_lut,  // [256]
    int T_q,
    int t_quad
) {
    __shared__ uint8_t s_axis[256];
    __shared__ int32_t s_val[256];
    __shared__ uint8_t s_arg[256];

    const int tid = threadIdx.x;
    const int mid = blockIdx.x;   // 0..255
    const int b_idx = blockIdx.y; // 0..B-1
    s_axis[tid] = axis_lut[tid];

    const int32_t* cin = cost_in + (size_t)b_idx * 65536;
    s_val[tid] = cin[(tid << 8) | mid];
    s_arg[tid] = (uint8_t)tid;
    __syncthreads();

    #pragma unroll
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] < s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_arg[tid] = s_arg[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) bp_row[(size_t)b_idx * 256 + mid] = s_arg[0];
    const int32_t best_c = s_val[0];

    const int32_t* xp = x_q1_all + ((size_t)b_idx * T_q + t_quad) * 4;
    const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const uint32_t pos_salt = ((uint32_t)(t_quad + 1) * 0x85EBCDu) & 0xFFFFFFu;

    const uint32_t s = ((uint32_t)mid << 8) | (uint32_t)tid;
    const uint32_t h = srdt_hash24(s, pos_salt);
    int y0 = x0 - (int)(( h        & 63u) << 1);
    int y1 = x1 - (int)(((h >>  6) & 63u) << 1);
    int y2 = x2 - (int)(((h >> 12) & 63u) << 1);
    int y3 = x3 - (int)(((h >> 18) & 63u) << 1);

    int b0 = s_axis[srdt_clamp_i(((y0 + 1) >> 1) + 128, 0, 255)];
    int b1 = s_axis[srdt_clamp_i(((y1 + 1) >> 1) + 128, 0, 255)];
    int b2 = s_axis[srdt_clamp_i(((y2 + 1) >> 1) + 128, 0, 255)];
    int b3 = s_axis[srdt_clamp_i(((y3 + 1) >> 1) + 128, 0, 255)];
    uint32_t gidx = (uint32_t)((b0 << 15) | (b1 << 10) | (b2 << 5) | b3);

    int err_q1;
    if constexpr (K_GRID == 1) {
        err_q1 = srdt_dist2_q1_u32(y0, y1, y2, y3, ((const uint32_t*)grid_lut)[gidx]);
    } else if constexpr (K_GRID == 2) {
        uint2 tp2 = ((const uint2*)grid_lut)[gidx];
        int e0 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp2.x);
        int e1 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp2.y);
        err_q1 = e0 < e1 ? e0 : e1;
    } else {
        uint4 tp4 = ((const uint4*)grid_lut)[gidx];
        int e0 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp4.x);
        int e1 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp4.y);
        int e2 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp4.z);
        int e3 = srdt_dist2_q1_u32(y0, y1, y2, y3, tp4.w);
        int m01 = e0 < e1 ? e0 : e1;
        int m23 = e2 < e3 ? e2 : e3;
        err_q1 = m01 < m23 ? m01 : m23;
    }
    cost_out[(size_t)b_idx * 65536 + s] = best_c + err_q1;
}

// Unified Exact Traceback + Exact Codebook Argmin + Reconstructed int8x4 + Bitstream Packing
//   MODE=3 (KT=4, CB=256):  out_p0 = stream_t [B, T_q/8] uint32, out_p1 = priv_u2 [B, T_q/8] uint2
//   MODE=4 (KT=4, CB=4096): out_p0 = payload_u4 [B, T_q/8] uint4
//   MODE=5 (KT=8, CB=4096): out_p0 = stream_t2 [B, T_q/8] uint2, out_p1 = priv_p3 [B, T_q/8, 3] uint32
template <int MODE, int KT, int CB_SIZE>
__global__ void srdt_traceback_pack_kernel(
    const int32_t*  __restrict__ final_cost,  // [B, 65536]
    const uint8_t*  __restrict__ bp_all,      // [T_q, B, 2^{16-KT}]
    const int32_t*  __restrict__ x_q1_all,    // [B, T_q, 4]
    const uint32_t* __restrict__ tp_i8x4,     // [CB_SIZE]
    const uint32_t* __restrict__ tp_biased,   // [CB_SIZE]
    int32_t*        __restrict__ out_i8x4,    // [B, T_q] exact signed int8x4
    void*           __restrict__ out_p0,      // optional packed payload part 0
    void*           __restrict__ out_p1,      // optional packed payload part 1
    int B,
    int T_q
) {
    const int b_idx = blockIdx.x;
    if (b_idx >= B) return;
    constexpr int N_MID = 1 << (16 - KT);

    __shared__ uint32_t s_tp[CB_SIZE];
    for (int i = threadIdx.x; i < CB_SIZE; i += blockDim.x) s_tp[i] = tp_i8x4[i];
    __shared__ int32_t s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ uint16_t s_win_states[1024];
    __shared__ uint16_t s_win_p[1024];

    const int32_t* fc = final_cost + (size_t)b_idx * 65536;
    int32_t best_v = 0x7FFFFFFF;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < 65536; i += blockDim.x) {
        int32_t c = fc[i];
        if (c < best_v) { best_v = c; best_i = i; }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && s_val[threadIdx.x + stride] < s_val[threadIdx.x]) {
            s_val[threadIdx.x] = s_val[threadIdx.x + stride];
            s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        uint32_t s = (uint32_t)s_idx[0];
        const size_t step_stride = (size_t)B * N_MID;
        for (int t = T_q - 1; t >= 0; --t) {
            s_win_states[t] = (uint16_t)s;
            uint32_t mid = s >> KT;
            uint32_t p = (uint32_t)bp_all[(size_t)t * step_stride + (size_t)b_idx * N_MID + mid];
            s = (p << (16 - KT)) | mid;
        }
    }
    __syncthreads();

    const int32_t* x_row = x_q1_all + (size_t)b_idx * T_q * 4;
    int32_t* dst_i8 = out_i8x4 + (size_t)b_idx * T_q;

    for (int t = threadIdx.x; t < T_q; t += blockDim.x) {
        uint32_t s = (uint32_t)s_win_states[t];
        uint32_t pos_salt = ((uint32_t)(t + 1) * 0x85EBCDu) & 0xFFFFFFu;
        uint32_t h = srdt_hash24(s, pos_salt);
        int y0 = x_row[t * 4 + 0] - (int)(( h        & 63u) << 1);
        int y1 = x_row[t * 4 + 1] - (int)(((h >>  6) & 63u) << 1);
        int y2 = x_row[t * 4 + 2] - (int)(((h >> 12) & 63u) << 1);
        int y3 = x_row[t * 4 + 3] - (int)(((h >> 18) & 63u) << 1);

        int best_d = 0x7FFFFFFF;
        int best_p = 0;
        for (int p = 0; p < CB_SIZE; ++p) {
            int d = srdt_dist2_q1_u32(y0, y1, y2, y3, s_tp[p]);
            if (d < best_d) { best_d = d; best_p = p; }
        }
        s_win_p[t] = (uint16_t)best_p;
        dst_i8[t] = (int32_t)((tp_biased[best_p] + srdt_swar_dither6_u32(h)) ^ 0x80808080u);
    }

    if (out_p0 != nullptr) {
        __syncthreads();
        const int n_words = T_q >> 3;
        for (int w = threadIdx.x; w < n_words; w += blockDim.x) {
            if constexpr (MODE == 3) {
                uint32_t st_word = 0u;
                uint32_t px = 0u, py = 0u;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    int t = (w << 3) + q;
                    uint32_t nib = (uint32_t)s_win_states[t] & 0xFu;
                    st_word |= (nib << (28 - 4 * q));
                    uint32_t pv = (uint32_t)s_win_p[t] & 0xFFu;
                    if (q < 4) px |= (pv << (q * 8));
                    else       py |= (pv << ((q - 4) * 8));
                }
                ((uint32_t*)out_p0)[(size_t)b_idx * n_words + w] = st_word;
                if (out_p1 != nullptr) {
                    ((uint2*)out_p1)[(size_t)b_idx * n_words + w] = make_uint2(px, py);
                }
            } else if constexpr (MODE == 4) {
                uint32_t st_word = 0u;
                uint32_t p[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    int t = (w << 3) + q;
                    uint32_t nib = (uint32_t)s_win_states[t] & 0xFu;
                    st_word |= (nib << (28 - 4 * q));
                    p[q] = (uint32_t)s_win_p[t];
                }
                uint32_t m0 = p[0] | (p[1] << 12) | (p[2] << 24);
                uint32_t m1 = (p[2] >> 8) | (p[3] << 4) | (p[4] << 16) | (p[5] << 28);
                uint32_t m2 = (p[5] >> 4) | (p[6] << 8) | (p[7] << 20);
                ((uint4*)out_p0)[(size_t)b_idx * n_words + w] = make_uint4(st_word, m0, m1, m2);
            } else {
                uint32_t u[8], p[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    int t = (w << 3) + q;
                    u[q] = (uint32_t)s_win_states[t] & 0xFFu;
                    p[q] = (uint32_t)s_win_p[t];
                }
                uint32_t sx = (u[0] << 24) | (u[1] << 16) | (u[2] << 8) | u[3];
                uint32_t sy = (u[4] << 24) | (u[5] << 16) | (u[6] << 8) | u[7];
                ((uint2*)out_p0)[(size_t)b_idx * n_words + w] = make_uint2(sx, sy);
                if (out_p1 != nullptr) {
                    uint32_t m0 = p[0] | (p[1] << 12) | (p[2] << 24);
                    uint32_t m1 = (p[2] >> 8) | (p[3] << 4) | (p[4] << 16) | (p[5] << 28);
                    uint32_t m2 = (p[5] >> 4) | (p[6] << 8) | (p[7] << 20);
                    uint32_t* dp3 = ((uint32_t*)out_p1) + ((size_t)b_idx * n_words + w) * 3;
                    dp3[0] = m0; dp3[1] = m1; dp3[2] = m2;
                }
            }
        }
    }
}

// ============================================================================
// [2] Shared Wave32 32x32 Tile Row Decoders (srdt3b / srdt4b / srdt5b-A)
// ============================================================================
__device__ __forceinline__ void srdt_decode_row_3b(
    uint32_t lo, uint2 pv, int lane, const uint32_t* __restrict__ s_tp3, int32_t out_q[8]
) {
    uint32_t hi = __shfl_up(lo, 1, 32);
    if (lane == 0) hi = 0u;
    uint32_t pos = ((uint32_t)((lane << 3) + 1) * 0x85EBCDu) & 0xFFFFFFu;

    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        hi = (hi << 4) | (lo >> 28);
        lo <<= 4;
        uint32_t p8 = (q < 4) ? ((pv.x >> (q * 8)) & 0xFFu) : ((pv.y >> ((q - 4) * 8)) & 0xFFu);
        uint32_t h = srdt_hash24(hi & 0xFFFFu, pos);
        pos = (pos + 0x85EBCDu) & 0xFFFFFFu;
        out_q[q] = (int32_t)((s_tp3[p8] + srdt_swar_dither6_u32(h)) ^ 0x80808080u);
    }
}

__device__ __forceinline__ void srdt_decode_row_4b(
    uint4 pkt, int lane, const uint32_t* __restrict__ s_tp4, int32_t out_q[8]
) {
    uint32_t lo = pkt.x;
    uint32_t m0 = pkt.y, m1 = pkt.z, m2 = pkt.w;
    uint32_t hi = __shfl_up(lo, 1, 32);
    if (lane == 0) hi = 0u;
    uint32_t pos = ((uint32_t)((lane << 3) + 1) * 0x85EBCDu) & 0xFFFFFFu;

    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        hi = (hi << 4) | (lo >> 28);
        lo <<= 4;
        uint32_t p12;
        if      (q == 0) p12 = m0 & 0xFFFu;
        else if (q == 1) p12 = (m0 >> 12) & 0xFFFu;
        else if (q == 2) p12 = ((m0 >> 24) | (m1 << 8)) & 0xFFFu;
        else if (q == 3) p12 = (m1 >> 4) & 0xFFFu;
        else if (q == 4) p12 = (m1 >> 16) & 0xFFFu;
        else if (q == 5) p12 = ((m1 >> 28) | (m2 << 4)) & 0xFFFu;
        else if (q == 6) p12 = (m2 >> 8) & 0xFFFu;
        else             p12 = (m2 >> 20) & 0xFFFu;
        uint32_t h = srdt_hash24(hi & 0xFFFFu, pos);
        pos = (pos + 0x85EBCDu) & 0xFFFFFFu;
        out_q[q] = (int32_t)((s_tp4[p12] + srdt_swar_dither6_u32(h)) ^ 0x80808080u);
    }
}

__device__ __forceinline__ void srdt_decode_row_5b(
    uint2 st2, uint32_t m0, uint2 m12, int lane, const uint32_t* __restrict__ s_tp4, int32_t out_q[8]
) {
    uint32_t m1 = m12.x, m2 = m12.y;
    uint32_t prev_u7 = __shfl_up(st2.y & 0xFFu, 1, 32);
    if (lane == 0) prev_u7 = 0u;
    uint32_t pos = ((uint32_t)((lane << 3) + 1) * 0x85EBCDu) & 0xFFFFFFu;

    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        uint32_t st;
        if      (q == 0) st = (prev_u7 << 8) | (st2.x >> 24);
        else if (q == 1) st = (st2.x >> 16) & 0xFFFFu;
        else if (q == 2) st = (st2.x >>  8) & 0xFFFFu;
        else if (q == 3) st =  st2.x        & 0xFFFFu;
        else if (q == 4) st = ((st2.x & 0xFFu) << 8) | (st2.y >> 24);
        else if (q == 5) st = (st2.y >> 16) & 0xFFFFu;
        else if (q == 6) st = (st2.y >>  8) & 0xFFFFu;
        else             st =  st2.y        & 0xFFFFu;

        uint32_t p12;
        if      (q == 0) p12 = m0 & 0xFFFu;
        else if (q == 1) p12 = (m0 >> 12) & 0xFFFu;
        else if (q == 2) p12 = ((m0 >> 24) | (m1 << 8)) & 0xFFFu;
        else if (q == 3) p12 = (m1 >> 4) & 0xFFFu;
        else if (q == 4) p12 = (m1 >> 16) & 0xFFFu;
        else if (q == 5) p12 = ((m1 >> 28) | (m2 << 4)) & 0xFFFu;
        else if (q == 6) p12 = (m2 >> 8) & 0xFFFu;
        else             p12 = (m2 >> 20) & 0xFFFu;

        uint32_t h = srdt_hash24(st, pos);
        pos = (pos + 0x85EBCDu) & 0xFFFFFFu;
        out_q[q] = (int32_t)((s_tp4[p12] + srdt_swar_dither6_u32(h)) ^ 0x80808080u);
    }
}

// ============================================================================
// [3] 4b-Base 1-Launch 3-Band Kernels (Dense INT8 + srdt5b-A + srdt4b)
//     Shared 16 KiB LDS Tp[4096]
// ============================================================================
__global__ void srdt_gemv_3band_4b_kernel(
    const uint4*    __restrict__ den_lo_wm,
    const uint4*    __restrict__ den_hi_wm,
    const uint2*    __restrict__ s5_st2_wm,
    const uint32_t* __restrict__ s5_m0_wm,
    const uint2*    __restrict__ s5_m12_wm,
    const uint4*    __restrict__ s4_u4_wm,
    const uint32_t* __restrict__ g_tp4_biased,
    const float*    __restrict__ row_scales,
    const int32_t*  __restrict__ x_i8x4,
    float*          __restrict__ y_out,
    int n_dense, int n_5b, int n_4b, int K, int split_k
) {
    __shared__ uint32_t s_tp4[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_tp4[i] = g_tp4_biased[i];
    __syncthreads();

    const int N = n_dense + n_5b + n_4b;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const int lane = threadIdx.x & 31;
    const int n_words = K >> 5;
    const int sk_id = blockIdx.y;
    const int wps = (n_words + split_k - 1) / split_k;
    const int w_start = sk_id * wps;
    int w_end = w_start + wps;
    if (w_end > n_words) w_end = n_words;
    if (w_start >= w_end) return;

    int32_t acc = 0;
    if (n < n_dense) {
        for (int w = w_start; w < w_end; ++w) {
            const size_t idx = (size_t)w * n_dense + n;
            uint4 lo = den_lo_wm[idx], hi = den_hi_wm[idx];
            const int32_t* xp4 = x_i8x4 + (w << 3);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)lo.x, true, xp4[0], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)lo.y, true, xp4[1], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)lo.z, true, xp4[2], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)lo.w, true, xp4[3], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)hi.x, true, xp4[4], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)hi.y, true, xp4[5], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)hi.z, true, xp4[6], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)hi.w, true, xp4[7], acc, false);
        }
    } else if (n < n_dense + n_5b) {
        const int n5 = n - n_dense;
        for (int w = w_start; w < w_end; ++w) {
            const size_t idx = (size_t)w * n_5b + n5;
            int32_t qv[8];
            srdt_decode_row_5b(s5_st2_wm[idx], s5_m0_wm[idx], s5_m12_wm[idx], lane, s_tp4, qv);
            const int32_t* xp4 = x_i8x4 + (w << 3);
            #pragma unroll
            for (int q = 0; q < 8; ++q) acc = __builtin_amdgcn_sudot4(true, qv[q], true, xp4[q], acc, false);
        }
    } else {
        const int n4 = n - n_dense - n_5b;
        for (int w = w_start; w < w_end; ++w) {
            const size_t idx = (size_t)w * n_4b + n4;
            int32_t qv[8];
            srdt_decode_row_4b(s4_u4_wm[idx], lane, s_tp4, qv);
            const int32_t* xp4 = x_i8x4 + (w << 3);
            #pragma unroll
            for (int q = 0; q < 8; ++q) acc = __builtin_amdgcn_sudot4(true, qv[q], true, xp4[q], acc, false);
        }
    }

    float scaled = (float)acc * row_scales[n];
    if (split_k == 1) y_out[n] = scaled;
    else atomicAdd(&y_out[n], scaled);
}

template <int MT>
__global__ void srdt_wmma_3band_4b_kernel(
    const int8_t*   __restrict__ A,
    const uint4*    __restrict__ den_lo_wm,
    const uint4*    __restrict__ den_hi_wm,
    const uint2*    __restrict__ s5_st2_wm,
    const uint32_t* __restrict__ s5_m0_wm,
    const uint2*    __restrict__ s5_m12_wm,
    const uint4*    __restrict__ s4_u4_wm,
    const uint32_t* __restrict__ g_tp4_biased,
    int32_t*        __restrict__ C_i32,
    int M, int n_dense, int n_5b, int n_4b, int K
) {
    __shared__ uint32_t s_tp4[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_tp4[i] = g_tp4_biased[i];
    __syncthreads();

    const int N = n_dense + n_5b + n_4b;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_in_tile = lane & 15;
    const int sub_half = lane >> 4;

    const int m_block = blockIdx.y * (MT * 16);
    const int n_base = (blockIdx.x * 4 + wave_id) * 32;
    if (n_base >= N) return;

    const int n = n_base + lane;
    const int band = (n_base < n_dense) ? 0 : ((n_base < n_dense + n_5b) ? 1 : 2);
    const int n_local = (band == 0) ? n : ((band == 1) ? (n - n_dense) : (n - n_dense - n_5b));

    v8i acc_lo[MT], acc_hi[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc_lo[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_hi[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int K32 = K >> 5;
    for (int k32 = 0; k32 < K32; ++k32) {
        int32_t qv[8];
        if (band == 0) {
            const size_t idx = (size_t)k32 * n_dense + n_local;
            uint4 lo = den_lo_wm[idx], hi = den_hi_wm[idx];
            qv[0] = (int32_t)lo.x; qv[1] = (int32_t)lo.y; qv[2] = (int32_t)lo.z; qv[3] = (int32_t)lo.w;
            qv[4] = (int32_t)hi.x; qv[5] = (int32_t)hi.y; qv[6] = (int32_t)hi.z; qv[7] = (int32_t)hi.w;
        } else if (band == 1) {
            const size_t idx = (size_t)k32 * n_5b + n_local;
            srdt_decode_row_5b(s5_st2_wm[idx], s5_m0_wm[idx], s5_m12_wm[idx], lane, s_tp4, qv);
        } else {
            const size_t idx = (size_t)k32 * n_4b + n_local;
            srdt_decode_row_4b(s4_u4_wm[idx], lane, s_tp4, qv);
        }

        int32_t x0 = __shfl_xor(sub_half ? qv[0] : qv[2], 16, 32);
        int32_t x1 = __shfl_xor(sub_half ? qv[1] : qv[3], 16, 32);
        int32_t x4 = __shfl_xor(sub_half ? qv[4] : qv[6], 16, 32);
        int32_t x5 = __shfl_xor(sub_half ? qv[5] : qv[7], 16, 32);

        v2i b0_lo = sub_half ? v2i{x0, x1}       : v2i{qv[0], qv[1]};
        v2i b1_lo = sub_half ? v2i{x4, x5}       : v2i{qv[4], qv[5]};
        v2i b0_hi = sub_half ? v2i{qv[2], qv[3]} : v2i{x0, x1};
        v2i b1_hi = sub_half ? v2i{qv[6], qv[7]} : v2i{x4, x5};

        const int k_base = k32 << 5;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int row = m_block + mt * 16 + col_in_tile;
            v2i a0 = {0, 0};
            if (row < M) {
                const int* ap0 = reinterpret_cast<const int*>(A + (size_t)row * K + k_base + sub_half * 8);
                a0 = {ap0[0], ap0[1]};
            }
            acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0_lo, acc_lo[mt], false);
            acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0_hi, acc_hi[mt], false);
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int row = m_block + mt * 16 + col_in_tile;
            v2i a1 = {0, 0};
            if (row < M) {
                const int* ap1 = reinterpret_cast<const int*>(A + (size_t)row * K + k_base + 16 + sub_half * 8);
                a1 = {ap1[0], ap1[1]};
            }
            acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1_lo, acc_lo[mt], false);
            acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1_hi, acc_hi[mt], false);
        }
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int row0 = m_block + mt * 16 + sub_half * 8;
        int col_lo = n_base + col_in_tile;
        int col_hi = n_base + 16 + col_in_tile;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + i < M) {
                C_i32[(size_t)(row0 + i) * N + col_lo] = acc_lo[mt][i];
                C_i32[(size_t)(row0 + i) * N + col_hi] = acc_hi[mt][i];
            }
        }
    }
}

__global__ void srdt_wmma_3band_4b_128x128_kernel(
    const int8_t*   __restrict__ A,
    const uint4*    __restrict__ den_lo_wm,
    const uint4*    __restrict__ den_hi_wm,
    const uint2*    __restrict__ s5_st2_wm,
    const uint32_t* __restrict__ s5_m0_wm,
    const uint2*    __restrict__ s5_m12_wm,
    const uint4*    __restrict__ s4_u4_wm,
    const uint32_t* __restrict__ g_tp4_biased,
    int32_t*        __restrict__ C_i32,
    int M, int n_dense, int n_5b, int n_4b, int K
) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ int32_t s_B[128 * 9];
    __shared__ int32_t s_A[128 * 9];
    for (int i = threadIdx.x; i < 4096; i += 256) s_tp4[i] = g_tp4_biased[i];
    __syncthreads();

    const int N = n_dense + n_5b + n_4b;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nw = wave_id & 3;
    const int mw = wave_id >> 2;
    const int col_in_tile = lane & 15;
    const int sub_half = lane >> 4;

    const int n_blk = blockIdx.x * 128;
    const int m_blk = blockIdx.y * 128;
    const int n_wave_base = n_blk + nw * 32;
    const int m_wave_base = m_blk + mw * 64;

    const int n_dec = n_wave_base + lane;
    const int band = (n_wave_base < n_dense) ? 0 : ((n_wave_base < n_dense + n_5b) ? 1 : 2);
    const int n_local = (band == 0) ? n_dec : ((band == 1) ? (n_dec - n_dense) : (n_dec - n_dense - n_5b));

    v8i acc_lo[4], acc_hi[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc_lo[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_hi[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int K32 = K >> 5;
    const int K4 = K >> 2;
    const int32_t* A_i32 = reinterpret_cast<const int32_t*>(A);
    const int tid_a = threadIdx.x - 128;
    const int a_row_base = tid_a >> 1;
    const int a_half = tid_a & 1;

    for (int k32 = 0; k32 < K32; ++k32) {
        if (mw == 0) {
            if (n_wave_base < N) {
                int32_t qv[8];
                if (band == 0) {
                    const size_t idx = (size_t)k32 * n_dense + n_local;
                    uint4 lo = den_lo_wm[idx], hi = den_hi_wm[idx];
                    qv[0] = (int32_t)lo.x; qv[1] = (int32_t)lo.y; qv[2] = (int32_t)lo.z; qv[3] = (int32_t)lo.w;
                    qv[4] = (int32_t)hi.x; qv[5] = (int32_t)hi.y; qv[6] = (int32_t)hi.z; qv[7] = (int32_t)hi.w;
                } else if (band == 1) {
                    const size_t idx = (size_t)k32 * n_5b + n_local;
                    srdt_decode_row_5b(s5_st2_wm[idx], s5_m0_wm[idx], s5_m12_wm[idx], lane, s_tp4, qv);
                } else {
                    const size_t idx = (size_t)k32 * n_4b + n_local;
                    srdt_decode_row_4b(s4_u4_wm[idx], lane, s_tp4, qv);
                }
                int32_t* sb = s_B + (nw * 32 + lane) * 9;
                #pragma unroll
                for (int q = 0; q < 8; ++q) sb[q] = qv[q];
            }
        } else {
            const int k_u4 = (k32 << 3) + (a_half << 2);
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int r_loc = a_row_base + step * 64;
                int r_glb = m_blk + r_loc;
                int32_t* sa = s_A + r_loc * 9 + (a_half << 2);
                if (r_glb < M) {
                    const uint4 av = *reinterpret_cast<const uint4*>(A_i32 + (size_t)r_glb * K4 + k_u4);
                    sa[0] = (int32_t)av.x; sa[1] = (int32_t)av.y; sa[2] = (int32_t)av.z; sa[3] = (int32_t)av.w;
                } else {
                    sa[0] = 0; sa[1] = 0; sa[2] = 0; sa[3] = 0;
                }
            }
        }
        __syncthreads();

        if (n_wave_base < N) {
            const int r_lo = nw * 32 + col_in_tile;
            const int r_hi = r_lo + 16;
            const int q0 = sub_half * 2;
            const int q1 = 4 + sub_half * 2;
            v2i b0_lo = {s_B[r_lo * 9 + q0], s_B[r_lo * 9 + q0 + 1]};
            v2i b1_lo = {s_B[r_lo * 9 + q1], s_B[r_lo * 9 + q1 + 1]};
            v2i b0_hi = {s_B[r_hi * 9 + q0], s_B[r_hi * 9 + q0 + 1]};
            v2i b1_hi = {s_B[r_hi * 9 + q1], s_B[r_hi * 9 + q1 + 1]};

            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                int ra = mw * 64 + mt * 16 + col_in_tile;
                v2i a0 = {s_A[ra * 9 + q0], s_A[ra * 9 + q0 + 1]};
                acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0_lo, acc_lo[mt], false);
                acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0_hi, acc_hi[mt], false);
            }
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                int ra = mw * 64 + mt * 16 + col_in_tile;
                v2i a1 = {s_A[ra * 9 + q1], s_A[ra * 9 + q1 + 1]};
                acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1_lo, acc_lo[mt], false);
                acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1_hi, acc_hi[mt], false);
            }
        }
        __syncthreads();
    }

    if (n_wave_base < N) {
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int row0 = m_wave_base + mt * 16 + sub_half * 8;
            int col_lo = n_wave_base + col_in_tile;
            int col_hi = n_wave_base + 16 + col_in_tile;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (row0 + i < M) {
                    C_i32[(size_t)(row0 + i) * N + col_lo] = acc_lo[mt][i];
                    C_i32[(size_t)(row0 + i) * N + col_hi] = acc_hi[mt][i];
                }
            }
        }
    }
}

__global__ void srdt_unpack_3band_4b_kernel(
    const uint4*    __restrict__ den_lo_wm,
    const uint4*    __restrict__ den_hi_wm,
    const uint2*    __restrict__ s5_st2_wm,
    const uint32_t* __restrict__ s5_m0_wm,
    const uint2*    __restrict__ s5_m12_wm,
    const uint4*    __restrict__ s4_u4_wm,
    const uint32_t* __restrict__ g_tp4_biased,
    int32_t*        __restrict__ out_i8x4_rm,
    int n_dense, int n_5b, int n_4b, int K
) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ int32_t s_tile[8][32 * 9];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_tp4[i] = g_tp4_biased[i];
    __syncthreads();

    const int N = n_dense + n_5b + n_4b;
    const int n_words = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_base = blockIdx.x * 32;
    const int w = blockIdx.y * 8 + wave_id;
    if (n_base >= N || w >= n_words) return;

    const int n = n_base + lane;
    int32_t qv[8];
    if (n_base < n_dense) {
        const size_t idx = (size_t)w * n_dense + n;
        uint4 lo = den_lo_wm[idx], hi = den_hi_wm[idx];
        qv[0] = (int32_t)lo.x; qv[1] = (int32_t)lo.y; qv[2] = (int32_t)lo.z; qv[3] = (int32_t)lo.w;
        qv[4] = (int32_t)hi.x; qv[5] = (int32_t)hi.y; qv[6] = (int32_t)hi.z; qv[7] = (int32_t)hi.w;
    } else if (n_base < n_dense + n_5b) {
        const size_t idx = (size_t)w * n_5b + (n - n_dense);
        srdt_decode_row_5b(s5_st2_wm[idx], s5_m0_wm[idx], s5_m12_wm[idx], lane, s_tp4, qv);
    } else {
        const size_t idx = (size_t)w * n_4b + (n - n_dense - n_5b);
        srdt_decode_row_4b(s4_u4_wm[idx], lane, s_tp4, qv);
    }

    int32_t* st = s_tile[wave_id];
    #pragma unroll
    for (int q = 0; q < 8; ++q) st[lane * 9 + q] = qv[q];
    __threadfence_block();

    const int r_grp = lane >> 1;
    const int h_out = lane & 1;
    const int K16 = K >> 4;
    uint4* out_u4_rm = reinterpret_cast<uint4*>(out_i8x4_rm);
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int r = (step << 4) + r_grp;
        int base = r * 9 + (h_out << 2);
        out_u4_rm[(size_t)(n_base + r) * K16 + (w << 1) + h_out] =
            make_uint4((uint32_t)st[base], (uint32_t)st[base + 1], (uint32_t)st[base + 2], (uint32_t)st[base + 3]);
    }
}

// ============================================================================
// [4] 3b-Base 1-Launch 3-Band Kernels (Dense INT8 + srdt4b + srdt3b)
//     16 KiB Tp[4096] + 1 KiB Tp_3b[256] = 17 KiB LDS
// ============================================================================
__global__ void srdt_gemv_3band_3b_kernel(
    const uint4*    __restrict__ den_lo_wm,
    const uint4*    __restrict__ den_hi_wm,
    const uint4*    __restrict__ s4_u4_wm,
    const uint32_t* __restrict__ s3_st_wm,
    const uint2*    __restrict__ s3_pv_wm,
    const uint32_t* __restrict__ g_tp4_biased,
    const uint32_t* __restrict__ g_tp3_biased,
    const float*    __restrict__ row_scales,
    const int32_t*  __restrict__ x_i8x4,
    float*          __restrict__ y_out,
    int n_dense, int n_4b, int n_3b, int K, int split_k
) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ uint32_t s_tp3[256];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_tp4[i] = g_tp4_biased[i];
    if (threadIdx.x < 256) s_tp3[threadIdx.x] = g_tp3_biased[threadIdx.x];
    __syncthreads();

    const int N = n_dense + n_4b + n_3b;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const int lane = threadIdx.x & 31;
    const int n_words = K >> 5;
    const int sk_id = blockIdx.y;
    const int wps = (n_words + split_k - 1) / split_k;
    const int w_start = sk_id * wps;
    int w_end = w_start + wps;
    if (w_end > n_words) w_end = n_words;
    if (w_start >= w_end) return;

    int32_t acc = 0;
    if (n < n_dense) {
        for (int w = w_start; w < w_end; ++w) {
            const size_t idx = (size_t)w * n_dense + n;
            uint4 lo = den_lo_wm[idx], hi = den_hi_wm[idx];
            const int32_t* xp4 = x_i8x4 + (w << 3);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)lo.x, true, xp4[0], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)lo.y, true, xp4[1], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)lo.z, true, xp4[2], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)lo.w, true, xp4[3], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)hi.x, true, xp4[4], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)hi.y, true, xp4[5], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)hi.z, true, xp4[6], acc, false);
            acc = __builtin_amdgcn_sudot4(true, (int32_t)hi.w, true, xp4[7], acc, false);
        }
    } else if (n < n_dense + n_4b) {
        const int n4 = n - n_dense;
        for (int w = w_start; w < w_end; ++w) {
            const size_t idx = (size_t)w * n_4b + n4;
            int32_t qv[8];
            srdt_decode_row_4b(s4_u4_wm[idx], lane, s_tp4, qv);
            const int32_t* xp4 = x_i8x4 + (w << 3);
            #pragma unroll
            for (int q = 0; q < 8; ++q) acc = __builtin_amdgcn_sudot4(true, qv[q], true, xp4[q], acc, false);
        }
    } else {
        const int n3 = n - n_dense - n_4b;
        for (int w = w_start; w < w_end; ++w) {
            const size_t idx = (size_t)w * n_3b + n3;
            int32_t qv[8];
            srdt_decode_row_3b(s3_st_wm[idx], s3_pv_wm[idx], lane, s_tp3, qv);
            const int32_t* xp4 = x_i8x4 + (w << 3);
            #pragma unroll
            for (int q = 0; q < 8; ++q) acc = __builtin_amdgcn_sudot4(true, qv[q], true, xp4[q], acc, false);
        }
    }

    float scaled = (float)acc * row_scales[n];
    if (split_k == 1) y_out[n] = scaled;
    else atomicAdd(&y_out[n], scaled);
}

template <int MT>
__global__ void srdt_wmma_3band_3b_kernel(
    const int8_t*   __restrict__ A,
    const uint4*    __restrict__ den_lo_wm,
    const uint4*    __restrict__ den_hi_wm,
    const uint4*    __restrict__ s4_u4_wm,
    const uint32_t* __restrict__ s3_st_wm,
    const uint2*    __restrict__ s3_pv_wm,
    const uint32_t* __restrict__ g_tp4_biased,
    const uint32_t* __restrict__ g_tp3_biased,
    int32_t*        __restrict__ C_i32,
    int M, int n_dense, int n_4b, int n_3b, int K
) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ uint32_t s_tp3[256];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_tp4[i] = g_tp4_biased[i];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_tp3[i] = g_tp3_biased[i];
    __syncthreads();

    const int N = n_dense + n_4b + n_3b;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_in_tile = lane & 15;
    const int sub_half = lane >> 4;

    const int m_block = blockIdx.y * (MT * 16);
    const int n_base = (blockIdx.x * 4 + wave_id) * 32;
    if (n_base >= N) return;

    const int n = n_base + lane;
    const int band = (n_base < n_dense) ? 0 : ((n_base < n_dense + n_4b) ? 1 : 2);
    const int n_local = (band == 0) ? n : ((band == 1) ? (n - n_dense) : (n - n_dense - n_4b));

    v8i acc_lo[MT], acc_hi[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc_lo[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_hi[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int K32 = K >> 5;
    for (int k32 = 0; k32 < K32; ++k32) {
        int32_t qv[8];
        if (band == 0) {
            const size_t idx = (size_t)k32 * n_dense + n_local;
            uint4 lo = den_lo_wm[idx], hi = den_hi_wm[idx];
            qv[0] = (int32_t)lo.x; qv[1] = (int32_t)lo.y; qv[2] = (int32_t)lo.z; qv[3] = (int32_t)lo.w;
            qv[4] = (int32_t)hi.x; qv[5] = (int32_t)hi.y; qv[6] = (int32_t)hi.z; qv[7] = (int32_t)hi.w;
        } else if (band == 1) {
            const size_t idx = (size_t)k32 * n_4b + n_local;
            srdt_decode_row_4b(s4_u4_wm[idx], lane, s_tp4, qv);
        } else {
            const size_t idx = (size_t)k32 * n_3b + n_local;
            srdt_decode_row_3b(s3_st_wm[idx], s3_pv_wm[idx], lane, s_tp3, qv);
        }

        int32_t x0 = __shfl_xor(sub_half ? qv[0] : qv[2], 16, 32);
        int32_t x1 = __shfl_xor(sub_half ? qv[1] : qv[3], 16, 32);
        int32_t x4 = __shfl_xor(sub_half ? qv[4] : qv[6], 16, 32);
        int32_t x5 = __shfl_xor(sub_half ? qv[5] : qv[7], 16, 32);

        v2i b0_lo = sub_half ? v2i{x0, x1}       : v2i{qv[0], qv[1]};
        v2i b1_lo = sub_half ? v2i{x4, x5}       : v2i{qv[4], qv[5]};
        v2i b0_hi = sub_half ? v2i{qv[2], qv[3]} : v2i{x0, x1};
        v2i b1_hi = sub_half ? v2i{qv[6], qv[7]} : v2i{x4, x5};

        const int k_base = k32 << 5;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int row = m_block + mt * 16 + col_in_tile;
            v2i a0 = {0, 0};
            if (row < M) {
                const int* ap0 = reinterpret_cast<const int*>(A + (size_t)row * K + k_base + sub_half * 8);
                a0 = {ap0[0], ap0[1]};
            }
            acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0_lo, acc_lo[mt], false);
            acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0_hi, acc_hi[mt], false);
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int row = m_block + mt * 16 + col_in_tile;
            v2i a1 = {0, 0};
            if (row < M) {
                const int* ap1 = reinterpret_cast<const int*>(A + (size_t)row * K + k_base + 16 + sub_half * 8);
                a1 = {ap1[0], ap1[1]};
            }
            acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1_lo, acc_lo[mt], false);
            acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1_hi, acc_hi[mt], false);
        }
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int row0 = m_block + mt * 16 + sub_half * 8;
        int col_lo = n_base + col_in_tile;
        int col_hi = n_base + 16 + col_in_tile;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + i < M) {
                C_i32[(size_t)(row0 + i) * N + col_lo] = acc_lo[mt][i];
                C_i32[(size_t)(row0 + i) * N + col_hi] = acc_hi[mt][i];
            }
        }
    }
}

__global__ void srdt_unpack_3band_3b_kernel(
    const uint4*    __restrict__ den_lo_wm,
    const uint4*    __restrict__ den_hi_wm,
    const uint4*    __restrict__ s4_u4_wm,
    const uint32_t* __restrict__ s3_st_wm,
    const uint2*    __restrict__ s3_pv_wm,
    const uint32_t* __restrict__ g_tp4_biased,
    const uint32_t* __restrict__ g_tp3_biased,
    int32_t*        __restrict__ out_i8x4_rm,
    int n_dense, int n_4b, int n_3b, int K
) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ uint32_t s_tp3[256];
    __shared__ int32_t s_tile[8][32 * 9];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_tp4[i] = g_tp4_biased[i];
    if (threadIdx.x < 256) s_tp3[threadIdx.x] = g_tp3_biased[threadIdx.x];
    __syncthreads();

    const int N = n_dense + n_4b + n_3b;
    const int n_words = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_base = blockIdx.x * 32;
    const int w = blockIdx.y * 8 + wave_id;
    if (n_base >= N || w >= n_words) return;

    const int n = n_base + lane;
    int32_t qv[8];
    if (n_base < n_dense) {
        const size_t idx = (size_t)w * n_dense + n;
        uint4 lo = den_lo_wm[idx], hi = den_hi_wm[idx];
        qv[0] = (int32_t)lo.x; qv[1] = (int32_t)lo.y; qv[2] = (int32_t)lo.z; qv[3] = (int32_t)lo.w;
        qv[4] = (int32_t)hi.x; qv[5] = (int32_t)hi.y; qv[6] = (int32_t)hi.z; qv[7] = (int32_t)hi.w;
    } else if (n_base < n_dense + n_4b) {
        const size_t idx = (size_t)w * n_4b + (n - n_dense);
        srdt_decode_row_4b(s4_u4_wm[idx], lane, s_tp4, qv);
    } else {
        const size_t idx = (size_t)w * n_3b + (n - n_dense - n_4b);
        srdt_decode_row_3b(s3_st_wm[idx], s3_pv_wm[idx], lane, s_tp3, qv);
    }

    int32_t* st = s_tile[wave_id];
    #pragma unroll
    for (int q = 0; q < 8; ++q) st[lane * 9 + q] = qv[q];
    __threadfence_block();

    const int r_grp = lane >> 1;
    const int h_out = lane & 1;
    const int K16 = K >> 4;
    uint4* out_u4_rm = reinterpret_cast<uint4*>(out_i8x4_rm);
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int r = (step << 4) + r_grp;
        int base = r * 9 + (h_out << 2);
        out_u4_rm[(size_t)(n_base + r) * K16 + (w << 1) + h_out] =
            make_uint4((uint32_t)st[base], (uint32_t)st[base + 1], (uint32_t)st[base + 2], (uint32_t)st[base + 3]);
    }
}

// ============================================================================
// [5] C ABI Launchers
// ============================================================================
extern "C" {

int srdt_encode_batch(
    int mode,                 // 3 = srdt3b, 4 = srdt4b, 5 = srdt5b-A
    int k_grid,               // 1, 2, or 4
    const int32_t* x_q1_all,  // [B, T_q, 4]
    const void* grid_lut,
    const uint8_t* axis_lut,
    const uint32_t* tp_i8x4,
    const uint32_t* tp_biased,
    int32_t* cost_buf0,       // [B, 65536]
    int32_t* cost_buf1,       // [B, 65536]
    uint8_t* bp_all,          // [T_q, B, n_mid]
    int32_t* out_i8x4,        // [B, T_q]
    void* out_p0,             // nullable packed output 0
    void* out_p1,             // nullable packed output 1
    int B,
    int T_q,
    void* stream_ptr
) {
    hipStream_t stream = (hipStream_t)stream_ptr;
    dim3 iblk(256), igrid(65536 / 256, B);
    hipLaunchKernelGGL(srdt_init_dp_v16_kernel, igrid, iblk, 0, stream, cost_buf0, B);

    int32_t* cin = cost_buf0;
    int32_t* cout = cost_buf1;
    const size_t n_mid = (mode == 5) ? 256 : 4096;
    const size_t bp_step = (size_t)B * n_mid;

    if (mode == 5) {
        dim3 vblk(256), vgrid(256, B);
        for (int t = 0; t < T_q; ++t) {
            uint8_t* bp_row = bp_all + (size_t)t * bp_step;
            if (k_grid == 1) {
                hipLaunchKernelGGL((srdt_viterbi_step_kt8_v16_kernel<1>), vgrid, vblk, 0, stream,
                    cin, cout, bp_row, x_q1_all, grid_lut, axis_lut, T_q, t);
            } else if (k_grid == 2) {
                hipLaunchKernelGGL((srdt_viterbi_step_kt8_v16_kernel<2>), vgrid, vblk, 0, stream,
                    cin, cout, bp_row, x_q1_all, grid_lut, axis_lut, T_q, t);
            } else {
                hipLaunchKernelGGL((srdt_viterbi_step_kt8_v16_kernel<4>), vgrid, vblk, 0, stream,
                    cin, cout, bp_row, x_q1_all, grid_lut, axis_lut, T_q, t);
            }
            int32_t* tmp = cin; cin = cout; cout = tmp;
        }
        hipLaunchKernelGGL((srdt_traceback_pack_kernel<5, 8, 4096>), dim3(B), dim3(256), 0, stream,
            cin, bp_all, x_q1_all, tp_i8x4, tp_biased, out_i8x4, out_p0, out_p1, B, T_q);
    } else {
        dim3 vblk(256), vgrid(4096 / 256, B);
        for (int t = 0; t < T_q; ++t) {
            uint8_t* bp_row = bp_all + (size_t)t * bp_step;
            if (k_grid == 1) {
                hipLaunchKernelGGL((srdt_viterbi_step_kt4_v16_kernel<1>), vgrid, vblk, 0, stream,
                    cin, cout, bp_row, x_q1_all, grid_lut, axis_lut, T_q, t);
            } else if (k_grid == 2) {
                hipLaunchKernelGGL((srdt_viterbi_step_kt4_v16_kernel<2>), vgrid, vblk, 0, stream,
                    cin, cout, bp_row, x_q1_all, grid_lut, axis_lut, T_q, t);
            } else {
                hipLaunchKernelGGL((srdt_viterbi_step_kt4_v16_kernel<4>), vgrid, vblk, 0, stream,
                    cin, cout, bp_row, x_q1_all, grid_lut, axis_lut, T_q, t);
            }
            int32_t* tmp = cin; cin = cout; cout = tmp;
        }
        if (mode == 3) {
            hipLaunchKernelGGL((srdt_traceback_pack_kernel<3, 4, 256>), dim3(B), dim3(256), 0, stream,
                cin, bp_all, x_q1_all, tp_i8x4, tp_biased, out_i8x4, out_p0, out_p1, B, T_q);
        } else {
            hipLaunchKernelGGL((srdt_traceback_pack_kernel<4, 4, 4096>), dim3(B), dim3(256), 0, stream,
                cin, bp_all, x_q1_all, tp_i8x4, tp_biased, out_i8x4, out_p0, out_p1, B, T_q);
        }
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int srdt_launch_gemv_3band_4b(
    const uint4* den_lo, const uint4* den_hi,
    const uint2* s5_st2, const uint32_t* s5_m0, const uint2* s5_m12,
    const uint4* s4_u4, const uint32_t* tp4, const float* sc,
    const int32_t* x, float* y,
    int n_dense, int n_5b, int n_4b, int K, int sk, void* stream_ptr
) {
    hipStream_t stream = (hipStream_t)stream_ptr;
    int N = n_dense + n_5b + n_4b;
    if (sk > 1) (void)hipMemsetAsync(y, 0, (size_t)N * sizeof(float), stream);
    dim3 block(256), grid((N + 255) / 256, sk);
    hipLaunchKernelGGL(srdt_gemv_3band_4b_kernel, grid, block, 0, stream,
        den_lo, den_hi, s5_st2, s5_m0, s5_m12, s4_u4, tp4, sc, x, y,
        n_dense, n_5b, n_4b, K, sk);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int srdt_launch_wmma_3band_4b(
    int variant, // 1=MT1, 2=MT2, 4=MT4, 8=MT8, 128=Dual-LDS 128x128
    const int8_t* A,
    const uint4* den_lo, const uint4* den_hi,
    const uint2* s5_st2, const uint32_t* s5_m0, const uint2* s5_m12,
    const uint4* s4_u4, const uint32_t* tp4, int32_t* C_i32,
    int M, int n_dense, int n_5b, int n_4b, int K, void* stream_ptr
) {
    hipStream_t stream = (hipStream_t)stream_ptr;
    int N = n_dense + n_5b + n_4b;
    if (variant == 128) {
        dim3 block(256), grid((N + 127) / 128, (M + 127) / 128);
        hipLaunchKernelGGL(srdt_wmma_3band_4b_128x128_kernel, grid, block, 0, stream,
            A, den_lo, den_hi, s5_st2, s5_m0, s5_m12, s4_u4, tp4, C_i32, M, n_dense, n_5b, n_4b, K);
    } else {
        int mt = (variant == 1 || variant == 2 || variant == 4 || variant == 8) ? variant : 4;
        dim3 block(128), grid((N + 127) / 128, (M + mt * 16 - 1) / (mt * 16));
        if (mt == 1) {
            hipLaunchKernelGGL((srdt_wmma_3band_4b_kernel<1>), grid, block, 0, stream,
                A, den_lo, den_hi, s5_st2, s5_m0, s5_m12, s4_u4, tp4, C_i32, M, n_dense, n_5b, n_4b, K);
        } else if (mt == 2) {
            hipLaunchKernelGGL((srdt_wmma_3band_4b_kernel<2>), grid, block, 0, stream,
                A, den_lo, den_hi, s5_st2, s5_m0, s5_m12, s4_u4, tp4, C_i32, M, n_dense, n_5b, n_4b, K);
        } else if (mt == 4) {
            hipLaunchKernelGGL((srdt_wmma_3band_4b_kernel<4>), grid, block, 0, stream,
                A, den_lo, den_hi, s5_st2, s5_m0, s5_m12, s4_u4, tp4, C_i32, M, n_dense, n_5b, n_4b, K);
        } else {
            hipLaunchKernelGGL((srdt_wmma_3band_4b_kernel<8>), grid, block, 0, stream,
                A, den_lo, den_hi, s5_st2, s5_m0, s5_m12, s4_u4, tp4, C_i32, M, n_dense, n_5b, n_4b, K);
        }
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int srdt_launch_unpack_3band_4b(
    const uint4* den_lo, const uint4* den_hi,
    const uint2* s5_st2, const uint32_t* s5_m0, const uint2* s5_m12,
    const uint4* s4_u4, const uint32_t* tp4, int32_t* out_i8x4_rm,
    int n_dense, int n_5b, int n_4b, int K, void* stream_ptr
) {
    hipStream_t stream = (hipStream_t)stream_ptr;
    int N = n_dense + n_5b + n_4b;
    int n_words = K >> 5;
    dim3 block(256), grid(N / 32, (n_words + 7) / 8);
    hipLaunchKernelGGL(srdt_unpack_3band_4b_kernel, grid, block, 0, stream,
        den_lo, den_hi, s5_st2, s5_m0, s5_m12, s4_u4, tp4, out_i8x4_rm,
        n_dense, n_5b, n_4b, K);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int srdt_launch_gemv_3band_3b(
    const uint4* den_lo, const uint4* den_hi,
    const uint4* s4_u4, const uint32_t* s3_st, const uint2* s3_pv,
    const uint32_t* tp4, const uint32_t* tp3, const float* sc,
    const int32_t* x, float* y,
    int n_dense, int n_4b, int n_3b, int K, int sk, void* stream_ptr
) {
    hipStream_t stream = (hipStream_t)stream_ptr;
    int N = n_dense + n_4b + n_3b;
    if (sk > 1) (void)hipMemsetAsync(y, 0, (size_t)N * sizeof(float), stream);
    dim3 block(256), grid((N + 255) / 256, sk);
    hipLaunchKernelGGL(srdt_gemv_3band_3b_kernel, grid, block, 0, stream,
        den_lo, den_hi, s4_u4, s3_st, s3_pv, tp4, tp3, sc, x, y,
        n_dense, n_4b, n_3b, K, sk);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int srdt_launch_wmma_3band_3b(
    int mt,
    const int8_t* A,
    const uint4* den_lo, const uint4* den_hi,
    const uint4* s4_u4, const uint32_t* s3_st, const uint2* s3_pv,
    const uint32_t* tp4, const uint32_t* tp3, int32_t* C_i32,
    int M, int n_dense, int n_4b, int n_3b, int K, void* stream_ptr
) {
    hipStream_t stream = (hipStream_t)stream_ptr;
    int N = n_dense + n_4b + n_3b;
    int m = (mt == 1 || mt == 2 || mt == 4) ? mt : 4;
    dim3 block(128), grid((N + 127) / 128, (M + m * 16 - 1) / (m * 16));
    if (m == 1) {
        hipLaunchKernelGGL((srdt_wmma_3band_3b_kernel<1>), grid, block, 0, stream,
            A, den_lo, den_hi, s4_u4, s3_st, s3_pv, tp4, tp3, C_i32, M, n_dense, n_4b, n_3b, K);
    } else if (m == 2) {
        hipLaunchKernelGGL((srdt_wmma_3band_3b_kernel<2>), grid, block, 0, stream,
            A, den_lo, den_hi, s4_u4, s3_st, s3_pv, tp4, tp3, C_i32, M, n_dense, n_4b, n_3b, K);
    } else {
        hipLaunchKernelGGL((srdt_wmma_3band_3b_kernel<4>), grid, block, 0, stream,
            A, den_lo, den_hi, s4_u4, s3_st, s3_pv, tp4, tp3, C_i32, M, n_dense, n_4b, n_3b, K);
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int srdt_launch_unpack_3band_3b(
    const uint4* den_lo, const uint4* den_hi,
    const uint4* s4_u4, const uint32_t* s3_st, const uint2* s3_pv,
    const uint32_t* tp4, const uint32_t* tp3, int32_t* out_i8x4_rm,
    int n_dense, int n_4b, int n_3b, int K, void* stream_ptr
) {
    hipStream_t stream = (hipStream_t)stream_ptr;
    int N = n_dense + n_4b + n_3b;
    int n_words = K >> 5;
    dim3 block(256), grid(N / 32, (n_words + 7) / 8);
    hipLaunchKernelGGL(srdt_unpack_3band_3b_kernel, grid, block, 0, stream,
        den_lo, den_hi, s4_u4, s3_st, s3_pv, tp4, tp3, out_i8x4_rm,
        n_dense, n_4b, n_3b, K);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

}
