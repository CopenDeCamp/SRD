// =============================================================================
// Standalone ROCm/HIP EXL3-INT8 (mul24, 0x00DCD12D) Viterbi trellis quantizer
// and bit-packer extracted from ~/work/shelf/tools/quantize/exl3_int8:
//   - rocm/quant/codebook_rdna.hip.h
//   - rocm/quant/quantize_tiles_kernel_rdna.hip.h
//   - rocm/hip_compat.hip.h
//   - quant/pack.cu
//
// Compiled directly with `hipcc -shared -fPIC --offload-arch=gfx1201
// -DEXL3_MUL1_MULT=0x00DCD12Du` and called via ctypes (no Python.h / ATen).
// =============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>

#ifndef EXL3_MUL1_MULT
#define EXL3_MUL1_MULT 0x00DCD12Du
#endif

static_assert(EXL3_MUL1_MULT == 0x00DCD12Du, "EXL3-INT8 requires mul24 (0x00DCD12Du)");

#define H_INF __ushort_as_half(0x7c00)

union half2_uint32
{
    uint32_t as_uint32;
    half2 as_half2;
    __device__ half2_uint32(uint32_t val) : as_uint32(val) {}
    __device__ half2_uint32(half2 val) : as_half2(val) {}
    __device__ half2_uint32() : as_uint32(0) {}
};

union half_uint16
{
    uint16_t as_uint16;
    half as_half;
    __device__ half_uint16(uint16_t val) : as_uint16(val) {}
    __device__ half_uint16(half val) : as_half(val) {}
    __device__ half_uint16() : as_uint16(0) {}
};

__device__ __forceinline__ unsigned int exl3_dp4a(unsigned int a, unsigned int b, unsigned int c)
{
    return __builtin_amdgcn_udot4(a, b, c, false);
}

__device__ __forceinline__ uint32_t exl3_swap16(uint32_t x)
{
    return (x << 16) | (x >> 16);
}

// Verbatim mul1 / mul24 codebook decoder from codebook_rdna.hip.h
__device__ __forceinline__ half2 decode_mul1_product_2(uint32_t x0, uint32_t x1)
{
    const uint32_t acc = 0x6400u;  // 0x6400 -> 1024.0 .. 0x67FF -> 2047.0
    uint32_t sum0 = exl3_dp4a(x0, 0x01010101u, acc);
    uint32_t sum1 = exl3_dp4a(x1, 0x01010101u, acc);
    half2 k_inv_h2 = __half2half2(__ushort_as_half(0x1eee));   //  887 / 131072 = S_FIX / 4
    half2 k_bias_h2 = __half2half2(__ushort_as_half(0xc931));  // (-1024 - 510) * k_inv_h
    half_uint16 h0((uint16_t) sum0);
    half_uint16 h1((uint16_t) sum1);
    return __hfma2(__halves2half2(h0.as_half, h1.as_half), k_inv_h2, k_bias_h2);
}

__device__ __forceinline__ half decode_mul1_scalar(uint32_t state)
{
    uint32_t x = state * EXL3_MUL1_MULT;
    const uint32_t acc = 0x6400u;
    uint32_t sum = exl3_dp4a(x, 0x01010101u, acc);
    const __half k_inv_h = __ushort_as_half(0x1eee);
    const __half k_bias_h = __ushort_as_half(0xc931);
    half_uint16 h((uint16_t) sum);
    return __hfma(h.as_half, k_inv_h, k_bias_h);
}

__device__ __forceinline__ half2 grid_round_2(half2 v, float s0)
{
    if (s0 <= 0.0f) return v;
    float2 f = __half22float2(v);
    f.x = nearbyintf(f.x / s0) * s0;
    f.y = nearbyintf(f.y / s0) * s0;
    return __float22half2_rn(f);
}

__device__ __forceinline__ half grid_round_1(half v, float s0)
{
    if (s0 <= 0.0f) return v;
    float f = __half2float(v);
    return __float2half_rn(nearbyintf(f / s0) * s0);
}

// Exact INT8 fixed-grid value matching exl3_int8_ref.decode_q:
//   q = (B - 509) >> 2, value = q * (4 * 887 / 131072) = q * (3548 / 131072)
__device__ __forceinline__ half mul24_int8_value_h(uint32_t product)
{
    const int sum = (int) exl3_dp4a(product, 0x01010101u, 0u);
    return __float2half_rn(((sum - 509) >> 2) * (3548.0f / 131072.0f));
}

__device__ __forceinline__ float mul24_int8_value_f(uint32_t state)
{
    const int sum = (int) exl3_dp4a(state * EXL3_MUL1_MULT, 0x01010101u, 0u);
    return ((sum - 509) >> 2) * (3548.0f / 131072.0f);
}

template <bool ExactInt8>
__device__ __forceinline__ half2 tile_mul24_values(uint32_t a, uint32_t b, float s0)
{
    if constexpr (ExactInt8)
        return __halves2half2(mul24_int8_value_h(a), mul24_int8_value_h(b));
    return grid_round_2(decode_mul1_product_2(a, b), s0);
}

__host__ __device__ constexpr int qt_num_threads(int K)
{
    return (K >= 7) ? (32768 >> K) : 512;
}

__device__ __forceinline__ uint32_t qt_warp_min(uint32_t value)
{
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value = min(value, __shfl_xor(value, offset));
    return value;
}

// Tail-biting Viterbi quantizer verbatim from quantize_tiles_kernel_rdna.hip.h
template <int K, bool HalfBit, bool ExactInt8>
__global__ __launch_bounds__(qt_num_threads(K))
void quantize_tiles_mul24_kernel(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    half* __restrict__ temp_costs_ptr,
    uint16_t* __restrict__ temp_edges_ptr,
    const float s0)
{
    constexpr int L = 256;
    constexpr int NT = qt_num_threads(K);
    constexpr int NW = NT / 32;
    constexpr int edges = 65536 >> K;

    extern __shared__ uint8_t shbuf[];
    uint8_t* sh = shbuf;

    const int tile_idx = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = input_tiles_ptr + (size_t) L * (size_t) tile_idx;
    float* output_tile = output_tiles_ptr + (size_t) L * (size_t) tile_idx;
    uint16_t* output_indices = output_indices_ptr + (size_t) L * (size_t) tile_idx;
    uint16_t* temp_edges = temp_edges_ptr + (size_t) L * (size_t) edges * (size_t) tile_idx;

    half* sh_input_tile = (half*) sh; sh += L * sizeof(half);
    /* sh_min */ sh += 32 * sizeof(half);
    int* sh_idx = (int*) sh; sh += 32 * sizeof(int);

    half* sh_temp_costs = (half*) sh;
    half* temp_costs = (K >= 3) ? sh_temp_costs : (temp_costs_ptr + (size_t) 2 * (size_t) edges * (size_t) tile_idx);
    half* temp_costs_inc = temp_costs + edges;

    for (int i = thread; i < L; i += NT)
        sh_input_tile[i] = __float2half_rn(input_tile[i]);
    __syncthreads();

    auto ring = [&](int i, int roll)
    {
        int ri = i + roll;
        if (ri >= L) ri -= L;
        return ri;
    };

    constexpr bool UseExactInt8 = HalfBit || ExactInt8;

    auto forward = [&](int roll, int pre_state)
    {
        int ri = ring(0, roll);
        half* t = temp_costs;
        temp_costs = temp_costs_inc;
        temp_costs_inc = t;

        const int width = K + (HalfBit && (ri & 1));
        const int next_width = K + (HalfBit && !(ri & 1));
        const int Kr = 16 - next_width;
        const int max_q = 1 << next_width;
        for (int out_edge_idx = 2 * thread; out_edge_idx < (1 << Kr); out_edge_idx += 2 * NT)
        {
            const half2 w2 = __half2half2(sh_input_tile[ri]);
            int in_edge_idx = out_edge_idx >> width;
            uint32_t product0 = (uint32_t) out_edge_idx * EXL3_MUL1_MULT;
            uint32_t product1 = product0 + EXL3_MUL1_MULT;
            half2 decoded2 = tile_mul24_values<UseExactInt8>(product0, product1, s0);
            half2 dh2 = __hsub2(decoded2, w2);
            half2 min_err2 = __hmul2(dh2, dh2);
            if (pre_state >= 0 && in_edge_idx != pre_state) min_err2 = __half2half2(H_INF);
            int min_in_edge0 = in_edge_idx;
            int min_in_edge1 = in_edge_idx;

            const uint32_t product_step = EXL3_MUL1_MULT << Kr;
            #pragma unroll 4
            for (int k = 1; k < max_q; ++k)
            {
                const int state0 = (k << Kr) | out_edge_idx;
                in_edge_idx = state0 >> width;
                product0 += product_step;
                product1 += product_step;
                decoded2 = tile_mul24_values<UseExactInt8>(product0, product1, s0);
                dh2 = __hsub2(decoded2, w2);
                half2 err2 = __hmul2(dh2, dh2);
                if (pre_state >= 0 && in_edge_idx != pre_state) err2 = __half2half2(H_INF);
                if (__hlt(__low2half(err2), __low2half(min_err2)))
                {
                    min_err2 = __halves2half2(__low2half(err2), __high2half(min_err2));
                    min_in_edge0 = in_edge_idx;
                }
                if (__hlt(__high2half(err2), __high2half(min_err2)))
                {
                    min_err2 = __halves2half2(__low2half(min_err2), __high2half(err2));
                    min_in_edge1 = in_edge_idx;
                }
            }

            reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
            if (pre_state >= 0 || ri < L / 2)
            {
                temp_edges[(size_t) edges * ri + out_edge_idx] = (uint16_t) min_in_edge0;
                temp_edges[(size_t) edges * ri + out_edge_idx + 1] = (uint16_t) min_in_edge1;
            }
        }
        __syncthreads();

        for (int i = 1; i < L; ++i)
        {
            ri = ring(i, roll);
            t = temp_costs;
            temp_costs = temp_costs_inc;
            temp_costs_inc = t;

            const int width = K + (HalfBit && (ri & 1));
            const int next_width = K + (HalfBit && !(ri & 1));
            const int Kr = 16 - next_width;
            const int max_q = 1 << next_width;
            const uint32_t product_step = EXL3_MUL1_MULT << Kr;

            for (int out_edge_idx = 2 * thread; out_edge_idx < (1 << Kr); out_edge_idx += 2 * NT)
            {
                const half2 w2 = __half2half2(sh_input_tile[ri]);
                int in_edge_idx = out_edge_idx >> width;
                uint32_t product0 = (uint32_t) out_edge_idx * EXL3_MUL1_MULT;
                uint32_t product1 = product0 + EXL3_MUL1_MULT;
                half2 decoded2 = tile_mul24_values<UseExactInt8>(product0, product1, s0);
                half2 dh2 = __hsub2(decoded2, w2);
                half2 min_err2 = __hfma2(dh2, dh2, __half2half2(temp_costs_inc[in_edge_idx]));
                int min_in_edge0 = in_edge_idx;
                int min_in_edge1 = in_edge_idx;

                #pragma unroll 4
                for (int k = 1; k < max_q; ++k)
                {
                    const int state0 = (k << Kr) | out_edge_idx;
                    in_edge_idx = state0 >> width;
                    product0 += product_step;
                    product1 += product_step;
                    decoded2 = tile_mul24_values<UseExactInt8>(product0, product1, s0);
                    dh2 = __hsub2(decoded2, w2);
                    half2 err2 = __hfma2(dh2, dh2, __half2half2(temp_costs_inc[in_edge_idx]));
                    if (__hlt(__low2half(err2), __low2half(min_err2)))
                    {
                        min_err2 = __halves2half2(__low2half(err2), __high2half(min_err2));
                        min_in_edge0 = in_edge_idx;
                    }
                    if (__hlt(__high2half(err2), __high2half(min_err2)))
                    {
                        min_err2 = __halves2half2(__low2half(min_err2), __high2half(err2));
                        min_in_edge1 = in_edge_idx;
                    }
                }

                reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
                if (pre_state >= 0 || ri < L / 2)
                {
                    temp_edges[(size_t) edges * ri + out_edge_idx] = (uint16_t) min_in_edge0;
                    temp_edges[(size_t) edges * ri + out_edge_idx + 1] = (uint16_t) min_in_edge1;
                }
            }
            __syncthreads();
        }
    };

    auto argmin_cost = [&]()
    {
        uint32_t best = 0x7c00ffffu;
        for (int e = thread; e < edges; e += NT)
        {
            unsigned v = e & 1023;
            unsigned rank = ((__brev(v >> 5) >> 27) << 10) | ((__brev(v & 31) >> 27) << 5) | (e >> 10);
            unsigned key = ((uint32_t) __half_as_ushort(temp_costs[e]) << 16) | rank;
            best = min(best, key);
        }
        best = qt_warp_min(best);
        if ((thread & 31) == 0)
            ((uint32_t*) sh_idx)[thread >> 5] = best;
        __syncthreads();
        if (thread < 32)
        {
            best = thread < NW ? ((uint32_t*) sh_idx)[thread] : 0x7c00ffffu;
            best = qt_warp_min(best);
        }
        unsigned rank = best & 65535;
        unsigned v = ((__brev(rank >> 10) >> 27) << 5) | (__brev((rank >> 5) & 31) >> 27);
        return best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);
    };

    auto backward = [&](int roll, bool write, int edge)
    {
        if (thread == 0)
        {
            for (int i = L - 1; i >= 0; --i)
            {
                const int ri = ring(i, roll);
                const int prev_edge = (int) temp_edges[(size_t) edges * ri + edge];
                const int encoded = (prev_edge << (K + (HalfBit && (ri & 1)))) | edge;
                edge = prev_edge;
                if (write)
                {
                    output_indices[ri] = (uint16_t) encoded;
                    if constexpr (UseExactInt8)
                        output_tile[ri] = mul24_int8_value_f((uint32_t) encoded);
                    else
                        output_tile[ri] = __half2float(grid_round_1(decode_mul1_scalar((uint32_t) encoded), s0));
                }
                else if (ri == 0) break;
            }
        }
        if (thread == 0) sh_idx[0] = edge;
        __syncthreads();
        return sh_idx[0];
    };

    forward(L / 2, -1);
    int end_state = backward(L / 2, false, argmin_cost());
    forward(0, end_state);
    backward(0, true, end_state);
}

// Verbatim trellis packer from quant/pack.cu
template <int K, bool HalfBit = false>
__global__ __launch_bounds__(128)
void pack_trellis_kernel(
    uint16_t* __restrict__ g_packed,
    const uint16_t* __restrict__ g_unpacked)
{
    constexpr int packed_size = 16 * K + 8 * HalfBit;
    __shared__ uint16_t s_unpacked[256];
    __shared__ uint16_t s_packed[packed_size];

    int t = threadIdx.x;
    size_t tile_id = (size_t) gridDim.x * (size_t) blockIdx.y + (size_t) blockIdx.x;
    g_packed += tile_id * packed_size;
    g_unpacked += tile_id * 256;

    ((uint32_t*) s_unpacked)[t] = ((const uint32_t*) g_unpacked)[t];
    __syncthreads();

    constexpr int spans = HalfBit ? 8 : 16;
    const int len = 256 / spans;
    if (t < spans)
    {
        int i = len * t;
        int j = (packed_size / spans) * t;
        int k = 32;
        uint32_t buf = 0;
        for (int n = 0; n < len; ++n)
        {
            uint32_t v = (uint32_t) s_unpacked[i];
            const int width = K + (HalfBit && (n & 1));
            v &= ((1u << width) - 1u);
            k -= width;
            buf |= (v << k);
            if (k <= 16)
            {
                s_packed[j] = (uint16_t) (buf >> 16);
                buf <<= 16;
                k += 16;
                j++;
            }
            i++;
        }
    }
    __syncthreads();

    if (t < packed_size / 2)
        ((uint32_t*) g_packed)[t] = exl3_swap16(((uint32_t*) s_packed)[t]);
}

template <int K, bool HalfBit, bool ExactInt8>
static int launch_qt_chunked(
    const float* in_tiles,
    float* out_tiles,
    uint16_t* out_idx,
    half* temp_costs,
    uint16_t* temp_edges,
    int num_tiles,
    int max_batch,
    float s0)
{
    constexpr int L = 256;
    constexpr int NT = qt_num_threads(K);
    constexpr int edges = 65536 >> K;
    const int cost_arrays = (K >= 3) ? 2 : 0;
    const size_t shmem = (size_t) cost_arrays * edges * sizeof(half) + L * sizeof(half) + 64 + 128;

    hipError_t err = hipFuncSetAttribute(
        (const void*) quantize_tiles_mul24_kernel<K, HalfBit, ExactInt8>,
        hipFuncAttributeMaxDynamicSharedMemorySize,
        (int) shmem);
    if (err != hipSuccess) return (int) err;

    for (int offset = 0; offset < num_tiles; offset += max_batch)
    {
        int count = num_tiles - offset;
        if (count > max_batch) count = max_batch;
        hipLaunchKernelGGL(
            (quantize_tiles_mul24_kernel<K, HalfBit, ExactInt8>),
            dim3(count), dim3(NT), shmem, 0,
            in_tiles + (size_t) offset * L,
            out_tiles + (size_t) offset * L,
            out_idx + (size_t) offset * L,
            temp_costs,
            temp_edges,
            s0);
        err = hipGetLastError();
        if (err != hipSuccess) return (int) err;
    }
    return 0;
}

extern "C" {

uint32_t exl3_int8_mul1_multiplier()
{
    return EXL3_MUL1_MULT;
}

int exl3_int8_quantize_tiles(
    const float* in_tiles,
    float* out_tiles,
    uint16_t* out_idx,
    void* temp_costs,
    uint16_t* temp_edges,
    int num_tiles,
    int K,
    int half_bit,
    int exact_int8_score,
    float s0,
    int max_batch)
{
    if (num_tiles <= 0) return 0;
    if (max_batch <= 0) max_batch = 256;
    half* tc = (half*) temp_costs;

    if (half_bit)
    {
        switch (K)
        {
            case 2: return launch_qt_chunked<2, true, true>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
            case 3: return launch_qt_chunked<3, true, true>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
            case 4: return launch_qt_chunked<4, true, true>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
            default: return -1;
        }
    }
    if (exact_int8_score)
    {
        switch (K)
        {
            case 2: return launch_qt_chunked<2, false, true>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
            case 3: return launch_qt_chunked<3, false, true>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
            case 4: return launch_qt_chunked<4, false, true>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
            case 5: return launch_qt_chunked<5, false, true>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
            case 6: return launch_qt_chunked<6, false, true>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
            case 7: return launch_qt_chunked<7, false, true>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
            case 8: return launch_qt_chunked<8, false, true>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
            default: return -1;
        }
    }
    switch (K)
    {
        case 2: return launch_qt_chunked<2, false, false>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
        case 3: return launch_qt_chunked<3, false, false>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
        case 4: return launch_qt_chunked<4, false, false>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
        case 5: return launch_qt_chunked<5, false, false>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
        case 6: return launch_qt_chunked<6, false, false>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
        case 7: return launch_qt_chunked<7, false, false>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
        case 8: return launch_qt_chunked<8, false, false>(in_tiles, out_tiles, out_idx, tc, temp_edges, num_tiles, max_batch, s0);
        default: return -1;
    }
}

int exl3_int8_pack_trellis(
    uint16_t* packed,
    const uint16_t* unpacked,
    int kt,
    int nt,
    int K,
    int half_bit)
{
    if (kt <= 0 || nt <= 0) return 0;
    dim3 grid(kt, nt);
    dim3 block(128);
    if (half_bit)
    {
        switch (K)
        {
            case 2: hipLaunchKernelGGL((pack_trellis_kernel<2, true>), grid, block, 0, 0, packed, unpacked); break;
            case 3: hipLaunchKernelGGL((pack_trellis_kernel<3, true>), grid, block, 0, 0, packed, unpacked); break;
            case 4: hipLaunchKernelGGL((pack_trellis_kernel<4, true>), grid, block, 0, 0, packed, unpacked); break;
            default: return -1;
        }
    }
    else
    {
        switch (K)
        {
            case 1: hipLaunchKernelGGL((pack_trellis_kernel<1, false>), grid, block, 0, 0, packed, unpacked); break;
            case 2: hipLaunchKernelGGL((pack_trellis_kernel<2, false>), grid, block, 0, 0, packed, unpacked); break;
            case 3: hipLaunchKernelGGL((pack_trellis_kernel<3, false>), grid, block, 0, 0, packed, unpacked); break;
            case 4: hipLaunchKernelGGL((pack_trellis_kernel<4, false>), grid, block, 0, 0, packed, unpacked); break;
            case 5: hipLaunchKernelGGL((pack_trellis_kernel<5, false>), grid, block, 0, 0, packed, unpacked); break;
            case 6: hipLaunchKernelGGL((pack_trellis_kernel<6, false>), grid, block, 0, 0, packed, unpacked); break;
            case 7: hipLaunchKernelGGL((pack_trellis_kernel<7, false>), grid, block, 0, 0, packed, unpacked); break;
            case 8: hipLaunchKernelGGL((pack_trellis_kernel<8, false>), grid, block, 0, 0, packed, unpacked); break;
            default: return -1;
        }
    }
    hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? 0 : (int) err;
}

} // extern "C"
