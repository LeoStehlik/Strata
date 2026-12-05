// SPDX-License-Identifier: MIT
// Ported from aiordanescu/Strata 34c1dd2, engine/src/q4lite/q4_loop.cu.
namespace titus {
template <bool Bf16>
__device__ __forceinline__ float activation_value(float value) {
    return Bf16 ? f32_from_bf16(bf16_from_f32(value)) : value;
}
__device__ __forceinline__ float block_sum(float v, float* sm) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float t = lane < (blockDim.x >> 5) ? sm[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
    t = __shfl_sync(0xffffffffu, t, 0);
    __syncthreads();
    return t;
}

constexpr int kTok = 8;   // rows per block: every weight row is read once per 8 tokens

// tmp[t, r] = sum_k x[t, k] * A[r, k] (+ sum_k x2[t, k] * A[r, in + k] when x2: the entry's [ns | na] input)     grid (rank, ceil(N / kTok))
__global__ void k_proj_a_tile(const float* __restrict__ x, const float* __restrict__ x2, const float* __restrict__ a, int a_ld, float* __restrict__ tmp, int in, int rank, int N) {
    __shared__ float sm[8];
    const int r = blockIdx.x, t0 = blockIdx.y * kTok, nt = min(kTok, N - t0);
    const float* ar = a + static_cast<size_t>(r) * a_ld;
    float acc[kTok];
#pragma unroll
    for (int i = 0; i < kTok; ++i) acc[i] = 0.0f;
    for (int k = threadIdx.x; k < in; k += blockDim.x) {
        const float av = ar[k], av2 = x2 ? ar[in + k] : 0.0f;
#pragma unroll
        for (int i = 0; i < kTok; ++i)
            if (i < nt) {
                const size_t o = static_cast<size_t>(t0 + i) * in + k;
                acc[i] += x[o] * av + (x2 ? x2[o] * av2 : 0.0f);
            }
    }
#pragma unroll
    for (int i = 0; i < kTok; ++i) {
        const float v = block_sum(acc[i], sm);   // uniform control flow: every thread calls it
        if (threadIdx.x == 0 && i < nt) tmp[static_cast<size_t>(t0 + i) * rank + r] = v;
    }
}

// d[t, j] = sum_r tmp[t, r] * B[j, r]     grid (ceil(out / 256), ceil(N / kTok))
__global__ void k_proj_b_tile(const float* __restrict__ tmp, const float* __restrict__ b, float* __restrict__ d, int out, int rank, int N) {
    __shared__ float st[kTok * kMaxRank];
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t0 = blockIdx.y * kTok, nt = min(kTok, N - t0);
    for (int i = threadIdx.x; i < nt * rank; i += blockDim.x) st[i] = tmp[static_cast<size_t>(t0) * rank + i];
    __syncthreads();
    if (j >= out) return;
    const float* br = b + static_cast<size_t>(j) * rank;
    float acc[kTok];
#pragma unroll
    for (int i = 0; i < kTok; ++i) acc[i] = 0.0f;
    for (int r = 0; r < rank; ++r) {
        const float bv = br[r];
#pragma unroll
        for (int i = 0; i < kTok; ++i) acc[i] += st[i * rank + r] * bv;
    }
    for (int i = 0; i < nt; ++i) d[static_cast<size_t>(t0 + i) * out + j] = acc[i];
}

// one block per (stream, token):  ENTRY: out = b + g1 * (ns * sh - b) + g2 * d * ds;  MIXER: out = b + g1 * b + g2 * d * ds
//   b = the anchor (entry) or h (mixer); Titus's vLLM HC entry scales its learned norm by rms(b).
// `out` may alias `base` (each thread rewrites only what it read).     grid (hc, N)
template <bool ENTRY, bool Bf16>
__global__ void k_stream_combine(const float* base, const float* __restrict__ ns, const float* __restrict__ d, const float* __restrict__ g1, const float* __restrict__ g2,
                                 float* out, int D, int hc, float eps) {
    __shared__ float sm[8];
    const int c = blockIdx.x;
    const size_t off = (static_cast<size_t>(blockIdx.y) * hc + c) * D;
    float sb = 0.0f, sd = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float bv = activation_value<Bf16>(base[off + i]), dv = d[off + i];
        sb += bv * bv;
        sd += dv * dv;
    }
    sb = block_sum(sb, sm);
    sd = block_sum(sd, sm);
    const float rb = sqrtf(sb / static_cast<float>(D) + eps);
    const float ds = rb / sqrtf(sd / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const size_t idx = off + i;
        const int j = c * D + i;
        const float bv = activation_value<Bf16>(base[idx]);
        // Match the explicit FP32 intermediates in the serving plugin before returning to the input dtype.
        const float delta = d[idx];
        const float matched = __fmul_rn(delta, ds);
        const float effective = __fadd_rn(delta, __fsub_rn(matched, delta));
        const float state = ENTRY ? __fsub_rn(__fmul_rn(ns[idx], rb), bv) : bv;
        const float out_state = __fadd_rn(bv, __fmul_rn(g1[j], state));
        const float result = __fadd_rn(out_state, __fmul_rn(g2[j], effective));
        out[idx] = activation_value<Bf16>(result);
    }
}
}  // namespace titus
