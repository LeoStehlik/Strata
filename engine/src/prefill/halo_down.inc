// Included inside strata::prefill by gemm.cu for the gfx1151 Qwen4 build.
// HC down projects 8192 BF16 features to 256 FP32 values. For the tested
// shapes, rocBLAS 5.5.0.cd957402 starts the reduction 128 elements
// later for each 64 output columns, wrapping at K. A K=0 start for every
// column or a reduction over WMMA partials changes the answer.
namespace {
using DownX = uint32_t __attribute__((ext_vector_type(4), may_alias));
using DownW = uint32_t __attribute__((ext_vector_type(2), may_alias));
using Down4 = float __attribute__((ext_vector_type(4), may_alias));

__global__ void __launch_bounds__(256) halo_down_tile(const uint16_t* __restrict__ x,
                                                      const uint16_t* __restrict__ w, float* __restrict__ y, int rows) {
    constexpr int k = 8192, ld = k + 64, cols = 256;
    const int tid = threadIdx.x;
    // Two neighbouring blocks reuse one weight stripe. A group of eight
    // blocks consumes the same 256 input rows across all four stripes.
    const int row = (blockIdx.x % 2 + 2 * blockIdx.y) * 128;
    const int stripe = blockIdx.x / 2, col = stripe * 64;
    const int xi = tid % 128, wi = tid % 64;
    const int xo = tid / 128 * 8, wo = tid / 64 * 4;
    // All lanes must reach the barriers even in the final partial tile.
    x += min(row + xi, rows - 1) * ld + xo;
    w += (col + wi) * k + wo;
    __shared__ __align__(16) float sx[16][128];
    __shared__ __align__(16) float sw[16][64];

    // 256 lanes share a 128 x 64 tile. Each lane owns two groups of
    // four rows, four adjacent columns and one accumulator per result.
    const int m = tid / 16 * 4, n = tid % 16 * 4;
    const int start = stripe * 128;
    auto rx = *reinterpret_cast<const DownX*>(x + start);
    auto rw = *reinterpret_cast<const DownW*>(w + start);
    float sum[8][4] = {};
    for (int it = 0; it < k; it += 16) {
        if (it) __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sx[xo + 2 * j][xi] = __uint_as_float(rx[j] << 16);
            sx[xo + 2 * j + 1][xi] = __uint_as_float(rx[j] & 0xffff0000u);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            sw[wo + 2 * j][wi] = __uint_as_float(rw[j] << 16);
            sw[wo + 2 * j + 1][wi] = __uint_as_float(rw[j] & 0xffff0000u);
        }
        __syncthreads();
        // The last prefetch wraps to the initial, valid block. Keeping the
        // loop branch-free here avoids an extra dependency on the loads.
        const int next = (it + 16 + start) & (k - 1);
        rx = *reinterpret_cast<const DownX*>(x + next);
        rw = *reinterpret_cast<const DownW*>(w + next);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const auto b = *reinterpret_cast<const Down4*>(&sw[p][n]);
#pragma unroll
            for (int group = 0; group < 2; ++group) {
                const auto a = *reinterpret_cast<const Down4*>(&sx[p][m + group * 64]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        auto& v = sum[group * 4 + i][j];
                        v = __fmaf_rn(a[i], b[j], v);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = row + m + i % 4 + (i / 4) * 64;
        if (r < rows)
            *reinterpret_cast<Down4*>(y + r * cols + col + n) = Down4{sum[i][0], sum[i][1], sum[i][2], sum[i][3]};
    }
}
}  // namespace

int Gemm::halo_down_mode() {
    static const int mode = halo_projection_mode(std::getenv("STRATA_HALO_Q4_DOWN_EXACT"), "HC down");
    return mode;
}

Gemm::Projection Gemm::halo_down(const uint16_t* x, int64_t ld, const uint16_t* w, float* y,
                                 int64_t t, int64_t n, int64_t k, std::string& err) {
    const int mode = halo_down_mode();
    // The full chunk, a 4K read with seven tail tokens held back, and a
    // 1K chunk each need their own check. Other T may use a different order.
    const int shape = t == 4096 ? 1 : t == 4089 ? 2 : t == 1024 ? 4 : 0;
    if (!mode || !shape || down_check_ < 0 || f16_io_ || !x || !w || !y || ld != 8256 ||
        n != 256 || k != 8192 || ((uintptr_t(x) | uintptr_t(w) | uintptr_t(y)) & 15u))
        return Projection::skip;
    auto stream = static_cast<hipStream_t>(stream_);
    const bool check = mode == 2 || !(down_check_ & shape);
    const size_t count = size_t(t) * 256;
    std::vector<float> want;
    if (check) {
        hipStreamCaptureStatus capture{};
        if (const auto rc = hipStreamIsCapturing(stream, &capture); rc != hipSuccess) {
            err = std::string("prefill: HIP capture query for HC down: ") + hipGetErrorString(rc);
            return Projection::error;
        }
        if (capture != hipStreamCaptureStatusNone) return Projection::skip;
#if defined(STRATA_HIPBLASLT_AVAILABLE)
        if (hipblaslt_solution_for(hipblaslt_state_, hipblaslt::InputType::bf16, t, n, k, n, 0.0f) >= 0)
            return Projection::skip;
#endif
        // Check the library on the actual inputs. Use Y twice to avoid
        // reserving another device buffer for the lifetime of the worker.
        want.resize(count);
        bf16(x, w, y, t, n, k, n, 0.0f, ld);
        auto rc = hipMemcpyAsync(want.data(), y, count * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (rc == hipSuccess) rc = hipStreamSynchronize(stream);
        if (rc != hipSuccess) {
            err = std::string("prefill: HIP reference for HC down: ") + hipGetErrorString(rc);
            return Projection::error;
        }
    }
    halo_down_tile<<<dim3(8, (int(t) + 255) / 256), 256, 0, stream>>>(x, w, y, int(t));
    if (const auto rc = hipGetLastError(); rc != hipSuccess) {
        err = std::string("prefill: HIP launch for HC down: ") + hipGetErrorString(rc);
        return Projection::error;
    }
    if (check) {
        std::vector<float> got(count);
        auto rc = hipMemcpyAsync(got.data(), y, count * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (rc == hipSuccess) rc = hipStreamSynchronize(stream);
        if (rc != hipSuccess) {
            err = std::string("prefill: HIP check for HC down: ") + hipGetErrorString(rc);
            return Projection::error;
        }
        size_t diff = 0;
        for (size_t i = 0; i < count; ++i) diff += std::memcmp(&got[i], &want[i], sizeof(float)) != 0;
        std::fprintf(stderr, "strata halo_down_check T=%d ld=8256 mode=%d differing_values=%zu/%zu%s\n",
                     int(t), mode, diff, count, diff ? " DISABLED, using the library" : "");
        down_check_ = diff ? -1 : (down_check_ | shape);
        if (diff) return Projection::skip;  // Caller must overwrite Y using the normal path.
    }
    return Projection::ready;
}
