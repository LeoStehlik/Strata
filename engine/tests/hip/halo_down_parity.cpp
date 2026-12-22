// No weights required. Check the real library call and an independent FP32
// reduction at the four stagger boundaries, including a captured replay.
#include <hip/hip_runtime.h>
#include "strata/prefill/gemm.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using strata::prefill::Gemm;
using Status = Gemm::Projection;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); return 1; } } while (0)
#define HIP(call) CHECK((call) == hipSuccess)

namespace {
constexpr int n = 256, k = 8192, ld = k + 64;

float widen(uint16_t v) {
    const uint32_t bits = uint32_t(v) << 16;
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

float dot(const uint16_t* x, const uint16_t* w, int column) {
    const int first = column / 64 * 128;
    float acc = 0;
    for (int j = 0; j < k; ++j) {
        const int i = (first + j) % k;
        acc = std::fma(widen(x[i]), widen(w[i]), acc);
    }
    return acc;
}

int check_shape(Gemm& g, hipStream_t stream, int t) {
    std::string err;
    uint16_t *x, *w;
    float* y;
    HIP(hipMalloc(&x, t * ld * sizeof(*x)));
    HIP(hipMalloc(&w, n * k * sizeof(*w)));
    HIP(hipMalloc(&y, (t * n + 4) * sizeof(*y)));
    auto invoke = [&]() { return g.halo_down(x, ld, w, y, t, n, k, err); };
    for (const int rows : {0, 64, 1023, 1025, 4088, 4090, 4095, 4097})
        CHECK(g.halo_down(x, ld, w, y, rows, n, k, err) == Status::skip);
    CHECK(g.halo_down(x, k, w, y, t, n, k, err) == Status::skip);
    CHECK(g.halo_down(x, ld, w, y, t, 4, k, err) == Status::skip);
    CHECK(g.halo_down(x, ld, w, y, t, n, 10240, err) == Status::skip);
    CHECK(g.halo_down(x + 1, ld, w, y, t, n, k, err) == Status::skip);
    CHECK(g.halo_down(x, ld, w + 1, y, t, n, k, err) == Status::skip);
    CHECK(g.halo_down(x, ld, w, y + 1, t, n, k, err) == Status::skip);
    CHECK(g.halo_down(nullptr, ld, w, y, t, n, k, err) == Status::skip);
    g.set_f16_io(true);
    CHECK(invoke() == Status::skip);
    g.set_f16_io(false);

    hipGraph_t graph = nullptr;
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    CHECK(invoke() == Status::skip);
    HIP(hipStreamEndCapture(stream, &graph));
    if (graph) HIP(hipGraphDestroy(graph));
    std::vector<uint16_t> hx(t * ld, 0x7fc0u), hw(n * k);
    std::vector<float> out(t * n + 4), ref(t * n);
    std::mt19937 rng(20261222);
    int samples = 0;
    for (int trial = 0; trial < 3; ++trial) {
        const int range = trial == 1 ? 36 : 5;
        auto draw = [&]() {
            const unsigned v = rng();
            return uint16_t((v & 0x807fu) | ((127 - range + (v >> 16) % (2 * range + 1)) << 7));
        };
        // Poison padding, including the first element beyond the last row.
        for (int row = 0; row < t; ++row) std::generate_n(hx.data() + row * ld, k, draw);
        std::generate(hw.begin(), hw.end(), draw);
        HIP(hipMemcpyAsync(x, hx.data(), hx.size() * sizeof(*x), hipMemcpyHostToDevice, stream));
        HIP(hipMemcpyAsync(w, hw.data(), hw.size() * sizeof(*w), hipMemcpyHostToDevice, stream));
        g.bf16(x, w, y, t, n, k, n, 0.0f, ld);
        HIP(hipMemcpyAsync(ref.data(), y, ref.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP(hipMemsetAsync(y, 0xff, out.size() * sizeof(float), stream));
        HIP(hipStreamSynchronize(stream));
        if (trial == 2) {
            graph = nullptr;
            HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            const auto status = invoke();
            HIP(hipStreamEndCapture(stream, &graph));
            if (Gemm::halo_down_mode() == 1) {
                CHECK(status == Status::ready && graph);
                hipGraphExec_t exec = nullptr;
                HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                HIP(hipGraphLaunch(exec, stream));
                HIP(hipStreamSynchronize(stream));
                HIP(hipGraphExecDestroy(exec));
            } else {
                CHECK(status == Status::skip);
                CHECK(invoke() == Status::ready);
            }
            if (graph) HIP(hipGraphDestroy(graph));
        } else {
            CHECK(invoke() == Status::ready);
        }
        HIP(hipMemcpyAsync(out.data(), y, out.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        CHECK(!std::memcmp(ref.data(), out.data(), ref.size() * sizeof(float)));
        for (int i = 0; i < 4; ++i) {
            uint32_t guard;
            std::memcpy(&guard, &out[t * n + i], sizeof guard);
            CHECK(guard == 0xffffffffu);
        }
        for (int row : {0, 63, 64, 127, 128, t - 1}) {
            for (int col : {0, 63, 64, 127, 128, 191, 192, 255}) {
                const float f = dot(hx.data() + row * ld, hw.data() + col * k, col);
                CHECK(std::isfinite(f) && !std::memcmp(&f, &out[row * n + col], sizeof f));
                ++samples;
            }
        }
    }
    HIP(hipFree(x)); HIP(hipFree(w)); HIP(hipFree(y));
    std::printf("PASS T=%d, 3 trials, %d FP32 outputs bitwise equal, %d CPU samples\n", t, 3 * t * n, samples);
    return 0;
}
int run(hipStream_t stream) {
    Gemm g;
    std::string err;
    CHECK(g.init(stream, 0, err));
    for (int rows : {4096, 4089, 1024}) CHECK(check_shape(g, stream, rows) == 0);
    return 0;
}
}  // namespace

int main() {
    if (!Gemm::halo_down_mode()) {
        std::puts("SKIP: requires gfx1151, matching rocBLAS and HC down exact or verify mode");
        return 77;
    }
    hipStream_t stream;
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    const int result = run(stream);
    HIP(hipStreamDestroy(stream));
    return result;
}
