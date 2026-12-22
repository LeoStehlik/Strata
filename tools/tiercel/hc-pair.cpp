// Time the Qwen4 HC pair using the same linked Gemm as the shipped worker.
// Input comes from hc-weights.py. Only the down projection changes in timed runs.
#include <hip/hip_runtime.h>
#include "strata/prefill/gemm.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using strata::prefill::Gemm;
constexpr int K = 8192, D = 256, I = 4, LD = K + 64;

static void fail(const char* message) {
    std::fprintf(stderr, "hc-pair: %s\n", message);
    std::exit(1);
}

static void check(hipError_t rc) {
    if (rc != hipSuccess) fail(hipGetErrorString(rc));
}

template <class T> struct Buffer {
    explicit Buffer(size_t size) : host(size) { check(hipMalloc(&device, size * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { check(hipFree(device)); }
    void upload() { check(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice)); }
    void read() {
        if (std::fread(host.data(), sizeof(T), host.size(), stdin) != host.size()) fail("short weight stream");
        upload();
    }
    void download() { check(hipMemcpy(host.data(), device, host.size() * sizeof(T), hipMemcpyDeviceToHost)); }
    std::vector<T> host;
    T* device = nullptr;
};

static size_t differences(const std::vector<float>& values, const std::vector<float>& reference) {
    size_t errors = 0;
    for (size_t i = 0; i < values.size(); ++i)
        errors += !std::isfinite(values[i]) || std::memcmp(&values[i], &reference[i], sizeof(float)) != 0;
    return errors;
}

static void run(int rows, bool timed, hipStream_t stream) {
    Gemm gemm;
    std::string err;
    if (!gemm.init(stream, 0, err)) fail(err.c_str());
    Buffer<uint16_t> x(rows * LD), w(D * K), wi(I * K);
    Buffer<float> y(rows * D), z(rows * I), scratch(rows * I);
    uint32_t seed = 4913 + rows;
    for (auto& value : x.host) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        value = ((seed & 1) << 15) | ((((seed >> 1) % 10) + 119) << 7) | ((seed >> 8) & 127);
    }
    x.upload();

    enum Path { library, injection, both };
    auto project = [&](Path path) {
        if (path == both) {
            if (gemm.halo_down(x.device, LD, w.device, y.device, rows, D, K, err) != Gemm::Projection::ready)
                fail(err.empty() ? "HC down unavailable" : err.c_str());
        } else {
            gemm.bf16(x.device, w.device, y.device, rows, D, K, 0, 0, LD);
        }
        if (path == library) {
            gemm.bf16(x.device, wi.device, z.device, rows, I, K, 0, 0, LD);
        } else if (gemm.halo_inject(x.device, LD, wi.device, z.device, scratch.device, rows, err)
                   != Gemm::Projection::ready) {
            fail(err.empty() ? "injection unavailable" : err.c_str());
        }
    };
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for (int pair = 0; pair < (timed ? 8 : 80); ++pair) {
        w.read();
        wi.read();
        std::vector<float> down, inject;
        for (auto path : {library, injection, both}) {
            check(hipMemsetAsync(y.device, 0xff, y.host.size() * sizeof(float), stream));
            check(hipMemsetAsync(z.device, 0xff, z.host.size() * sizeof(float), stream));
            project(path);
            check(hipStreamSynchronize(stream));
            y.download();
            z.download();
            if (path == library) {
                down = y.host;
                inject = z.host;
                continue;
            }
            const auto dy = differences(y.host, down), dz = differences(z.host, inject);
            std::printf("check %d %d %d %zu %zu\n", rows, pair, int(path), dy, dz);
            if (dy || dz) fail("projection disagrees with rocBLAS");
        }
        if (!timed) continue;
        for (int i = 0; i < 12; ++i) project(i % 2 ? both : injection);
        check(hipStreamSynchronize(stream));
        for (int trial = 0; trial < 10; ++trial) {
            for (int arm = 0; arm < 2; ++arm) {
                auto path = (arm + trial + pair) % 2 ? both : injection;
                check(hipEventRecord(start, stream));
                for (int i = 0; i < 5; ++i) project(path);
                check(hipEventRecord(stop, stream));
                check(hipEventSynchronize(stop));
                float ms = 0;
                check(hipEventElapsedTime(&ms, start, stop));
                std::printf("ms %d %d %d %d %.8g\n", rows, pair, trial, int(path), ms / 5.);
            }
        }
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
    if (std::fgetc(stdin) != EOF || std::ferror(stdin)) fail("unexpected weight stream length");
}

int main(int argc, char** argv) {
    if (argc != 3 || (std::strcmp(argv[2], "check") && std::strcmp(argv[2], "time")))
        fail("expected ROWS check|time");
    int rows = std::atoi(argv[1]);
    if (rows != 1024 && rows != 4089 && rows != 4096) fail("unsupported batch");
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    run(rows, !std::strcmp(argv[2], "time"), stream);
    check(hipStreamDestroy(stream));
}
