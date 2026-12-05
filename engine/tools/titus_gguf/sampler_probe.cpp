// SPDX-License-Identifier: MIT
// Compare native draws to the same RNG applied to an independently filtered reference distribution.
#include "strata/kernels/sampler.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

static void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

struct Logits {
    float* device = nullptr;
    int size;
    explicit Logits(const char* path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        const auto bytes = static_cast<std::streamoff>(in.tellg());
        if (bytes <= 0 || bytes % sizeof(float)) throw std::runtime_error("invalid float32 logits file");
        size = static_cast<int>(bytes / sizeof(float));
        std::vector<float> host(size);
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(host.data()), bytes)) throw std::runtime_error("short logits file");
        check(hipMalloc(reinterpret_cast<void**>(&device), bytes));
        check(hipMemcpy(device, host.data(), bytes, hipMemcpyHostToDevice));
    }
    ~Logits() { hipFree(device); }
};

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "usage: sampler-probe raw.f32 filtered.f32 temperature top_k top_p min_p\n");
        return 2;
    }
    Logits source(argv[1]), filtered(argv[2]);
    if (source.size != filtered.size) return 2;
    strata::kernels::SamplerParams actual, neutral;
    actual.temperature = std::stof(argv[3]);
    actual.top_k = neutral.top_k = std::stoi(argv[4]);
    actual.top_p = std::stof(argv[5]);
    actual.min_p = std::stof(argv[6]);
    neutral.top_p = 1.0f;
    int* pick;
    check(hipMalloc(reinterpret_cast<void**>(&pick), sizeof(int)));
    auto sample = [&](const Logits& row, strata::kernels::SamplerParams p) {
        strata::kernels::sample_tokens(row.device, 1, row.size, nullptr, 0, p, pick, nullptr);
        int token;
        check(hipMemcpy(&token, pick, sizeof(token), hipMemcpyDeviceToHost));
        return token;
    };
    int errors = 0, changed = 0;
    for (unsigned seed = 1; seed <= 128; ++seed) {
        actual.seed = neutral.seed = seed;
        actual.temperature_first = true;
        const int expected = sample(filtered, neutral);
        errors += sample(source, actual) != expected;
        actual.temperature_first = false;
        changed += sample(source, actual) != expected;
    }
    hipFree(pick);
    std::printf("reference_mismatch=%d/128 legacy_difference=%d/128\n", errors, changed);
    return errors != 0;
}
