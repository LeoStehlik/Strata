// SPDX-License-Identifier: MIT
// Emits the actual GGUF engine's HIP entry/mixer outputs in the order used by reference.py.
#include "strata/kernels/loop_adapter.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace k = strata::kernels;

static void check(hipError_t result) {
    if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

struct DeviceBuffer {
    float* data = nullptr;
    explicit DeviceBuffer(size_t bytes) { check(hipMalloc(reinterpret_cast<void**>(&data), bytes)); }
    ~DeviceBuffer() { (void)hipFree(data); }
};

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int passes : {2, 3}) {
        std::string info, err;
        if (!k::loop_adapter_load(argv[1], passes, 0, 40, 2048, 4, info, err))
            throw std::runtime_error(err);
        const auto& adapter = k::loop_adapter();
        if (!adapter.titus_rms || adapter.total_lora_hooks != 0) return 1;
        for (int rows : {1, 2, 17, 257}) {
            const size_t count = rows * adapter.hc_dim, bytes = count * sizeof(float);
            std::vector<float> data(count);
            DeviceBuffer base(bytes), prev(bytes), result(bytes);
            for (size_t i = 0; i < count; ++i) data[i] = (int(i % 193) - 96) * 0.0125f;
            check(hipMemcpy(base.data, data.data(), bytes, hipMemcpyHostToDevice));
            for (size_t i = 0; i < count; ++i) data[i] = (int(i % 241) - 120) * 0.009f;
            // A quiet stream exposes an accidental second normalization at the workspace entry.
            if (rows == 2) {
                for (size_t i = 0; i < count; ++i)
                    if ((i / adapter.n_embd) % adapter.hc == 0) data[i] *= 0.0001f;
            }
            check(hipMemcpy(prev.data, data.data(), bytes, hipMemcpyHostToDevice));
            for (int pass = 0; pass < passes - 1; ++pass) {
                for (int step : {-1, 0, 3, 7, 11, 15}) {
                    if (step < 0)
                        k::loop_workspace_entry(base.data, prev.data, result.data, pass, rows, nullptr);
                    else
                        k::loop_cross_pass_mixer(base.data, prev.data, result.data, pass, step, rows, nullptr);
                    check(hipGetLastError());
                    check(hipMemcpy(data.data(), result.data, bytes, hipMemcpyDeviceToHost));
                    out.write(reinterpret_cast<const char*>(data.data()), bytes);
                }
            }
        }
        k::loop_adapter_free();
    }
}
