#include "strata/kernels/loop_adapter.hpp"
#include <hip/hip_runtime_api.h>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace k = strata::kernels;
static void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
int main(int argc, char **argv) {
    if (argc != 3 || k::loop_adapter().loaded()) return 1;
    std::ofstream out(argv[2], std::ios::binary);
    for (int passes : {2,3}) {
        std::string desc, err;
        if (!k::loop_adapter_load(argv[1], passes, 0.0f, 48, 2560, 4, desc, err))
            throw std::runtime_error(err);
        auto &a = k::loop_adapter();
        std::printf("%s fingerprint=%016llx\n", desc.c_str(), (unsigned long long)a.weights_fingerprint);
        if (!a.loaded() || a.core_start!=16 || a.core_end!=32 || a.coda_lora_layers!=8 ||
            a.num_passes!=passes || a.total_lora_hooks<=0 || !a.weights_fingerprint) return 2;
        for (int rows : {1,16}) {
            unsigned int hooks = 0;
            for (int pass = 0; pass < passes; ++pass) {
                for (int layer = 0; layer < a.n_layers; ++layer) {
                    for (int target = 0; target < 13; ++target) {
                        auto kind = static_cast<k::LoopTarget>(target);
                        const auto* hook = a.lora(pass, layer, kind);
                        if (!hook) continue;
                        ++hooks;
                        std::vector<float> input(size_t(hook->in_dim) * rows);
                        std::vector<float> output(size_t(hook->out_dim) * rows);
                        for (size_t i = 0; i < input.size(); ++i)
                            input[i] = float(int((i + target) % 97) - 48) / 33;
                        size_t in_bytes = input.size() * sizeof(float);
                        size_t out_bytes = output.size() * sizeof(float);
                        float *x = nullptr, *y = nullptr;
                        check(hipMalloc((void**)&x, in_bytes));
                        check(hipMalloc((void**)&y, out_bytes));
                        check(hipMemcpy(x, input.data(), in_bytes, hipMemcpyHostToDevice));
                        check(hipMemset(y, 0, out_bytes));
                        k::loop_lora_add(x, hook->in_dim, y, hook->out_dim, pass, layer, kind, rows, nullptr);
                        check(hipGetLastError());
                        check(hipMemcpy(output.data(), y, out_bytes, hipMemcpyDeviceToHost));
                        for (float v : output) if (!std::isfinite(v)) return 3;
                        out.write(reinterpret_cast<const char*>(output.data()),out_bytes);
                        check(hipFree(x));
                        check(hipFree(y));
                    }
                }
            }
            std::printf("T=%d rows=%d hooks executed=%u\n", passes, rows, hooks);
            if (hooks != static_cast<unsigned>(a.total_lora_hooks)) return 4;
        }
        k::loop_adapter_free();
        if(k::loop_adapter().loaded()) return 5;
    }
    return out.good()?0:6;
}
