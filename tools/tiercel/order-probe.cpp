// Verify the loaded Flash-Next T2 adapter, including its folded scales, on the GPU.
// Read legacy and corrected factors independently. Walk the destination by
// (replica, key) so the expected value doesn't depend on the loader's index code.
#include "strata/kernels/loop_adapter.hpp"

#include <hip/hip_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace k = strata::kernels;
using Target = k::LoopTarget;
using Bits = std::vector<uint32_t>;
using Pair = std::tuple<int, int, Target>;
struct Factors {
    int rank, in, out;
    Bits a, b;
};
using Snapshot = std::map<Pair, Factors>;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static Bits read_factor(const float* ptr, size_t count) {
    Bits bits(count);
    check(hipMemcpy(bits.data(), ptr, count * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "factor read");
    return bits;
}

static Snapshot snapshot(const char* path, const char* mode, uint64_t expected) {
    const char* key = "STRATA_LOOP_VHEAD_ORDER";
    check((mode ? setenv(key, mode, 1) : unsetenv(key)) == 0, "cannot set head order");
    std::string desc, err;
    if (!k::loop_adapter_load(path, 2, 0.0f, 48, 2560, 4, desc, err)) throw std::runtime_error(err);
    const auto& adapter = k::loop_adapter();
    check(adapter.loaded() && !adapter.dual_coda && adapter.weights_fingerprint == expected, "adapter identity");
    Snapshot result;
    for (int pass = 0; pass < 2; ++pass) {
        for (int layer = 0; layer < 48; ++layer) {
            for (int t = 0; t < int(Target::kCount); ++t) {
                const auto* p = adapter.lora(pass, layer, Target(t));
                if (!p) continue;
                result.emplace(Pair{pass, layer, Target(t)},
                               Factors{p->rank, p->in_dim, p->out_dim,
                                       read_factor(p->a, size_t(p->rank) * p->in_dim),
                                       read_factor(p->b_eff, size_t(p->rank) * p->out_dim)});
            }
        }
    }
    check(result.size() == 210 && adapter.total_lora_hooks == 210, "hook coverage");
    k::loop_adapter_free();
    check(!k::loop_adapter().loaded(), "adapter still active after free");
    return result;
}

static void compare(const Snapshot& original, const Snapshot& now) {
    size_t changed = 0, values = 0;
    for (const auto& [key, ref] : original) {
        const auto& got = now.at(key);
        const auto target = std::get<2>(key);
        check(got.rank == ref.rank && got.in == ref.in && got.out == ref.out, "rank or dimensions");
        const bool output = target == Target::kGdnOut;
        const bool gate = target == Target::kGdnA || target == Target::kGdnB;
        const bool qkv = target == Target::kGdnQkv;
        values += ref.a.size() + ref.b.size();
        if (!output && !gate && !qkv && target != Target::kGdnZ) {
            check(got.a == ref.a && got.b == ref.b, "unrelated pair changed");
            continue;
        }
        check(got.a != ref.a || got.b != ref.b, "GDN pair kept legacy order");
        ++changed;
        const int offset = qkv ? 4096 : 0, width = gate ? 1 : 128;
        check((output ? ref.in : ref.out) == offset + 48 * width, "value dimensions");
        check(output ? ref.b == got.b : ref.a == got.a, "other factor changed");
        for (int r = 0; r < ref.rank; ++r) {
            for (int i = 0; i < offset; ++i)
                check(ref.b[i * ref.rank + r] == got.b[i * ref.rank + r], "Q/K changed");
            for (int h = 0; h < 48; ++h) {
                const int src = (h % 16) * 3 + h / 16;
                for (int j = 0; j < width; ++j) {
                    const int a = offset + src * width + j, b = offset + h * width + j;
                    if (output)
                        check(ref.a[r * ref.in + a] == got.a[r * ref.in + b], "output input columns");
                    else
                        check(ref.b[a * ref.rank + r] == got.b[b * ref.rank + r], "value output rows");
                }
            }
        }
    }
    check(values == 17918976 && changed == 90, "incomplete T2 check");
    std::printf("T2 adapter: %zu values, %zu/210 pairs reordered, all bits as expected\n", values, changed);
}

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    check(setenv("STRATA_LOOP_VHEAD_ORDER", "tile", 1) == 0, "cannot set bad order");
    std::string desc, err;
    check(!k::loop_adapter_load(argv[1], 2, 0.0f, 48, 2560, 4, desc, err) &&
          err.find("STRATA_LOOP_VHEAD_ORDER") != std::string::npos && !k::loop_adapter().loaded(),
          "invalid order should fail closed");
    const auto legacy = snapshot(argv[1], "asis", 0x99fbc90ba0393e75ULL);
    for (const char* mode : {static_cast<const char*>(nullptr), "tiled"})
        compare(legacy, snapshot(argv[1], mode, 0x6b816b73b255246aULL));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "order probe failed: %s\n", e.what());
    return 1;
}
