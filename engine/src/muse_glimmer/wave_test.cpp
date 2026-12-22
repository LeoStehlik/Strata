// Compare the compiled gfx1151 attention kernel against a pre-wave or pre-staging kernel
// on the same buffers before rounding the output to the next layer's inputs.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "hip/layers.hpp"
#include "hip/packed_gemv.hpp"

namespace gufo::models::muse_glimmer::rocm {
void ReferenceAttention(const AttentionArgs&, hipStream_t);
}

namespace {
using namespace gufo::models::muse_glimmer::rocm;

void check(hipError_t err) {
  if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}
template <typename T>
struct Device {
  T* p{};
  explicit Device(std::size_t n) {
    check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { (void)hipFree(p); }
  void write(std::vector<T> data) {
    check(hipMemcpy(p, data.data(), data.size() * sizeof(T),
                    hipMemcpyHostToDevice));
  }
  auto read(std::size_t n) const {
    std::vector<T> data(n);
    check(hipMemcpy(data.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return data;
  }
};
struct Event {
  hipEvent_t ev{};
  Event() { check(hipEventCreate(&ev)); }
  ~Event() { (void)hipEventDestroy(ev); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};
struct Case {
  unsigned rows, first, window, tiles;
#if defined(STRATA_MUSE_CHECK_STAGE)
  // 0 uses the normal workspace. 1 provides exactly enough. 2 withdraws
  // a single float to force the original packed implementation.
  unsigned budget = 0;
#endif
};
constexpr unsigned heads = 2, max_rows = 2048, depth = 262144;
constexpr KeySegments segment{256, 256, 0};
constexpr std::size_t width = heads * kShare * kHeadDim;

void bench(const AttentionArgs& a) {
  Event start, stop;
  constexpr int pairs = 10;
  for (int n = 0; n < pairs; ++n) {
    for (int j = 0; j < 2; ++j) {
      bool ref = (n + j) % 2 == 0;
      check(hipEventRecord(start.ev, nullptr));
      (ref ? ReferenceAttention : Attention)(a, nullptr);
      check(hipEventRecord(stop.ev, nullptr));
      check(hipEventSynchronize(stop.ev));
      float ms = 0;
      check(hipEventElapsedTime(&ms, start.ev, stop.ev));
      std::printf("%s %u %u %u %u %d %.6f\n", ref ? "ref" : "wave", a.first_position,
                  a.window, a.rows, unsigned(a.cache.packed), n, ms);
    }
  }
}

int run(bool timing) {
  constexpr std::size_t size = depth * heads * kHeadDim;
  constexpr unsigned full = depth / kKeyTile;
  Device<std::uint16_t> q(max_rows * width), k(size), v(size);
  Device<float> gate(max_rows * width), out(max_rows * width);
  const auto partials = AttentionPartialFloats(heads, depth, segment);
  Device<float> scratch(partials + 16);
  std::mt19937 rng(375);
  auto sample = [&](float mag) {
    return (static_cast<int>(rng() % 65535) - 32767) * mag / 32767;
  };
  auto half = [&](std::size_t count, float mag) {
    std::vector<std::uint16_t> data(count);
    for (auto& d : data)
      d = std::bit_cast<std::uint16_t>(static_cast<_Float16>(sample(mag)));
    return data;
  };
  auto g = std::vector<float>(max_rows * width);
  for (auto& d : g) d = sample(2.4f);
  gate.write(std::move(g));
  std::size_t total = 0;
  unsigned cases = 0;
  // The FP16 test data also supplies arbitrary 4-bit patterns. Give
  // every 32-value group its own finite packed scale and offset.
  Device<std::uint32_t> km(size / kKvGroup), vm(size / kKvGroup);
  auto meta = [&](float scale) {
    std::vector<std::uint32_t> words(size / kKvGroup);
    for (auto &w : words) {
      auto bits = [](float x) { return std::bit_cast<std::uint16_t>(static_cast<_Float16>(x)); };
      w = bits(scale + sample(scale * .25f)) |
          (std::uint32_t{bits(-8.0f + sample(.5f))} << 16);
    }
    return words;
  };
  km.write(meta(.03f));
  vm.write(meta(.3f));
  auto compare = [&](Case c, bool packed = false) {
    const std::size_t n = c.rows * width;
    AttentionArgs a{q.p,    gate.p,    {k.p, v.p, c.tiles},
                    out.p,  scratch.p, c.rows,
                    heads,  c.first,   c.window,
                    c.window ? kSlidingSegments : kGlobalSegments};
    if (packed) {
      a.cache.packed = true;
      a.cache.k_meta = km.p;
      a.cache.v_meta = vm.p;
    }
#if defined(STRATA_MUSE_CHECK_STAGE)
    constexpr auto marker = 0xCCCCCCCCu;
    const auto tiles = (c.first + c.rows + kKeyTile - 1) / kKeyTile;
    const auto need = std::size_t{tiles} * kKeyTile * kHeadDim * heads;
    a.partial_floats = c.budget == 0 ? partials : need - (c.budget == 2);
    const bool stage = packed && !c.window && c.rows >= 1024 &&
                       tiles <= c.tiles && c.budget != 2;
    if (StagedKvTiles(a) != (stage ? tiles : 0u))
      throw std::runtime_error("incorrect KV staging eligibility");
#endif
    check(hipMemset(out.p, 0xCE, n * sizeof(float)));
    // A missing write must not inherit the other kernel's partial results.
    check(hipMemset(scratch.p, 0xFF, partials * sizeof(float)));
    ReferenceAttention(a, nullptr);
    auto want = out.read(n);
    check(hipMemset(out.p, 0x55, n * sizeof(float)));
    check(hipMemset(scratch.p, 0xCC, (partials + 16) * sizeof(float)));
    Attention(a, nullptr);
    auto got = out.read(n);
#if defined(STRATA_MUSE_CHECK_STAGE)
    if (packed && c.rows > kMaxGemvRows) {
      // Check both the actual dispatch and the first words beyond its
      // write range. The packed fallback must leave scratch untouched.
      const auto untouched = [&](std::size_t offset) {
        std::array<unsigned, 16> words;
        check(hipMemcpy(words.data(), scratch.p + offset, sizeof(words),
                        hipMemcpyDeviceToHost));
        return std::all_of(words.begin(), words.end(),
                           [](unsigned x) { return x == marker; });
      };
      if (untouched(0) == stage || !untouched(stage ? need : a.partial_floats))
        throw std::runtime_error("unexpected staging write extent");
    }
#endif
    for (std::size_t j = 0; j < n; ++j) {
      if (!std::isfinite(want[j]) ||
          std::memcmp(&got[j], &want[j], sizeof(float))) {
        std::fprintf(
            stderr, "first=%u rows=%u window=%u item=%zu expected=%a got=%a\n",
            c.first, c.rows, c.window, j, double(want[j]), double(got[j]));
        throw std::runtime_error("attention mismatch");
      }
    }
    ++cases;
    total += n;
    if (timing && ((c.rows == max_rows && (c.first <= 65536 || packed)) ||
                   (packed && (c.rows == 1 || c.rows == 8 || c.rows == 16) &&
                    (c.first == 96682 || c.first == 65520)))) bench(a);
  };
  k.write(half(size, .24f));
  v.write(half(size, 2.4f));
  q.write(half(max_rows * width, 1.8f));
  for (const auto& c :
       std::array{Case{1, 15, 0, full}, Case{kMaxGemvRows, 512, 0, full},
                  Case{kMaxGemvRows + 1, 0, 0, full}, Case{31, 15, 0, full},
                  Case{33, 16, 0, full}, Case{63, 2031, 60, 8},
                  Case{17, 255, 1, 3}, Case{129, 4095, 1023, 74},
                  Case{257, 2331, 2048, 146}, Case{127, depth - 127, 0, full},
                  Case{max_rows, 0, 2048, 274}, Case{max_rows, 6144, 2048, 274},
                  Case{max_rows, 6144, 0, full}, Case{max_rows, 32768, 0, full},
                  Case{max_rows, depth - max_rows, 0, full}})
    compare(c);
#if defined(STRATA_MUSE_CHECK_STAGE)
  // Exercise an exact fit, one word short, an unaligned final key,
  // a ring crossing and a short window. Use the same packed codes.
  {
    AttentionArgs a{};
    a.rows = 2048;
    a.kv_heads = heads;
    a.cache = {k.p, v.p, full, km.p, vm.p, true};
    a.partials = scratch.p;
    a.partial_floats = partials;
    if (StagedKvTiles(a) != 128) throw std::runtime_error("staging disabled");
    const auto reject = [&](auto change) {
      auto x = a;
      change(x);
      if (StagedKvTiles(x)) throw std::runtime_error("invalid KV scratch accepted");
    };
    reject([](auto& x) { x.partials = nullptr; });
    reject([](auto& x) { ++x.partials; });
    reject([](auto& x) { x.partial_floats = 0; });
    reject([](auto& x) { x.cache.k_meta = nullptr; });
    reject([](auto& x) { x.cache.v_meta = nullptr; });
    reject([](auto& x) { x.kv_heads = 1; });
    reject([](auto& x) { x.rows = 2049; });
    reject([](auto& x) { x.first_position = depth - x.rows + 1; });
    reject([](auto& x) { x.first_position = UINT32_MAX; });
  }
  for (const auto& c : std::array{
           Case{1025, 37, 0, full, 1}, Case{1025, 37, 0, full, 2},
           Case{1024, 1501, 0, 100}, Case{1024, 1501, 512, full},
           Case{1023, 0, 0, full}, Case{1024, 0, 0, full},
           Case{1025, 37, 0, full}, Case{1792, 0, 0, full},
           Case{2048, 6144, 0, full}, Case{2048, 63488, 0, full},
           Case{2048, 96682 - 2048, 0, full}, Case{2048, 131072 - 2048, 0, full},
           Case{2048, depth - 2048, 0, full}})
    compare(c, true);
#endif
  // Decode and speculative verification. Include empty partials, wrapped
  // rings and both sides of the short-batch dispatch threshold.
  for (unsigned rows = 1; rows <= 16; ++rows) {
    for (unsigned start : {0u, 253u, 2047u, 32511u, 32512u, 65520u}) {
      compare({rows, start, 0, full});
      compare({rows, start, 2048, 274});
    }
    for (unsigned start : {0u, 254u, 8189u, 8447u, 16126u, 16127u, 16128u,
                           16383u, 32512u, 65520u, 96682u, 131056u, depth - 16u})
      compare({rows, start, 0, full}, true);
    compare({rows, 255, 1, 3});
  }
  for (unsigned rows : {17u, 33u, 257u, max_rows})
    for (unsigned start : {0u, 15u, 4095u, 32768u, 65536u})
      compare({rows, start, 0, full}, true);
  // Tied scores force unit decay, with both signs of zero in the values.
  q.write(std::vector<std::uint16_t>(63 * width, 0));
#if defined(STRATA_MUSE_CHECK_STAGE)
  compare({1024, 15, 0, full}, true);
#endif
  std::vector<std::uint16_t> zeros(8 * kKeyTile * heads * kHeadDim, 0);
  for (std::size_t i = 0; i < zeros.size(); i += 3) zeros[i] = 0x8000;
  v.write(std::move(zeros));
  compare({63, 2031, 60, 8});
  compare({15, 2031, 60, 8});
  v.write(half(8 * kKeyTile * heads * kHeadDim, 2.4f));
  compare({63, 2031, 60, 8});
  compare({15, 2031, 60, 8});
  // Test Gufo #5 on the GPU. Two implementations can agree on the
  // same bad value. A single position with zero gate must return V / 2.
  // The small non-zero span makes low / (span / 15) overflow binary16.
  Device<float> raw(heads * kHeadDim);
  std::vector<float> near(heads * kHeadDim);
  for (std::size_t i = 0; i < near.size(); ++i)
    near[i] = (i / kKvGroup % 2 ? -100.0f : 100.0f) + (i % kKvGroup) * 1e-4f;
  raw.write(near);
  q.write(std::vector<std::uint16_t>(width));
  gate.write(std::vector<float>(width));
  for (bool packed : {false, true}) {
    KvView kv{k.p, v.p, full, km.p, vm.p, packed};
    PrepareAttention({.q = nullptr, .k = raw.p, .v = raw.p, .q_out = nullptr,
                      .cache = kv, .rows = 1, .heads = 0, .kv_heads = heads,
                      .first_position = 0, .eps = 1e-6f, .qk_scale = 1.0f,
                      .q_gain = nullptr, .k_gain = nullptr, .turns = nullptr,
                      .int4_kv = true}, nullptr);
    check(hipMemset(out.p, 0xFF, width * sizeof(float)));
    Attention({q.p, gate.p, kv, out.p, scratch.p, 1, heads, 0, 0,
               kGlobalSegments}, nullptr);
    auto got = out.read(width);
    for (std::size_t j = 0; j < width; ++j) {
      const auto target = 0.5f * near[j % kHeadDim];
      if (!std::isfinite(got[j]) || std::abs(got[j] - target) > 0.05f)
        throw std::runtime_error("nearly constant KV group lost magnitude");
    }
  }
  std::fprintf(stderr,
               "%u paired cases, %zu attention values matched byte for byte\n",
               cases, total);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--bench"))
    return 2;
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || !count) return 77;
  try {
    return run(argc == 2);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
