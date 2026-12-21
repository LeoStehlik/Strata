// Compare the compiled gfx1151 attention kernel with the original R2 kernel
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
};
constexpr unsigned heads = 2, max_rows = 2048, depth = 65536;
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
      std::printf("%s %u %u %u %.6f\n", ref ? "r2" : "wave", a.first_position,
                  a.window, n, ms);
    }
  }
}

int run(bool timing) {
  constexpr std::size_t size = depth * heads * kHeadDim;
  constexpr unsigned full = depth / kKeyTile;
  Device<std::uint16_t> q(max_rows * width), k(size), v(size);
  Device<float> gate(max_rows * width), out(max_rows * width);
  Device<float> scratch(AttentionPartialFloats(heads, depth, segment));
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
  auto compare = [&](Case c) {
    const std::size_t n = c.rows * width;
    AttentionArgs a{q.p,    gate.p,    {k.p, v.p, c.tiles},
                    out.p,  scratch.p, c.rows,
                    heads,  c.first,   c.window,
                    segment};
    check(hipMemset(out.p, 0xCE, n * sizeof(float)));
    ReferenceAttention(a, nullptr);
    auto want = out.read(n);
    check(hipMemset(out.p, 0x55, n * sizeof(float)));
    Attention(a, nullptr);
    auto got = out.read(n);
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
    if (timing && c.rows == max_rows) bench(a);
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
  // Tied scores force unit decay, with both signs of zero in the values.
  q.write(std::vector<std::uint16_t>(63 * width, 0));
  std::vector<std::uint16_t> zeros(8 * kKeyTile * heads * kHeadDim, 0);
  for (std::size_t i = 0; i < zeros.size(); i += 3) zeros[i] = 0x8000;
  v.write(std::move(zeros));
  compare({63, 2031, 60, 8});
  v.write(half(8 * kKeyTile * heads * kHeadDim, 2.4f));
  compare({63, 2031, 60, 8});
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
