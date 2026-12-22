// The R4 and R5 paths receive identical packed bytes and protected channels.
// Compare every output bit, then independently unpack the codes on the CPU.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "hip/device.hip.hpp"

namespace {
using namespace gufo::models::muse_glimmer::rocm;
#define STRATA_MUSE_GFX1151_SPLIT 1
#include "split.hip.hpp"
#include "split_reference.hip.hpp"

void check(hipError_t code) {
  if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class T>
struct Device {
  T* p{};
  explicit Device(std::size_t n) {
    check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
  }
  explicit Device(const std::vector<T>& data) : Device(data.size()) {
    check(hipMemcpy(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  ~Device() { (void)hipFree(p); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};
struct Event {
  hipEvent_t ev{};
  Event() { check(hipEventCreate(&ev)); }
  ~Event() { (void)hipEventDestroy(ev); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};

using Bytes = std::vector<unsigned char>;
constexpr unsigned canary = 16;
constexpr unsigned words = 32 + 4 + 2;
constexpr unsigned fence = 0xA5A5A5A5u;
static_assert(sizeof(unsigned) == sizeof(float) && kLanes == 32 && kGroup == 256);

int nibble(const unsigned* p, int i) {
  const int bits = int((p[i / 8] >> (4 * (i % 8))) & 15u);
  return bits < 8 ? bits : bits - 16;
}

void exercise(unsigned rows, unsigned groups, unsigned pattern, bool timing) {
  const unsigned total = rows * groups;
  std::mt19937 rng(5437 + 31 * groups + pattern);
  Bytes channels(groups * 32), hot(groups * 256);
  for (unsigned g = 0; g < groups; ++g) {
    std::array<unsigned char, 256> indices{};
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), rng);
    for (unsigned i = 0; i < 32; ++i) {
      // Include first/last positions as well as unordered real-width gathers.
      const unsigned index = g == 0 ? i : g == 1 ? 255 - i : indices[i];
      channels[g * 32 + i] = index;
      hot[g * 256 + index] = 1;
    }
  }
  std::vector<uint2> input(total * 32);
  const auto value = [&](unsigned g, unsigned i) {
    // All byte values, extreme signed pairs, protected clipping,
    // small integer fits and half-integer rounding cases.
    switch (pattern) {
      case 0: return int(g % 256) - 128;
      case 1: return int((i + g) % 256) - 128;
      case 2: return ((i & 1) ? 1 : -1) * int(g % 128);
      case 3: return hot[(g % groups) * 256 + i] ? int(g % 256) - 128
                                                : int((g + i) % 16) - 8;
      case 4: return i == 127 ? ((g & 1) ? 16 : -16) : int((2 * i + 1) % 16) - 7;
      default: {
        const unsigned limit = 1 + (g / groups) % 31;
        if (hot[(g % groups) * 256 + i]) return int(rng() % 255) - 127;
        return int(rng() % (2 * limit + 1)) - int(limit);
      }
    }
  };
  for (unsigned g = 0; g < total; ++g) {
    for (unsigned i = 0; i < 256; ++i) {
      auto& pair = input[g * 32 + i / 8];
      auto& word = (i & 1) ? pair.y : pair.x;
      word |= (unsigned(value(g, i)) & 255u) << (8 * ((i / 2) % 4));
    }
  }
  Device<uint2> encoded(input);
  Device<unsigned char> map(channels), flags(hot);
  const std::size_t count = std::size_t{total} * words + 2 * canary;
  Device<unsigned> output(count);
  auto* low = output.p + canary;
  auto* high = reinterpret_cast<uint4*>(low + total * 32);
  auto* meta = reinterpret_cast<float2*>(low + total * 36);
  const auto launch = [&](bool original) {
    if (original)
      SplitChannels<<<(total + 7) / 8, 256>>>(encoded.p, low, high, meta, map.p,
                                             flags.p, total, groups);
    else
      EncodeChannels<<<(total + 3) / 4, 128>>>(encoded.p, low, high, meta, map.p,
                                              flags.p, total, groups);
    check(hipGetLastError());
  };
  const auto run = [&](bool original) {
    check(hipMemset(output.p, 0xA5, count * sizeof(unsigned)));
    // Poison the live words differently to catch a missed store in both paths.
    check(hipMemset(low, original ? 0x55 : 0xCC, total * words * sizeof(unsigned)));
    launch(original);
    std::vector<unsigned> got(count);
    check(hipMemcpy(got.data(), output.p, count * sizeof(unsigned),
                    hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < canary; ++i)
      require(got[i] == fence && got[count - 1 - i] == fence, "output guard");
    return got;
  };
  const auto reference = run(true), actual = run(false);
  require(reference == actual, "R4 and R5 activation encodings differ");
  const auto* base = actual.data() + canary;
  // Check every short input and sample across the large timing cases.
  const unsigned stride = rows >= 1000 ? 31 : 1;
  for (unsigned g = 0; g < total; g += stride) {
    const auto* metadata = base + total * 36 + g * 2;
    const auto scale = std::bit_cast<float>(metadata[0]);
    require(std::isfinite(scale) && std::abs(scale) >= 1.f, "step");
    int sum = 0;
    std::array<int, 256> upper{};
    for (unsigned j = 0; j < 32; ++j)
      upper[channels[(g % groups) * 32 + j]] =
          nibble(base + total * 32 + g * 4, j);
    for (unsigned i = 0; i < 256; ++i) {
      const auto pair = input[g * 32 + i / 8];
      const unsigned word = (i & 1) ? pair.y : pair.x;
      const int v = std::int8_t(word >> (8 * ((i / 2) % 4)));
      const bool kept = hot[(g % groups) * 256 + i];
      const int want = std::clamp(int(std::nearbyint(float(v) / scale)),
                                  kept ? -136 : -8, kept ? 119 : 7);
      const int got = nibble(base + g * 32, i) + 16 * upper[i];
      require(want == got, "decoded channel");
      sum += got;
    }
    require(std::bit_cast<unsigned>(float(sum) * scale) == metadata[1], "sum");
  }
  std::printf("matched %u %u %u %u\n", rows, groups, pattern, total * words);
  if (!timing) return;
  Event first, last;
  for (unsigned pair = 0; pair < 12; ++pair) {
    for (unsigned j = 0; j < 2; ++j) {
      const bool original = (pair + j) % 2 == 0;
      check(hipEventRecord(first.ev));
      for (int k = 0; k < 4; ++k) launch(original);
      check(hipEventRecord(last.ev));
      check(hipEventSynchronize(last.ev));
      float ms = 0;
      check(hipEventElapsedTime(&ms, first.ev, last.ev));
      std::printf("%s %u %u %u %.6f\n", original ? "r4" : "r5", rows, groups,
                  pair, ms / 4);
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--bench")) return 2;
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
  try {
    for (unsigned p = 0; p < 6; ++p) exercise(257, 3, p, false);
    for (unsigned groups : {16, 26, 78})
      for (unsigned rows : {128, 512, 1792, 2048})
        exercise(rows, groups, 5, argc == 2 && rows == 2048);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
