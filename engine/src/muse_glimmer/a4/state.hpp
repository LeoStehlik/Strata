#pragma once

// A single synchronous operator bound to one target model in the lab process.
// The ordinary worker is compiled without this include or its dispatch path.
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#include "hip/device_model.hpp"

namespace gufo::models::muse_glimmer::rocm::split {
enum Site : unsigned { Qkv = 1, Output = 2, Gate = 4, Down = 8 };

inline unsigned profile(std::string_view name) {
  if (name == "all") return Qkv | Output | Gate | Down;
  if (name == "hybrid") return Output | Gate | Down;
  if (name == "ffn") return Gate | Down;
  if (name == "gate") return Gate;
  if (name == "control") return 0;
  throw std::invalid_argument("unknown experimental profile");
}

struct Bank {
  uint4* weights{};
  unsigned char* index{};
  unsigned char* selected{};
  int blocks{}, cols{};
  bool gated{}, ready{};
};

struct State;
inline thread_local State* current = nullptr;

// One 32-column residual for each 256 columns, plus disjoint temporary
// activation buffers reused in order on the single target prefill stream.
struct State {
  static constexpr int max_rows = 2048;
  static constexpr int max_cols = 19968;
  static constexpr int max_groups = max_cols / 256;
  std::unordered_map<const void*, Bank> banks;
  void* allocation = nullptr;
  uint4 *low = nullptr, *high = nullptr;
  float2* meta = nullptr;
  std::size_t bytes = 0;
  bool calibrating = true;
  bool enabled = false;

  State(const State&) = delete;
  State& operator=(const State&) = delete;
  explicit State(const DeviceModel& model, unsigned mask) {
    if (current)
      throw std::logic_error("only one split-activation worker per thread");
    if (model.layers.size() != 52 || mask > 15)
      throw std::invalid_argument("unsupported split-activation configuration");

    auto register_bank = [&](const DeviceMatrix& first, Site site,
                             unsigned rows, unsigned cols) {
      if (!(mask & site)) return;
      if (!first.codes || first.cols != cols || !rows || rows % 128 ||
          cols % 256 || cols > max_cols)
        throw std::logic_error("unexpected target projection");
      Bank b{};
      b.blocks = static_cast<int>(rows / 128);
      b.cols = static_cast<int>(cols);
      b.gated = site == Gate;
      if (!banks.emplace(first.codes, b).second)
        throw std::logic_error("duplicate projection");
    };
    // The last layer in the exact prefill path may project only K and V
    // for the discarded prefix. Keep that whole layer at native precision.
    for (std::size_t i = 0; i + 1 < model.layers.size(); ++i) {
      const auto& w = model.layers[i];
      register_bank(w.q, Qkv, 8704, 6656);
      register_bank(w.o, Output, 6656, 4096);
      register_bank(w.ffn_gate, Gate, 2 * 19968, 6656);
      register_bank(w.ffn_down, Down, 6656, 19968);
    }
    if (!banks.empty()) {
      // Both passes over the layout visit a frozen map in the same order.
      auto lay_out = [&](unsigned char* base) {
        std::size_t offset = 0;
        auto get = [&]<typename T>(T*& p, std::size_t n) {
          offset = (offset + 255) & ~std::size_t{255};
          if (base) p = reinterpret_cast<T*>(base + offset);
          offset += n * sizeof(T);
        };
        get(low, max_rows * max_cols / 32);
        get(high, max_rows * max_groups);
        get(meta, max_rows * max_groups);
        for (auto& [key, bank] : banks) {
          const std::size_t groups = bank.cols / 256;
          get(bank.weights, bank.blocks * groups * 128);
          get(bank.index, groups * 32);
          get(bank.selected, groups * 256);
        }
        return offset;
      };
      bytes = lay_out(nullptr);
      if (bytes > std::size_t{2} * 1024 * 1024 * 1024)
        throw std::logic_error(
            "split-activation allocation exceeds startup estimate");
      auto status = hipMalloc(&allocation, bytes);
      if (status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
      lay_out(static_cast<unsigned char*>(allocation));
    }
    current = this;
  }

  void finish_calibration() {
    for (const auto& [key, bank] : banks)
      if (!bank.ready) throw std::logic_error("missing split-activation table");
    calibrating = false;
  }

  ~State() {
    current = nullptr;
    if (allocation) (void)hipFree(allocation);
  }
};

// Round the mixed prefix down to whole tiles. Leave more than one tile
// at native precision to read the question. Never change decode precision.
inline std::size_t boundary(std::size_t n) {
  return n < 512 ? 0 : ((n - 256) / 128) * 128;
}
}  // namespace gufo::models::muse_glimmer::rocm::split
