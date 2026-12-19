#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace gufo::safetensors {
enum class Dtype { kU8, kI8, kF16, kBF16, kF32 };
struct Tensor {
    std::string name;
    Dtype dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t begin, end;
};
struct Header {
    std::size_t payload_offset;
    std::vector<Tensor> tensors;
};
Header Parse(std::span<const std::byte> file);
} // namespace gufo::safetensors
