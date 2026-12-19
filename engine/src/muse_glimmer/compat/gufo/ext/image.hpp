#pragma once
#include <cstdint>
#include <vector>

namespace gufo::core {
struct Image {
    std::uint32_t width, height;
    std::vector<std::uint8_t> pixels;
};
} // namespace gufo::core
