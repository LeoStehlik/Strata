#pragma once
#include <cstdint>
// Types only referenced in declarations pulled in by vision/encoder.cpp.
// Strata handles chat and image placement itself.
namespace gufo::ext {
struct ContinuationInputPrefix;
using TextRunnerToken = std::uint32_t;
}
