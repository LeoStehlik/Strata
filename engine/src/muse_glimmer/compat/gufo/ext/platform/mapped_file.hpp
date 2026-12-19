#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>

namespace gufo::platform {
class ReadOnlyMappedFile {
    std::uint8_t *base_ = nullptr;
    std::size_t length_ = 0;
    ReadOnlyMappedFile() = default;
public:
    ReadOnlyMappedFile(const ReadOnlyMappedFile &) = delete;
    ReadOnlyMappedFile(ReadOnlyMappedFile &&other) noexcept
        : base_(std::exchange(other.base_, nullptr)), length_(std::exchange(other.length_, 0)) {}
    ~ReadOnlyMappedFile();
    static ReadOnlyMappedFile Open(const std::filesystem::path &path, std::string *error);
    const std::uint8_t *data() const { return base_; }
    std::size_t size() const { return length_; }
    bool valid() const { return base_ != nullptr; }
};
} // namespace gufo::platform
