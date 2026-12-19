#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <json.hpp>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// Bound the data the model can ask the loader to parse. Duplicate keys
// would make an index ambiguous, even if the last value happened to fit.
namespace {
using Json = nlohmann::json;
Json read_json(std::string_view input) {
    if (input.size() > 100'000'000) throw std::runtime_error("oversized JSON header");
    std::vector<std::set<std::string>> keys;
    return Json::parse(input, [&](int depth, Json::parse_event_t event, Json &v) {
        if (depth > 64) throw std::runtime_error("JSON nesting exceeds 64");
        if (event == Json::parse_event_t::object_start) keys.emplace_back();
        if (event == Json::parse_event_t::object_end) keys.pop_back();
        if (event == Json::parse_event_t::key && !keys.back().insert(v.get<std::string>()).second)
            throw std::runtime_error("duplicate JSON key");
        return true;
    });
}
} // namespace

namespace gufo::json {
static Value convert(const Json &v) {
    Value out;
    if (v.is_array()) {
        out.kind = Value::Array;
        out.array.reserve(v.size());
        for (const auto &x : v) out.array.push_back(convert(x));
    } else if (v.is_object()) {
        out.kind = Value::Object;
        for (const auto &[k, x] : v.items()) out.object.emplace(k, convert(x));
    } else if (v.is_string()) {
        out.kind = Value::String;
        out.text = v.get<std::string>();
    } else if (v.is_boolean()) {
        out.kind = Value::Boolean;
        out.count = v.get<bool>();
    } else if (v.is_number()) {
        out.kind = v.is_number_unsigned() ? Value::Unsigned : Value::Real;
        out.number = v.get<double>();
        if (out.kind == Value::Unsigned) out.count = v.get<std::size_t>();
    }
    return out;
}

Value parse(std::string_view input) { return convert(read_json(input)); }
} // namespace gufo::json

namespace gufo::platform {
ReadOnlyMappedFile::~ReadOnlyMappedFile() {
    if (base_) munmap(base_, length_);
}
ReadOnlyMappedFile ReadOnlyMappedFile::Open(const std::filesystem::path &path, std::string *error) {
    ReadOnlyMappedFile out;
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        *error = std::strerror(errno);
        return out;
    }
    struct stat s{};
    if (fstat(fd, &s) || !S_ISREG(s.st_mode) || s.st_size < 10) {
        close(fd);
        *error = "expected a regular safetensors shard";
        return out;
    }
    void *base = mmap(nullptr, s.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    const int status = errno;
    close(fd);
    if (base == MAP_FAILED) {
        *error = std::strerror(status);
        return out;
    }
    out.base_ = static_cast<std::uint8_t *>(base);
    out.length_ = s.st_size;
    return out;
}
} // namespace gufo::platform

namespace gufo::safetensors {
static std::uint64_t natural(const Json &v) {
    if (!v.is_number_unsigned()) throw std::runtime_error("expected unsigned tensor metadata");
    return v.get<std::uint64_t>();
}

Header Parse(std::span<const std::byte> file) {
    std::uint64_t size;
    if (file.size() < sizeof(size)) throw std::runtime_error("truncated safetensors file");
    std::memcpy(&size, file.data(), sizeof(size));
    if (size > file.size() - sizeof(size)) throw std::runtime_error("invalid safetensors header length");
    auto root = read_json({reinterpret_cast<const char *>(file.data() + sizeof(size)), size});
    if (!root.is_object()) throw std::runtime_error("invalid safetensors header");
    Header h{sizeof(size) + size, {}};
    const auto payload = file.size() - h.payload_offset;
    for (const auto &[name, value] : root.items()) {
        if (name == "__metadata__") continue;
        const auto &type = value.at("dtype");
        const auto &offsets = value.at("data_offsets");
        const auto &shape = value.at("shape");
        if (!offsets.is_array() || offsets.size() != 2 || !shape.is_array() || shape.size() > 8)
            throw std::runtime_error("invalid tensor metadata for " + name);
        Tensor t{name, {}, {}, natural(offsets.at(0)), natural(offsets.at(1))};
        if (type == "U8") t.dtype = Dtype::kU8;
        else if (type == "I8") t.dtype = Dtype::kI8;
        else if (type == "F16") t.dtype = Dtype::kF16;
        else if (type == "BF16") t.dtype = Dtype::kBF16;
        else if (type == "F32") t.dtype = Dtype::kF32;
        else throw std::runtime_error("unsupported tensor dtype for " + name);
        std::uint64_t bytes = (type == "U8" || type == "I8") ? 1 : (type == "F32" ? 4 : 2);
        for (const auto &extent : shape) {
            const auto dim = natural(extent);
            if (!dim || dim > payload / bytes) throw std::runtime_error("invalid shape for " + name);
            bytes *= dim;
            t.shape.push_back(dim);
        }
        if (t.begin > t.end || t.end > payload || t.end - t.begin != bytes)
            throw std::runtime_error("invalid offsets for " + name);
        h.tensors.push_back(std::move(t));
    }
    std::ranges::sort(h.tensors, {}, &Tensor::begin);
    std::uint64_t next = 0;
    for (const auto &t : h.tensors) {
        if (t.begin != next) throw std::runtime_error("gap or overlap in tensor payload");
        next = t.end;
    }
    if (next != payload) throw std::runtime_error("safetensors payload length mismatch");
    return h;
}
} // namespace gufo::safetensors
