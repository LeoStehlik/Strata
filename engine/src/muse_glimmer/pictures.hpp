#pragma once

#include "prefix.hpp"
#include "protocol.hpp"
#include "vision/encoder.hpp"
#include <openssl/sha.h>
#include <optional>

namespace strata::muse {
// The Strata frontend has already decoded and resized RGB8 frames. No
// client-controlled file path or decoder reaches the native worker.
struct Picture {
    std::uint32_t first = 0, rows = 0;
    gufo::core::Image rgb{};
    std::unique_ptr<mg::vision::Encoder::Embedding> embedding;
};

struct Pictures {
    Images keys;
    std::vector<Picture> frames;

    explicit Pictures(const Request &r) {
        constexpr int patch = 200092, start = 200080, end = 200081;
        std::size_t next = 0, total = 0;
        for (const auto &raw : r.images) {
            auto x = raw.find('x'), colon = raw.find(':');
            if (x == std::string::npos || colon == std::string::npos || colon <= x)
                throw std::invalid_argument("invalid image dimensions");
            std::string_view view(raw);
            auto w = number(view.substr(0, x), 1u, 4096u, "image grid width");
            auto h = number(view.substr(x + 1, colon - x - 1), 1u, 4096u, "image grid height");
            total += w * h;
            view.remove_prefix(colon + 1);
            if (w * h > 4096 || total > 8192 || view.size() != w * h * 28 * 28 * 6)
                throw std::invalid_argument("incorrect Glimmer RGB length");
            while (next < r.ids.size() && r.ids[next] != patch) ++next;
            if (!next || next + w * h >= r.ids.size() || r.ids[next - 1] != start ||
                r.ids[next + w * h] != end ||
                !std::all_of(r.ids.begin() + next, r.ids.begin() + next + w * h,
                             [](auto t) { return t == patch; }))
                throw std::invalid_argument("image does not match prompt");
            Picture picture;
            picture.first = static_cast<std::uint32_t>(next);
            picture.rows = w * h;
            picture.rgb.width = w * 28;
            picture.rgb.height = h * 28;
            auto &bytes = picture.rgb.pixels;
            bytes.resize(view.size() / 2);
            const auto nibble = [](char c) {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                throw std::invalid_argument("bad RGB byte");
            };
            for (std::size_t i = 0; i < bytes.size(); ++i)
                bytes[i] = static_cast<std::uint8_t>(16 * nibble(view[i * 2]) + nibble(view[i * 2 + 1]));
            // Include the grid as well as pixels. Equal patch counts or
            // token sequences alone cannot identify the contents of an image.
            unsigned char hash[SHA256_DIGEST_LENGTH];
            if (!SHA256(reinterpret_cast<const unsigned char *>(raw.data()), raw.size(), hash))
                throw std::runtime_error("image digest unavailable");
            for (std::size_t part = 0; part < sizeof(hash); part += 8) {
                std::uint64_t word;
                std::memcpy(&word, hash + part, 8);
                keys.push_back({picture.first, word});
            }
            next += picture.rows;
            frames.push_back(std::move(picture));
        }
        if (std::find(r.ids.begin() + next, r.ids.end(), patch) != r.ids.end())
            throw std::invalid_argument("missing RGB image");
    }

    using Input = mg::rocm::Executor::InputRows;
    std::optional<std::vector<Input>> inputs(mg::vision::Encoder *encoder, std::uint32_t first,
                                             std::uint32_t end, Commands &commands) {
        std::vector<Input> out;
        for (auto &frame : frames) {
            const auto lo = std::max(first, frame.first);
            const auto hi = std::min(end, frame.first + frame.rows);
            if (hi <= lo) continue;
            if (!encoder) throw std::invalid_argument("vision is disabled");
            if (!frame.embedding) {
                frame.embedding = encoder->Encode(frame.rgb, {.between = [&] { return !commands.cancelled(); }});
                if (!frame.embedding) return std::nullopt;
            }
            auto &e = *frame.embedding;
            if (e.rows() != frame.rows || e.width() != 6656)
                throw std::runtime_error("wrong image embedding dimensions");
            out.push_back({e.data() + std::size_t(lo - frame.first) * e.width(), lo - first, hi - lo});
        }
        return out;
    }
};
} // namespace strata::muse
