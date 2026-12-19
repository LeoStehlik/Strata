#pragma once

#include <gufo/ext/sampling.hpp>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <deque>
#include <limits>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace strata::muse {
template<typename T>
T number(std::string_view text, T low, T high, std::string_view field) {
    T value{};
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end != text.data() + text.size() || !std::isfinite(value) ||
        value < low || value > high)
        throw std::invalid_argument("invalid " + std::string(field));
    return value;
}

// Only the worker reads stdin. A STOP arriving while a prefill layer or a
// verification batch is running is consumed at the next safe boundary.
class Commands {
    std::string tail_;
    std::deque<std::string> lines_;
    bool eof_ = false, quit_ = false;
    bool read_more(int timeout_ms) {
        if (eof_) return false;
        pollfd fd{STDIN_FILENO, POLLIN, 0};
        int r;
        do r = poll(&fd, 1, timeout_ms); while (r < 0 && errno == EINTR);
        if (r == 0) return false;
        if (r < 0) throw std::runtime_error("polling engine pipe failed");
        char buf[64 * 1024];
        ssize_t n;
        do n = read(STDIN_FILENO, buf, sizeof(buf)); while (n < 0 && errno == EINTR);
        if (n < 0) throw std::runtime_error("reading engine pipe failed");
        if (n == 0) { eof_ = true; return false; }
        auto scan = tail_.size();
        tail_.append(buf, static_cast<std::size_t>(n));
        if (tail_.size() > 64u * 1024 * 1024) throw std::runtime_error("command too long");
        std::size_t start = 0;
        for (;;) {
            auto end = tail_.find('\n', scan);
            if (end == std::string::npos) break;
            lines_.push_back(tail_.substr(start, end - start));
            scan = start = end + 1;
        }
        if (start) tail_.erase(0, start);
        return true;
    }
public:
    bool next(std::string &line) {
        if (quit_) return false;
        while (lines_.empty()) if (!read_more(-1)) return false;
        line = std::move(lines_.front());
        lines_.pop_front();
        return line != "QUIT";
    }
    bool cancelled() {
        if (quit_) return true;
        if (lines_.empty()) read_more(0);
        if (lines_.empty()) return false;
        if (lines_.front() == "QUIT") { quit_ = true; return true; }
        if (lines_.front() != "STOP") return false;
        lines_.pop_front();
        return true;
    }
};

struct Request {
    std::vector<std::int32_t> ids;
    gufo::sampling::SamplingConfig sampling;
    bool has_seed = false, prefill = false, cache = true, checkpoint = true, draft = true;
    std::size_t max_new = 0;
    float repeat = 1, frequency = 0, presence = 0;
    std::size_t penalty_window = 64;
    std::vector<std::string> images;
    std::vector<std::vector<std::int32_t>> headers;

    static Request parse(const std::string &line, std::uint32_t context, std::int32_t vocab) {
        Request r;
        std::istringstream input(line);
        std::string word, length;
        if (!(input >> word >> length) || word != "GEN") throw std::invalid_argument("expected GEN");
        r.max_new = number(length, 0u, context, "max_new");
        std::size_t header_tokens = 0;
        while (input >> word) {
            auto equal = word.find('=');
            if (equal == std::string::npos || word.starts_with("header=")) {
                const bool header = equal != std::string::npos;
                auto &ids = header ? r.headers.emplace_back() : r.ids;
                std::string_view text(word);
                if (header) text.remove_prefix(equal + 1);
                for (;;) {
                    auto comma = text.find(',');
                    ids.push_back(number(text.substr(0, comma), 0, vocab - 1, "token id"));
                    if (header && (++header_tokens > 262144 || ids.size() > 4096))
                        throw std::invalid_argument("tool headers exceed limit");
                    if (!header && ids.size() > context) throw std::invalid_argument("prompt exceeds context");
                    if (comma == std::string::npos) break;
                    text.remove_prefix(comma + 1);
                }
                if (header) continue;
                if (input >> word) throw std::invalid_argument("trailing GEN fields");
                break;
            }
            const auto key = word.substr(0, equal);
            const auto value = std::string_view(word).substr(equal + 1);
            if (key == "temperature") r.sampling.temperature = number(value, 0.f, 100.f, key);
            else if (key == "top_p") r.sampling.top_p = number(value, 0.f, 1.f, key);
            else if (key == "min_p") r.sampling.min_p = number(value, 0.f, 1.f, key);
            else if (key == "top_k") r.sampling.top_k = number(value, 1, 64, key);
            else if (key == "seed") {
                r.sampling.seed = number<std::uint64_t>(value, 0, UINT64_MAX, key);
                r.has_seed = true;
            } else if (key == "prefill") r.prefill = number(value, 0, 1, key);
            else if (key == "ckpt") r.checkpoint = number(value, 0, 1, key);
            else if (key == "cache_prompt") r.cache = number(value, 0, 1, key);
            else if (key == "dflash2") r.draft = number(value, 0, 1, key);
            else if (key == "penalty_repeat") r.repeat = number(value, 0.0001f, 100.f, key);
            else if (key == "penalty_present") r.presence = number(value, -100.f, 100.f, key);
            else if (key == "penalty_freq") r.frequency = number(value, -100.f, 100.f, key);
            else if (key == "penalty_last_n") r.penalty_window = number(value, 0u, 1048576u, key);
            else if (key == "image") r.images.emplace_back(value);
            else throw std::invalid_argument("unsupported Glimmer sampling field: " + key.substr(0, 64));
        }
        if (r.ids.empty() || (r.max_new == 0) != r.prefill || r.max_new + r.ids.size() > context)
            throw std::invalid_argument("invalid prompt or generation length");
        return r;
    }
};
} // namespace strata::muse
