#pragma once

// Narrow input types for the pinned model sources. The Strata worker only
// needs to read configs and tensor indices. No Gufo run time is linked.
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::json {
struct Value {
    enum Kind { Null, Boolean, String, Real, Unsigned, Array, Object } kind = Null;
    std::string text;
    double number = 0;
    std::size_t count = 0;
    std::map<std::string, Value, std::less<>> object;
    std::vector<Value> array;

    bool is_null() const { return kind == Null; }
    bool is_object() const { return kind == Object; }
    bool is_array() const { return kind == Array; }
    const Value *find(std::string_view key) const {
        auto i = object.find(key);
        return i == object.end() ? nullptr : &i->second;
    }
    const auto &items() const {
        if (!is_array()) throw std::runtime_error("expected an array");
        return array;
    }
    const auto &members() const {
        if (!is_object()) throw std::runtime_error("expected an object");
        return object;
    }
    const std::string &str() const {
        if (kind != String) throw std::runtime_error("expected a string");
        return text;
    }
    std::size_t size() const { return is_array() ? array.size() : object.size(); }
    std::size_t as_size(std::size_t fallback = 0) const { return kind == Unsigned ? count : fallback; }
    double as_double(double fallback = 0) const { return kind == Real || kind == Unsigned ? number : fallback; }
    bool as_bool(bool fallback = false) const { return kind == Boolean ? count != 0 : fallback; }
    std::string member_str(std::string_view key) const {
        const auto *v = find(key);
        return v ? v->str() : std::string();
    }
    std::size_t member_size(std::string_view key) const {
        const auto *v = find(key);
        return v ? v->as_size() : 0;
    }
};
Value parse(std::string_view input);
} // namespace gufo::json
