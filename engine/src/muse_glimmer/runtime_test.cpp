#include "decode.hpp"
#include "pictures.hpp"
#include "tests/check.hpp"
#include "tests/tiny_model.hpp"
#include <tuple>
#include <gufo/ext/json.hpp>
#include <gufo/ext/safetensors.hpp>
#include <sstream>

using namespace strata::muse;

template<class Fn> void must_reject(Fn fn) {
    try { fn(); } catch (const std::exception &) { return; }
    CHECK(false);
}

static void test_headers() {
    // Abstract tokens for assistant, to=, read, and a competing ".read"
    // suffix. The XML opener that follows must name the same tool.
    const auto request = Request::parse(
        "GEN 3 header=1,2,3,4,5,3 header=1,2,6,4,5,6 header=1,2,7,4 200022,1,2", 64, 202048);
    HeaderChoices choices(request.headers, request.ids);
    gufo::sampling::SamplerState greedy({});
    std::vector<float> logits(9);
    logits[3] = 4;
    logits[6] = 3;
    logits[8] = 10;
    auto emit = [&](int expected) {
        CHECK(choices.sample(logits, greedy) == expected);
        choices.advance(expected);
    };
    emit(3);
    emit(4);  // highest raw logit would append ".read"
    emit(5);
    logits[6] = 9;
    emit(3);  // cannot switch tools between the recipient and the tag
    CHECK(!choices.active());
    emit(8);  // argument values are free
    choices.advance(200022);
    emit(1); emit(2); emit(6);
    HeaderChoices partial(request.headers, Ids{200022, 1, 2, 6, 4, 5});
    CHECK(partial.sample(logits, greedy) == 6);
    HeaderChoices done(request.headers, Ids{200022, 1, 2, 7, 4});
    CHECK(!done.active());
    HeaderChoices no_tools({}, request.ids);
    CHECK(no_tools.sample(logits, greedy) == 8);
    must_reject([] { HeaderChoices bad({{1, 2}, {1, 2, 3}}, Ids{}); });
    must_reject([] { Request::parse("GEN 1 header=9, 1", 10, 32); });
    must_reject([] { Request::parse("GEN 1 header=33 1", 10, 32); });
}

static void test_lookup() {
    Ids prompt;
    for (int id = 0; id < 24; ++id) prompt.push_back(id);
    const auto test = [&](Ids ids, bool sampled = false, bool assistant = true) {
        PromptLookup index(sampled, assistant);
        auto copy = index.propose(ids, 23, mg::Engine::kMaxDrafts);
        return Ids(copy.begin(), copy.end());
    };
    Ids repeated = prompt;
    repeated.insert(repeated.end(), {55, 96, 7, 42, 200023, 33});
    repeated.insert(repeated.end(), prompt.begin(), prompt.end() - 1);
    CHECK(test(repeated) == Ids({55, 96, 7, 42}));
    auto edited = repeated;
    edited[7] = 92; // different source, same beginning and end
    CHECK(test(edited).empty());
    CHECK(test(edited, true, false).empty());
    CHECK(test(edited, false, false) == Ids({55, 96, 7, 42}));
    for (int id : {200000, 200001, 200007, 200008, 200022, 200023, 200092}) {
        auto framed = repeated;
        framed[24] = id;
        CHECK(test(framed).empty());
        framed = repeated;
        framed[4] = framed[34] = id;
        CHECK(test(framed).empty());
    }
    PromptLookup index(false, true);
    CHECK(index.propose(prompt, 23, 4).empty());
    CHECK(index.propose(repeated, 23, 2).size() == 2);
    CHECK(index.propose(repeated, 23, 0).empty());
    CHECK(index.propose(repeated, 200022, 2).empty());
    repeated.insert(repeated.end(), {23, 55, 96});
    auto next = index.propose(repeated, 7, 15);
    CHECK(next.size() == 1 && next.front() == 42);
}

static void test_input() {
    test_lookup();
    test_headers();
    for (auto line : {"GEN 1 -1", "GEN 1 32", "GEN 1 1,", "GEN 1 1,2 more",
                      "GEN -1 1", "GEN 1 temperature=nan 1", "GEN 1 bad=1 1",
                      "GEN 9 2,1", "GEN 0 1", "GEN 1 prefill=1 1", "GEN 1 5\nQUIT"})
        must_reject([&] { (void)Request::parse(line, 10, 32); });
    CHECK(Request::parse("GEN 2 seed=0 4,5", 10, 32).has_seed);
    const auto probe = Request::parse("GEN 2 ckpt=0 1,2", 10, 32);
    CHECK(probe.cache && !probe.checkpoint);
    CHECK(!Request::parse("GEN 2 cache_prompt=0 1,2", 10, 32).cache);
    CHECK(Request::parse("GEN 0 prefill=1 9", 10, 32).prefill);
    must_reject([] { gufo::json::parse(R"({"a":1,"a":2})"); });
    for (std::string header : {
        R"({"t":{"dtype":"U8","shape":[2],"data_offsets":[0,1]}})",
        R"({"t":{"dtype":"U8","shape":[18446744073709551615,2],"data_offsets":[0,1]}})",
        R"({"t":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})",
        R"({"t":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"y":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})"
    }) {
        std::uint64_t size = header.size();
        std::string file = std::string(reinterpret_cast<const char *>(&size), sizeof(size)) + header + 'x';
        must_reject([&] { gufo::safetensors::Parse(std::as_bytes(std::span(file))); });
    }
    Request r;
    r.ids = {200080, 200092, 200081};
    must_reject([&] { Pictures p(r); });
    r.images = {"1x1:" + std::string(28 * 28 * 6, '0')};
    Pictures a(r);
    r.images.front().back() = 'a';
    Pictures b(r);
    CHECK(a.keys != b.keys);
    r.images.front().back() = 'g';
    must_reject([&] { Pictures p(r); });
}

static void test_prefix() {
    mg::test::TinyModel files;
    mg::test::TinyDraft draft_files;
    std::string error;
    auto weights = mg::ModelWeights::Open(files.path, &error);
    CHECK(weights);
    auto draft = mg::DraftWeights::Open(draft_files.path, weights->config, &error);
    CHECK(draft);
    auto model = mg::rocm::DeviceModel::Upload(*weights, &error);
    auto assistant = mg::rocm::DraftModel::Upload(*draft, &error);
    CHECK(model && assistant);
    mg::Engine engine(std::move(model), std::move(assistant), {640, 40});
    auto s = engine.NewSession();
    PrefixCache cache(engine, 4 * MiB, 2, 20, 0);
    Ids a(230), b(160);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = (i * 3 + i / 7) % 16;
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = (i * 5 + 2) % 16;
    auto append = [&](const Ids &ids) {
        while (s->position < ids.size()) {
            auto batch = std::span(ids).subspan(s->position, std::min<std::size_t>(ids.size() - s->position, 40));
            CHECK(engine.Prefill(*s, batch, {}));
        }
    };
    CHECK(cache.restore(*s, a, {}) == 0);
    append(a);
    const auto expected = s->logits;
    CHECK(cache.save(*s, a, {}));
    // The tiny target has one packed global layer (320 bytes/token),
    // three sliding layers (3 positions) and two draft layers (40).
    const auto parked = a.size() * (320 + sizeof(std::int32_t)) + 3 * 3 * 1024 +
                        2 * 40 * 4096 + expected.size() * sizeof(float);
    CHECK(cache.bytes() == parked);
    PrefixCache tight(engine, parked - 1, 1, 0, 0);
    CHECK(!tight.save(*s, a, {}));
    CHECK(!tight.bytes());
    CHECK(cache.restore(*s, b, {{1, 4}}) == 0);
    append(b);
    CHECK(cache.save(*s, b, {{1, 4}}));
    CHECK(!cache.restore(*s, b, {{1, 5}}));
    CHECK(cache.restore(*s, b, {{1, 4}}) == b.size());
    CHECK(!cache.restore(*s, b, {}));
    Ids branch = a;
    branch[8] ^= 1;
    CHECK(!cache.restore(*s, branch, {}));
    CHECK(cache.restore(*s, a, {}) == a.size());
    CHECK(expected == s->logits);
    Ids longer = a;
    longer.insert(longer.end(), {7, 1, 3, 5});
    append(longer);
    const auto suffix_logits = s->logits;
    // The restored result must also match a fresh device cache. Reading
    // the same corrupt image twice could otherwise pass a restore test.
    auto fresh = engine.NewSession();
    std::swap(s, fresh);
    append(a);
    append(longer);
    CHECK(s->logits == suffix_logits);
    std::swap(s, fresh);
    CHECK(cache.restore(*s, longer, {}) == a.size());
    append(longer);
    CHECK(suffix_logits == s->logits);
    auto generate = [&](bool use_draft, float temperature, bool penalties) {
        CHECK(cache.restore(*s, longer, {}) == a.size());
        append(longer);
        Request req;
        req.max_new = 49;
        req.has_seed = true;
        req.sampling = {.temperature = temperature, .top_p = 0.94f, .seed = 4255};
        req.draft = use_draft;
        if (penalties) {
            req.repeat = 1.05f;
            req.presence = 0.1f;
            req.frequency = 0.03f;
            req.penalty_window = 32;
        }
        Ids history = longer;
        Decoder decoder;
        Commands commands;
        std::ostringstream stream;
        auto *out = std::cout.rdbuf(stream.rdbuf());
        const auto result = decoder.run(engine, *s, req, commands, history);
        std::cout.rdbuf(out);
        CHECK(result.count == req.max_new);
        CHECK((result.offered > 0) == use_draft);
        CHECK(history.size() == s->position);
        CHECK(history.size() == longer.size() + req.max_new - 1);
        // Same committed prefix, including the logits that the next turn
        // samples, whether a draft hits, misses or reaches the token cap.
        return std::tuple(stream.str(), history, s->logits);
    };
    for (float t : {0.f, 0.8f})
        for (bool penalties : {false, true}) {
            const auto plain = generate(false, t, penalties);
            CHECK(generate(true, t, penalties) == plain);
        }
    // Make every possible first target draw a lookup hit. No synthetic
    // logits or forced samples: use this model's entire 16-token vocabulary.
    Ids copy_prompt, suffix(a.begin(), a.begin() + 23);
    for (int id = 0; id < 16; ++id) {
        copy_prompt.insert(copy_prompt.end(), suffix.begin(), suffix.end());
        copy_prompt.insert(copy_prompt.end(), {id, 15 - id, 9});
    }
    copy_prompt.insert(copy_prompt.end(), suffix.begin(), suffix.end());
    PrefixCache copies(engine, 4 * MiB, 2, 1, 0);
    CHECK(!copies.restore(*s, copy_prompt, {}));
    append(copy_prompt);
    CHECK(copies.save(*s, copy_prompt, {}));
    auto repeat = [&](bool lookup, bool draft, float temperature, bool image) {
        CHECK(copies.restore(*s, copy_prompt, {}) == copy_prompt.size());
        Request req;
        req.max_new = 15;
        req.has_seed = true;
        req.sampling = {.temperature = temperature, .top_p = 0.94f, .seed = 4255};
        req.draft = draft;
        if (image) req.images.emplace_back(); // Speculative text lookup must stay off.
        Ids history = copy_prompt;
        Decoder decoder;
        Commands commands;
        std::ostringstream stream;
        auto *out = std::cout.rdbuf(stream.rdbuf());
        const auto result = decoder.run(engine, *s, req, commands, history, lookup);
        std::cout.rdbuf(out);
        CHECK(result.count == req.max_new);
        CHECK((result.lookup_offered > 0) == (lookup && draft && !image));
        CHECK(result.lookup_accepted <= result.lookup_offered);
        CHECK(result.lookup_accepted <= result.accepted);
        CHECK(result.lookup_offered <= result.offered);
        CHECK(history.size() == s->position);
        CHECK(history.size() == copy_prompt.size() + req.max_new - 1);
        return std::tuple(stream.str(), history, s->logits);
    };
    for (float t : {0.f, 0.8f}) {
        const auto plain = repeat(false, false, t, false);
        CHECK(repeat(true, false, t, false) == plain);
        CHECK(repeat(true, true, t, true) == plain);
        CHECK(repeat(true, true, t, false) == plain);
    }
    CHECK(cache.restore(*s, longer, {}) == a.size());
    append(longer);
    CHECK(cache.save(*s, longer, {}));
    CHECK(cache.count() == 2);
    CHECK(cache.restore(*s, b, {{1, 4}}) == b.size());
    // A cold branch protected by a different image key remains isolated.
    PrefixCache disabled(engine, 0, 1, 0, 0);
    CHECK(!disabled.save(*s, b, {{1, 4}}));
    PrefixCache reserve(engine, 4 * MiB, 1, 0, std::size_t{1} << 56);
    CHECK(!reserve.save(*s, b, {{1, 4}}));
    CHECK(reserve.bytes() == 0);
    PrefixCache single(engine, 4 * MiB, 1, 0, 0);
    CHECK(single.save(*s, b, {{1, 4}}));
    CHECK(!single.restore(*s, a, {}));
    append(a);
    CHECK(single.save(*s, a, {}));
    CHECK(single.count() == 1 && single.evictions() == 1);
    CHECK(!single.restore(*s, b, {{1, 4}}));
    CHECK(single.restore(*s, a, {}) == a.size());
    CHECK(s->logits == expected);
    CHECK(cache.restore(*s, b, {{1, 4}}) == b.size());
    PrefixCache tiny(engine, 256, 1, 0, 0);
    CHECK(!tiny.save(*s, b, {{1, 4}}));
    cache.clear();
    CHECK(cache.bytes() == 0);
}

int main(int argc, char **) {
    if (argc == 1) test_input();
    else {
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || !count) return 77;
        test_prefix();
    }
}
