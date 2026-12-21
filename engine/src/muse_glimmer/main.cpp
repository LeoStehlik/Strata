#include "decode.hpp"
#include "pictures.hpp"
#ifdef STRATA_MUSE_A4_LAB
#include "a4/calibration.hpp"
#include "a4/state.hpp"
#endif
#include <chrono>
#include <iomanip>
#include <iostream>

namespace strata::muse {
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Options {
#ifdef STRATA_MUSE_A4_LAB
    std::string a4 = "all";
#endif
    std::string model, draft;
    std::uint32_t context = 131072, chunk = 2048;
    unsigned cache_mib = 4096, slots = 4, minimum = 256, floor_mib = 16384;
    bool vision = false, serve = false, inspect = false, prompt_lookup = false;

    Options(int argc, char **argv) {
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--serve") { serve = true; continue; }
            if (key == "--prompt-lookup") { prompt_lookup = true; continue; }
            if (key == "--vision") { vision = true; continue; }
            if (key == "--inspect") { inspect = true; continue; }
            if (++i == argc) throw std::invalid_argument("missing value for " + key);
            const std::string value = argv[i];
            if (key == "--model") model = value;
            else if (key == "--dflash-model") draft = value;
            else if (key == "--ctx") context = number(value, 256u, 262144u, key);
            else if (key == "--chunk") chunk = number(value, 32u, 2048u, key);
            else if (key == "--conversation-cache-mib") cache_mib = number(value, 0u, 65536u, key);
            else if (key == "--conversation-cache-slots") slots = number(value, 0u, 64u, key);
            else if (key == "--conversation-cache-min-tokens") minimum = number(value, 0u, 262144u, key);
            else if (key == "--min-free-mib") floor_mib = number(value, 0u, 131072u, key);
#ifdef STRATA_MUSE_A4_LAB
            else if (key == "--a4-profile") a4 = value;
#endif
            else throw std::invalid_argument("unknown option: " + key);
        }
        if (model.empty() || serve == inspect)
            throw std::invalid_argument("use --serve or --inspect, and --model INT4 [--dflash-model INT4-assistant]");
    }
};

static int start(const Options &o) {
#ifdef STRATA_MUSE_A4_LAB
    namespace mix = mg::rocm::split;
    const auto mask = mix::profile(o.a4);
    if (o.vision || o.chunk != 2048 || o.context < o.chunk)
        throw std::invalid_argument("A4 lab requires text, --chunk 2048 and --ctx >= 2048");
#endif
    std::string error;
    auto target = mg::ModelWeights::Open(o.model, &error);
    if (!target) throw std::runtime_error(error);
    const auto &c = target->config;
    if (c.num_layers != 52 || c.hidden_size != 6656 || c.ffn_size != 19968 || c.num_heads != 32 ||
        c.num_kv_heads != 2 || c.head_dim != 128 || c.vocab_size != 202048 ||
        c.context_length < o.context || c.sliding_window != 2048 ||
        std::count(c.sliding.begin(), c.sliding.end(), 0) != 13)
        throw std::runtime_error("expected the Muse Glimmer 1.5 30B packed INT4 geometry");
    std::unique_ptr<mg::DraftWeights> draft;
    if (!o.draft.empty()) {
        draft = mg::DraftWeights::Open(o.draft, c, &error);
        if (!draft) throw std::runtime_error(error);
        const auto &d = draft->config;
        if (d.num_layers != 5 || d.num_kv_heads != 8 || d.sliding_window != 2048 ||
            d.block_size != mg::rocm::kDraftBlock || d.top_k != mg::rocm::kCandidates)
            throw std::runtime_error("expected the Muse Glimmer 1.5 INT4 DFlash-2 assistant");
    }
    std::unique_ptr<mg::vision::Encoder> vision;
    if (o.vision) {
        auto weights = mg::vision::VisionWeights::Open(o.model, &error);
        if (!weights) throw std::runtime_error(error);
        vision = std::make_unique<mg::vision::Encoder>(std::move(weights));
    }
    if (o.inspect) {
        std::cout << "muse_glimmer INT4 layers=52 vocab=202048 draft=" << bool(draft)
                  << " vision=" << bool(vision) << '\n';
        return 0;
    }

    hipDeviceProp_t device{};
    check_hip(hipGetDeviceProperties(&device, 0));
    if (std::string_view(device.gcnArchName).substr(0, 7) != "gfx1151")
        throw std::runtime_error("this worker needs a gfx1151 GPU");
    const auto floor = o.floor_mib * MiB;
    const auto estimate = (22 * 1024 + (o.vision ? 2048 : 0)) * MiB + std::size_t(o.context) * 16384;
#ifdef STRATA_MUSE_A4_LAB
    if (mask && available_ram() < floor + estimate + 2048 * MiB)
        throw std::runtime_error("insufficient free RAM for experimental residuals");
#endif
    if (available_ram() < floor + estimate) throw std::runtime_error("insufficient free RAM for Glimmer and the reserve");
    auto gpu = mg::rocm::DeviceModel::Upload(*target, &error);
    if (!gpu) throw std::runtime_error(error);
    target.reset();
    std::unique_ptr<mg::rocm::DraftModel> assistant;
    if (draft) {
        assistant = mg::rocm::DraftModel::Upload(*draft, &error);
        if (!assistant) throw std::runtime_error(error);
        draft.reset();
    }
#ifdef STRATA_MUSE_A4_LAB
    mix::State mixed(*gpu, mask);
#endif
    mg::Engine engine(std::move(gpu), std::move(assistant), {o.context, o.chunk});
    auto session = engine.NewSession();
#ifdef STRATA_MUSE_A4_LAB
    const auto setup = Clock::now();
    if (mask) {
        if (!engine.Prefill(*session, mix::calibration, {}))
            throw std::runtime_error("failed to calibrate split activations");
        check_hip(hipDeviceSynchronize());
        // Discard all calibration KV state before accepting requests.
        session.reset();
        session = engine.NewSession();
    }
    mixed.finish_calibration();
    const double setup_ms = elapsed(setup);
#endif
    PrefixCache cache(engine, o.cache_mib * MiB, o.slots, o.minimum, floor);
    if (available_ram() < floor) throw std::runtime_error("free RAM below reserve after Glimmer load");
    std::cout << std::fixed << std::setprecision(3)
              << "INFO engine=strata-muse-glimmer arch=muse_glimmer backend=hip model=muse-glimmer-1.5-30b"
              << " layers=52 vocab=202048 parallel=1 batch_slots=0 kv_dtype=int4_global_f16_window chunk=" << o.chunk
              << " drafter=" << (engine.has_drafter() ? "dflash2" : "none")
              << " prompt_lookup=" << o.prompt_lookup
              << " images=" << bool(vision) << " weight_bytes=" << engine.WeightBytes()
#ifdef STRATA_MUSE_A4_LAB
              << " experimental_a4=" << o.a4 << " calibration_ms=" << setup_ms
              << " correction_bytes=" << mixed.bytes
#endif
              << " state_bytes=" << engine.SessionBytes() << " conversation_cache_mib=" << o.cache_mib
              << " conversation_cache_slots=" << o.slots << " gdsf=" << cache.gdsf() << '\n'
              << "READY " << o.context << " stop\n" << std::flush;

    Decoder decoder;
    Commands commands;
    std::string line;
    Ids live;
    Images live_images;
#ifdef STRATA_MUSE_A4_LAB
    std::size_t live_boundary = 0;
#endif
    while (commands.next(line)) {
        if (line.empty() || line == "STOP") continue;
        if (line == "CLEAR") {
            cache.clear();
            live.clear();
            live_images.clear();
            std::cout << "CLEARED\n" << std::flush;
            continue;
        }
        try {
            auto r = Request::parse(line, o.context, engine.config().vocab_size);
            const auto start = Clock::now();
            Pictures pictures(r);
            if (!r.images.empty() && !vision) throw std::invalid_argument("vision is disabled");
#ifdef STRATA_MUSE_A4_LAB
            const auto boundary = mask ? mix::boundary(r.ids.size()) : 0;
#endif
            const bool extends = r.cache && !live.empty() && live.size() <= r.ids.size() &&
#ifdef STRATA_MUSE_A4_LAB
                                 // A long generated tail can displace earlier ring rows.
                                 live_boundary == boundary &&
#endif
                                 live_images == pictures.keys && std::equal(live.begin(), live.end(), r.ids.begin());
            std::size_t reused = 0;
            if (extends) reused = live.size();
            else if (r.cache) reused = cache.restore(*session, r.ids, pictures.keys);
            else { session->position = session->written = 0; session->logits.clear(); }
#ifdef STRATA_MUSE_A4_LAB
            // The native tail of a parked prompt can now be part of the mixed
            // prefix. Re-evaluate only this tail, preserving all earlier KV.
            if (mask && reused && !extends && mix::boundary(reused) != boundary) {
                reused = mix::boundary(reused);
                session->position = session->written = static_cast<std::uint32_t>(reused);
                session->logits.clear();
            }
#endif
            live.clear();
            live_images.clear();
            if (reused) std::cout << "RESUME " << reused << '\n' << std::flush;
            bool cancelled = false;
            while (session->position < r.ids.size()) {
                const auto at = session->position;
                auto count = std::min<std::size_t>(o.chunk, r.ids.size() - at);
#ifdef STRATA_MUSE_A4_LAB
                mixed.enabled = at < boundary;
                if (mixed.enabled) count = std::min(count, boundary - at);
#endif
                if (commands.cancelled()) { cancelled = true; break; }
                const auto inputs = pictures.inputs(vision.get(), at, at + count, commands);
                if (!inputs) { cancelled = true; break; }
                const bool ok = engine.Prefill(*session, std::span(r.ids).subspan(at, count),
                    {.cancelled = [&] { return commands.cancelled(); }, .inputs = *inputs});
                if (!ok) { cancelled = true; break; }
                const double ms = elapsed(start);
                std::cout << "PP " << session->position << ' ' << r.ids.size() << ' ' << ms << ' '
                          << (session->position - reused) * 1e3 / std::max(ms, 0.001) << '\n' << std::flush;
            }
#ifdef STRATA_MUSE_A4_LAB
            mixed.enabled = false;
#endif
            if (!cancelled) {
                if (r.cache && r.checkpoint && reused != r.ids.size()) cache.save(*session, r.ids, pictures.keys);
#ifdef STRATA_MUSE_A4_LAB
                live_boundary = boundary;
#endif
                live = r.ids;
                live_images = pictures.keys;
            }
            const double read = elapsed(start);
            const auto began = Clock::now();
            Decoded result;
            if (cancelled) result.finish = "stop";
            else if (r.prefill) result.finish = "prefill";
            else result = decoder.run(engine, *session, r, commands, live, o.prompt_lookup);
            if (!r.cache || !r.checkpoint) { live.clear(); live_images.clear(); }
            std::cout << "DONE " << result.count << ' ' << r.ids.size() << ' ' << read << ' '
                      << elapsed(began) << ' ' << result.finish << ' ' << result.accepted << ' '
                      << result.offered << ' ' << reused << " 0 0 0 0 0 " << (cancelled ? session->position - reused : r.ids.size() - reused)
                      << " 0 chunk=" << o.chunk;
            if (o.prompt_lookup)
                std::cout << " lookup_offered=" << result.lookup_offered << " lookup_accepted=" << result.lookup_accepted;
            std::cout << '\n' << std::flush;
            std::cerr << "muse: cache entries=" << cache.count() << " bytes=" << cache.bytes()
                      << " evictions=" << cache.evictions() << '\n';
        } catch (const std::invalid_argument &e) {
            live.clear();
            std::cout << "ERR " << e.what() << '\n' << std::flush;
        }
    }
    return 0;
}
} // namespace strata::muse

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
#ifdef STRATA_MUSE_A4_LAB
            std::cout << "Experimental mixed precision. --a4-profile hybrid|all|ffn|gate|control (text only)\n";
#endif
            std::cout << "strata-muse-glimmer --inspect|--serve --model DIR [--dflash-model DIR] [--vision] [--prompt-lookup]\n"
                         "  [--ctx 131072] [--chunk 2048] [--min-free-mib 16384]\n"
                         "  [--conversation-cache-mib 4096] [--conversation-cache-slots 4]\n"
                         "  [--conversation-cache-min-tokens 256]\n"
                         "Use tools/tiercel/glimmer.py for Strata HTTP serving.\n";
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--version") {
#ifdef STRATA_MUSE_A4_LAB
            std::cout << "experimental-a4 ";
#endif
            std::cout << "strata-muse-glimmer 1.5 HIP gfx1151 model sources " << STRATA_MUSE_REV << '\n';
            return 0;
        }
        return strata::muse::start(strata::muse::Options(argc, argv));
    } catch (const std::exception &e) {
        std::cerr << "strata-muse-glimmer: " << e.what() << '\n';
        return 1;
    }
}
