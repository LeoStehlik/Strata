// Optional full-weight check for changes to batching and the HIP kernels.
// Compare both output scores and the initialized cache after each forward.
#include "prefix.hpp"
#include <openssl/sha.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <sstream>

namespace strata::muse {
static void require_ok(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

static std::string digest(const void *p, std::size_t n) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    require_ok(SHA256(static_cast<const unsigned char *>(p), n, hash) != nullptr, "SHA256 failed");
    std::ostringstream s;
    for (unsigned char b : hash) s << std::hex << std::setw(2) << std::setfill('0') << unsigned(b);
    return s.str();
}

static int scores(const char *target_path, const char *assistant_path, const char *input) {
    require_ok(available_ram() >= 42 * 1024 * MiB, "need 42 GiB available for the test and reserve");
    std::ifstream in(input);
    Ids ids;
    for (std::int32_t t; in >> t;) {
        require_ok(t >= 0 && t < 202048 && ids.size() < 256, "invalid input IDs");
        ids.push_back(t);
    }
    require_ok(in.eof() && ids.size() == 256, "expected exactly 256 token IDs in a text file");
    std::string error;
    auto model = mg::ModelWeights::Open(target_path, &error);
    require_ok(bool(model), error);
    const auto vocab = model->config.vocab_size;
    require_ok(vocab == 202048 && model->config.num_layers == 52, "expected Glimmer 1.5 30B");
    auto draft = mg::DraftWeights::Open(assistant_path, model->config, &error);
    require_ok(bool(draft), error);
    const auto gpu = mg::rocm::DeviceModel::Upload(*model, &error);
    require_ok(bool(gpu), error);
    const auto assistant = mg::rocm::DraftModel::Upload(*draft, &error);
    require_ok(bool(assistant), error);
    draft.reset();

    const auto fixed = ids;
    while (ids.size() < 2048) ids.insert(ids.end(), fixed.begin(), fixed.end());
    mg::rocm::Executor exec(*gpu, 2048, 256, 4096, assistant.get());
    const auto cache = exec.CreateCache(4096, &error);
    require_ok(bool(cache), error);
    std::vector<std::uint8_t> state(cache->bytes);
    std::vector<float> logits;
    for (unsigned width : {16u, 17u, 31u, 32u, 33u, 42u, 63u, 64u, 65u, 127u, 128u, 129u, 256u, 512u, 1993u, 2048u}) {
        check_hip(hipMemset(cache->allocation, 0, cache->bytes));
        const auto count = std::min(width, 256u);
        exec.Forward(*cache, std::span(ids).first(width), 0, count);
        exec.ReadLogits(&logits);
        require_ok(logits.size() == count * vocab, "unexpected logit count");
        for (float v : logits)
            if (!std::isfinite(v)) throw std::runtime_error("non-finite logit");
        check_hip(hipMemcpy(state.data(), cache->allocation, state.size(), hipMemcpyDeviceToHost));
        std::cout << width << " " << logits.size() << " " << digest(logits.data(), logits.size() * sizeof(float))
                  << " " << digest(state.data(), state.size()) << '\n';
    }
    return 0;
}
} // namespace strata::muse

int main(int argc, char **argv) {
    try {
        if (argc != 4) throw std::invalid_argument("usage: muse_prefill_scores INT4 INT4-assistant input.ids");
        return strata::muse::scores(argv[1], argv[2], argv[3]);
    } catch (const std::exception &e) {
        std::cerr << "muse_prefill_scores: " << e.what() << '\n';
        return 1;
    }
}
