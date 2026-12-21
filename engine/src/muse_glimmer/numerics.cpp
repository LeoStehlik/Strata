// Optional full-weight diagnostic. Keep the two questions separate:
// 1. Do different GPU verification widths change a single FP32 logit?
// 2. How different is this GPU from the separate CPU calculation?
#include "prefix.hpp"
#include "reference.hpp"

#include <openssl/sha.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <span>

namespace strata::muse {
using Logits = std::vector<float>;

static void insist(bool ok, const std::string &detail) {
    if (!ok) throw std::runtime_error(detail);
}

// Compare each implementation across independent builds. The CPU
// reference and the HIP worker do not use identical arithmetic.
static void log_digest(const char *name, const Logits &rows) {
    insist(std::all_of(rows.begin(), rows.end(), [](float v) { return std::isfinite(v); }),
           std::string(name) + " produced non-finite logits");
    unsigned char hash[SHA256_DIGEST_LENGTH];
    insist(SHA256(reinterpret_cast<const unsigned char *>(rows.data()),
                  rows.size() * sizeof(float), hash) != nullptr, "SHA256 failed");
    std::cout << name << " logits=" << rows.size() << " sha256=";
    for (unsigned char b : hash) std::cout << std::hex << std::setw(2) << std::setfill('0') << unsigned(b);
    std::cout << std::dec << std::setfill(' ') << std::endl;
}

static double normalizer(std::span<const float> row) {
    const auto maximum = *std::max_element(row.begin(), row.end());
    double sum = 0;
    for (float v : row) sum += std::exp(double(v) - maximum);
    const auto z = std::log(sum) + maximum;
    insist(std::isfinite(z), "nonfinite scores");
    return z;
}

// Compare conditional distributions on fixed inputs. Do not feed either
// model its own predictions. The PPL calculation excludes the final row.
static void compare(const Ids &ids, std::size_t vocab, const Logits &cpu, const Logits &gpu) {
    const std::size_t n = ids.size();
    insist(cpu.size() == n * vocab && cpu.size() == gpu.size(), "wrong output size");
    std::size_t same = 0;
    double mean = 0, worst = 0, cpu_loss = 0, gpu_loss = 0;
    for (std::size_t pos = 0; pos < n; ++pos) {
        const auto a = std::span(cpu).subspan(pos * vocab, vocab);
        const auto b = std::span(gpu).subspan(pos * vocab, vocab);
        same += std::max_element(a.begin(), a.end()) - a.begin() ==
                std::max_element(b.begin(), b.end()) - b.begin();
        const auto x = normalizer(a), y = normalizer(b);
        double kl = 0;
        for (std::size_t i = 0; i < vocab; ++i) {
            double p = a[i] - x;
            kl += std::exp(p) * (p - (b[i] - y));
        }
        mean += kl / n;
        worst = std::max(worst, kl);
        if (pos + 1 < n) {
            cpu_loss += x - a[ids[pos + 1]];
            gpu_loss += y - b[ids[pos + 1]];
        }
    }
    std::cout << std::setprecision(9) << "cpu_vs_hip positions=" << n
              << " same_top=" << same << " mean_kl=" << mean << " max_kl=" << worst
              << " cpu_ppl=" << std::exp(cpu_loss / (n - 1))
              << " hip_ppl=" << std::exp(gpu_loss / (n - 1)) << std::endl;
}

static int run(const char *model_path, const char *draft_path, const char *input) {
    insist(available_ram() >= 42 * 1024 * MiB, "need 42 GiB available for the test and reserve");
    std::ifstream in(input);
    Ids ids;
    for (std::int32_t t; in >> t;) {
        insist(t >= 0 && t < 202048 && ids.size() < 512, "expected up to 512 Glimmer token IDs");
        ids.push_back(t);
    }
    insist(in.eof() && ids.size() >= 16, "expected 16..512 token IDs in a text file");
    std::string error;
    auto model = mg::ModelWeights::Open(model_path, &error);
    insist(bool(model), error);
    const auto vocab = model->config.vocab_size;
    insist(vocab == 202048 && model->config.num_layers == 52, "expected a Glimmer 1.5 30B model");
    auto draft = mg::DraftWeights::Open(draft_path, model->config, &error);
    insist(bool(draft), error);
    const auto gpu = mg::rocm::DeviceModel::Upload(*model, &error);
    insist(bool(gpu), error);
    const auto assistant = mg::rocm::DraftModel::Upload(*draft, &error);
    insist(bool(assistant), error);
    draft.reset();
    const auto n = static_cast<std::uint32_t>(ids.size());
    mg::rocm::Executor single(*gpu, 16, 16, n);
    mg::rocm::Executor assisted(*gpu, 16, 16, n, assistant.get());
    const auto cache = assisted.CreateCache(n, &error);
    insist(bool(cache), error);
    Logits control;
    control.reserve(std::size_t(n) * vocab);
    Logits block;
    auto measure = [&](auto &exec, std::uint32_t width, bool first) {
        check_hip(hipMemset(cache->allocation, first ? 0 : 0x7a, cache->bytes));
        std::size_t changed = 0;
        for (std::uint32_t pos = 0; pos < n; pos += width) {
            const auto num = std::min(n - pos, width);
            exec.Forward(*cache, std::span(ids).subspan(pos, num), pos, num);
            exec.ReadLogits(&block);
            insist(block.size() == std::size_t(num) * vocab, "wrong verification shape");
            if (first) control.insert(control.end(), block.begin(), block.end());
            else for (std::size_t i = 0; i < num; ++i) {
                changed += std::memcmp(control.data() + (pos + i) * vocab, block.data() + i * vocab,
                                       vocab * sizeof(float)) != 0;
            }
        }
        std::cout << "hip width=" << width << " assistant=" << (&exec == &assisted)
                  << " rows=" << n << " changed=" << changed << " control=" << first << std::endl;
        insist(!changed, "GPU verification differs from single-token decode");
    };
    measure(single, 1, true);
    for (auto width : {1u, 2u, 5u, 13u, 16u}) {
        if (width > 1) measure(single, width, false);
        measure(assisted, width, false);
    }
    const auto reference = mg::ReferenceLogits(*model, ids, {});
    log_digest("native", control);
    log_digest("cpu", reference);
    compare(ids, vocab, reference, control);
    return 0;
}
} // namespace strata::muse

int main(int argc, char **argv) {
    try {
        if (argc != 4) throw std::invalid_argument("usage: muse_numerics INT4 INT4-assistant input.ids");
        return strata::muse::run(argv[1], argv[2], argv[3]);
    } catch (const std::exception &e) {
        std::cerr << "muse_numerics: " << e.what() << '\n';
        return 1;
    }
}
