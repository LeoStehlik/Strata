// Real-weight comparison on a common prefix. Keep the unmodified next-token
// distribution for each position, then compare the mixed path on the same IDs.
#include <openssl/sha.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>

#include "a4/calibration.hpp"
#include "a4/state.hpp"
#include "prefix.hpp"

namespace strata::muse {
namespace mix = mg::rocm::split;

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

template <class T>
std::string hash(const std::vector<T>& data) {
  unsigned char digest[SHA256_DIGEST_LENGTH];
  require(SHA256(reinterpret_cast<const unsigned char*>(data.data()),
                 data.size() * sizeof(T), digest) != nullptr,
          "digest failure");
  std::ostringstream s;
  for (unsigned char b : digest)
    s << std::hex << std::setfill('0') << std::setw(2) << unsigned(b);
  return s.str();
}

constexpr unsigned positions = 256;
void report(const Ids& ids, const std::vector<float>& base,
            const std::vector<float>& trial, unsigned vocab) {
  require(base.size() == std::size_t(positions) * vocab &&
              trial.size() == base.size(),
          "wrong output size");
  std::array<double, positions> kl{}, nll{}, nll_trial{}, loss{};
  unsigned agreed = 0, confident = 0, matched = 0;
#pragma omp parallel for reduction(+ : agreed, confident, matched)
  for (unsigned t = 0; t < positions; t++) {
    auto p = base.data() + t * vocab, q = trial.data() + t * vocab;
    auto i = std::max_element(p, p + vocab) - p,
         j = std::max_element(q, q + vocab) - q;
    double sp = 0, sq = 0, d = 0;
    for (unsigned k = 0; k < vocab; k++) {
      double a = double(p[k]) - p[i], b = double(q[k]) - q[j];
      double mass = std::exp(a);
      sp += mass;
      sq += std::exp(b);
      d += mass * (a - b);
    }
    kl[t] = d / sp + std::log(sq / sp);
    agreed += i == j;
    loss[t] = double(p[i]) - p[j];
    if (1. / sp > 0.8) {
      ++confident;
      matched += i == j;
    }
    if (t + 1 < positions) {
      auto id = ids[ids.size() - positions + t + 1];
      nll[t] = std::log(sp) + p[i] - p[id];
      nll_trial[t] = std::log(sq) + q[j] - q[id];
    }
  }
  auto sum = [](const auto& a) {
    auto n = std::accumulate(a.begin(), a.end(), 0.);
    require(std::isfinite(n), "nonfinite scores");
    return n;
  };
  std::cout << std::setprecision(12) << "{\"tokens\":" << ids.size()
            << ",\"prefix_id\":\"" << hash(ids) << "\",\"reference_sha256\":\""
            << hash(base) << "\",\"candidate_sha256\":\"" << hash(trial)
            << "\",\"positions\":" << positions << ",\"top1\":" << agreed
            << ",\"confident\":" << confident
            << ",\"matched_confident\":" << matched << ",\"kl_sum\":" << sum(kl)
            << ",\"max_loss\":" << *std::max_element(loss.begin(), loss.end())
            << ",\"nll_items\":" << positions - 1
            << ",\"base_nll\":" << sum(nll)
            << ",\"candidate_nll\":" << sum(nll_trial) << "}" << std::endl;
}

int compare(int argc, char** argv) {
  if (argc < 5)
    throw std::invalid_argument(
        "usage: muse_a4_compare INT4 INT4-assistant PROFILE FILE.ids ...");
  const auto mask = mix::profile(argv[3]);
  require(available_ram() >= 42 * 1024 * MiB, "need 42 GiB free");
  std::string error;
  auto model = mg::ModelWeights::Open(argv[1], &error);
  require(bool(model), error);
  const auto vocab = model->config.vocab_size;
  require(vocab == 202048 && model->config.num_layers == 52,
          "expected Glimmer 1.5 30B");
  auto draft = mg::DraftWeights::Open(argv[2], model->config, &error);
  require(bool(draft), error);
  auto gpu = mg::rocm::DeviceModel::Upload(*model, &error);
  require(bool(gpu), error);
  auto assistant = mg::rocm::DraftModel::Upload(*draft, &error);
  require(bool(assistant), error);
  model.reset();
  draft.reset();

  mix::State state(*gpu, mask);
  mg::rocm::Executor exec(*gpu, 2048, positions, 16384, assistant.get());
  auto cache = exec.CreateCache(16384, &error);
  require(bool(cache), error);
  if (mask) {
    exec.Forward(*cache, mix::calibration, 0, 1);
    exec.Synchronize();
  }
  state.finish_calibration();
  for (int n = 4; n < argc; ++n) {
    Ids ids;
    std::ifstream in(argv[n]);
    for (std::int32_t id; in >> id;) {
      require(id >= 0 && unsigned(id) < vocab && ids.size() < 16384,
              "invalid ID or too many IDs");
      ids.push_back(id);
    }
    require(in.eof() && ids.size() >= 512 && ids.size() % positions == 0,
            "need 512 to 16384 token IDs in multiples of 256");
    auto run = [&](std::size_t boundary) {
      check_hip(hipMemset(cache->allocation, 0, cache->bytes));
      check_hip(hipDeviceSynchronize());
      for (std::size_t at = 0; at < ids.size();) {
        state.enabled = at < boundary;
        const auto end =
            std::min(at + 2048, state.enabled ? boundary : ids.size());
        exec.Forward(*cache, std::span(ids).subspan(at, end - at), at,
                     end == ids.size() ? positions : 0);
        at = end;
      }
      state.enabled = false;
      std::vector<float> logits;
      exec.ReadLogits(&logits);
      return logits;
    };
    auto base = run(0);
    auto candidate = run(mix::boundary(ids.size()));
    if (!mask)
      require(hash(base) == hash(candidate),
              "split-only control changed logits");
    report(ids, base, candidate, vocab);
  }
  return 0;
}
}  // namespace strata::muse

int main(int argc, char** argv) {
  try {
    return strata::muse::compare(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
