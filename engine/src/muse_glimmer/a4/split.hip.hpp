// Mixed projection encoding shared by the HIP worker and its GPU checks.
// Include inside the implementation namespace, with WaveMax in scope.
__device__ __forceinline__ float reduce_sum(float p) {
#pragma unroll
  for (int d = 16; d; d /= 2) p += __shfl_xor(p, d, 32);
  return p;
}

__device__ __forceinline__ int from_input(const uint2& w, int i) {
  return int(static_cast<int8_t>(((i & 1) ? w.y : w.x) >> (8 * (i / 2))));
}

#if !defined(STRATA_MUSE_GFX1151_SPLIT) || defined(STRATA_MUSE_COMPARE_SPLIT)
// One wave serves one (token, group) pair. Use the sign that puts the
// largest unprotected magnitude on the wider side of the signed nibble.
// Choose the step minimizing squared error among unit, safe, rounded
// and twice-refined estimates. Protected codes have a second nibble.
// The reconstructed integer is signed(low) + 16 * signed(high).
__global__ __launch_bounds__(256) void SplitChannels(
    const uint2* in, uint32_t* low, uint4* high, float2* meta,
    const unsigned char* channels, const unsigned char* hot, int total,
    int ng) {
  constexpr float clip = 0.93f;
  int tid = blockIdx.x * 256 + threadIdx.x, g = tid / 32, l = tid % 32;
  if (g >= total) return;
  auto word = in[tid];
  const int off = g % ng;
  auto map = reinterpret_cast<const uint2*>(hot)[off * 32 + l];
  int x[8];
  bool protect[8];
  float pos = 0, neg = 0, coldpos = 0, coldneg = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    int z = from_input(word, i);
    x[i] = z;
    protect[i] = ((i < 4 ? map.x : map.y) >> (8 * (i & 3))) & 1;
    pos = fmaxf(pos, z);
    neg = fmaxf(neg, -z);
    if (!protect[i]) {
      coldpos = fmaxf(coldpos, z);
      coldneg = fmaxf(coldneg, -z);
    }
  }
  pos = WaveMax(pos);
  neg = WaveMax(neg);
  coldpos = WaveMax(coldpos);
  coldneg = WaveMax(coldneg);

  const float maxall = fmaxf(neg, pos);
  const float minscale = fmaxf(1.f, maxall / 130.f);
  float unit = 1.f;
  float score = INFINITY;
  {
    float sign = coldpos > coldneg ? -1.f : 1.f;
    float peak = fmaxf((sign < 0 ? coldpos : coldneg) / 8.f,
                       (sign < 0 ? coldneg : coldpos) / 7.f);
    float smin = fmaxf(1.f, (sign < 0 ? neg : pos) / 119.f);
    auto evaluate = [&](float v) {
      float err = 0.f;
      const float inv = 1.f / v;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float z = x[i], h = protect[i] ? 119.f : 7.f;
        float y = fminf(h, fmaxf(protect[i] ? -136.f : -8.f, rintf(z * inv)));
        float res = fmaf(v, y, -z);
        err = fmaf(res, res, err);
      }
      err = reduce_sum(err);
      if (err < score) {
        score = err;
        unit = v;
      }
    };
    float initial = fmaxf(minscale, peak * clip);
    if (peak <= 1.f && smin <= 1.f)
      unit = sign;
    else {
      evaluate(sign);
      if (smin > 1.f) evaluate(sign * smin);
      if (initial >= 1.5f) evaluate(sign * roundf(initial));
      {
        float step = initial;
        for (int z = 0; z < 2; z++) {
          float dot = 0.f, sq = 0.f;
          float inv = sign / step;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            float a =
                fminf(protect[i] ? 119.f : 7.f,
                      fmaxf(protect[i] ? -136.f : -8.f, rintf(x[i] * inv)));
            if (!protect[i]) {
              dot += float(x[i]) * sign * a;
              sq += a * a;
            }
          }
          step = fmaxf(1.f, reduce_sum(dot) / fmaxf(1.f, reduce_sum(sq)));
        }
        if (step > 1.f) evaluate(sign * step);
      }
    }
  }
  int sum = 0;
  unsigned dst = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    int a = protect[i] ? 136 : 8, b = protect[i] ? 119 : 7;
    int z = int(fminf(b, fmaxf(-a, rintf(x[i] / unit))));
    sum += z;
    dst |= (unsigned(z) & 15u) << (4 * i);
  }
  low[tid] = dst;
  // Gather the 32 residuals using a shuffle from the original wave.
  int idx = channels[off * 32 + l];
  int src = __shfl(word.x, idx >> 3, 32), src2 = __shfl(word.y, idx >> 3, 32);
  int raw = from_input(make_uint2(unsigned(src), unsigned(src2)), idx % 8);
  int hz = min(119, max(-136, int(rintf(raw / unit))));
  unsigned bits = (unsigned((hz + 8) >> 4) & 15u) << (4 * (l & 7));
#pragma unroll
  for (int j = 4; j > 0; j >>= 1) bits |= __shfl_xor(bits, j, 32);
  if ((l % 8) == 0) reinterpret_cast<unsigned*>(high)[g * 4 + (l / 8)] = bits;
  float tot = reduce_sum(float(sum));
  if (!l) meta[g] = make_float2(unit, tot * unit);
}
#endif

#if defined(STRATA_MUSE_GFX1151_SPLIT) || defined(STRATA_MUSE_COMPARE_SPLIT)
// One lane owns eight signed bytes of a 256-column group. Fold the
// orientation into the integers before searching for a positive step.
// Under round-to-nearest-even, changing both signs mirrors each residual
// exactly. The search order, strict comparison and FP32 sums stay fixed.
__global__ __launch_bounds__(128) void EncodeChannels(
    const uint2* in, std::uint32_t* low, uint4* high, float2* meta,
    const unsigned char* channels, const unsigned char* hot, int total,
    int ng) {
  const int tid = blockIdx.x * 128 + threadIdx.x;
  const int g = tid / 32, lane = tid % 32;
  if (g >= total) return;
  const auto word = in[tid];
  const int off = g % ng;
  const auto map = reinterpret_cast<const uint2*>(hot)[off * 32 + lane];
  int x[8];
  bool protect[8];
  // Two signed halfwords travel in one shuffle. Widen before negating
  // so even the most negative input is representable in both directions.
  using Pair = short __attribute__((ext_vector_type(2)));
  Pair cold{0, 0};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x[i] = from_input(word, i);
    protect[i] = ((i < 4 ? map.x : map.y) >> (8 * (i & 3))) & 1;
    const short v = protect[i] ? 0 : x[i];
    cold = __builtin_elementwise_max(cold, Pair{v, short(-v)});
  }
#pragma unroll
  for (int d = 16; d; d /= 2) {
    const int peer = __shfl_xor(__builtin_bit_cast(int, cold), d, 32);
    cold = __builtin_elementwise_max(cold, __builtin_bit_cast(Pair, peer));
  }
  const float pos = cold[0], neg = cold[1];
  const float sign = pos > neg ? -1.f : 1.f;
  const float peak = fmaxf((sign < 0 ? pos : neg) / 8.f,
                           (sign < 0 ? neg : pos) / 7.f);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] = sign < 0 ? -x[i] : x[i];
  float high_max = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) high_max = fmaxf(high_max, float(x[i]));
  const float safe = fmaxf(1.f, WaveMax(high_max) / 119.f);
  float unit = 1.f;
  if (peak > 1.f || safe > 1.f) {
    float score = INFINITY;
    const auto evaluate = [&](float v) {
      float err = 0.f;
      const float inv = 1.f / v;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float z = x[i], h = protect[i] ? 119.f : 7.f;
        const float y =
            fminf(h, fmaxf(protect[i] ? -136.f : -8.f, rintf(z * inv)));
        const float res = fmaf(v, y, -z);
        err = fmaf(res, res, err);
      }
      err = reduce_sum(err);
      if (err < score) {
        score = err;
        unit = v;
      }
    };
    // The original lower bound max(1, max_abs / 130) is exactly one
    // because every input comes from a signed byte.
    const float initial = fmaxf(1.f, peak * 0.93f);
    evaluate(1.f);
    if (safe > 1.f) evaluate(safe);
    if (initial >= 1.5f) evaluate(roundf(initial));
    float step = initial;
    for (int iteration = 0; iteration < 2; ++iteration) {
      float dot = 0.f, sq = 0.f;
      const float inv = 1.f / step;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a =
            protect[i] ? 0.f : fminf(7.f, fmaxf(-8.f, rintf(x[i] * inv)));
        dot += float(x[i]) * a;
        sq += a * a;
      }
      step = fmaxf(1.f, reduce_sum(dot) / fmaxf(1.f, reduce_sum(sq)));
    }
    if (step > 1.f) evaluate(step);
  }

  // The actual codes still use division, including at rounding ties.
  // Compute both nibbles from the very same rounded integer.
  float rounded[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) rounded[i] = float(x[i]);
  if (unit != 1.f) {
#pragma unroll
    for (int i = 0; i < 8; ++i) rounded[i] = rintf(rounded[i] / unit);
  }
  int sum = 0;
  unsigned lower = 0, upper = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int z = min(protect[i] ? 119 : 7,
                      max(protect[i] ? -136 : -8, int(rounded[i])));
    sum += z;
    lower |= (unsigned(z) & 15u) << (4 * i);
    upper |= ((unsigned(z + 8) >> 4) & 15u) << (4 * i);
  }
  low[tid] = lower;
  const int idx = channels[off * 32 + lane];
  const unsigned got = __shfl(upper, idx >> 3, 32);
  unsigned bits = ((got >> ((idx & 7) * 4)) & 15u) << (4 * (lane & 7));
#pragma unroll
  for (int j = 4; j > 0; j >>= 1) bits |= __shfl_xor(bits, j, 32);
  if ((lane % 8) == 0)
    reinterpret_cast<unsigned*>(high)[g * 4 + lane / 8] = bits;
  const float total_sum = reduce_sum(float(sum));
  if (!lane) meta[g] = make_float2(sign * unit, total_sum * (sign * unit));
}
#endif
