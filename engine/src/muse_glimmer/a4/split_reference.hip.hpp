// Original R4 encoding. Keep this after PackResidual in the worker
// so switching both R5 options off also restores the R4 kernel order.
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
