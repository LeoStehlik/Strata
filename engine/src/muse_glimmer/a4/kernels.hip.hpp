// Derived from the packed GEMM in franzmoca/muse-glimmer-gufo-extension
// ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf (MIT). See LICENSE in this folder.
// Included only by the separate gfx1151 experimental translation unit,
// inside the implementation namespace, after the native GEMM definition.
using v2i = int __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float reduce_sum(float p) {
#pragma unroll
  for (int d = 16; d; d /= 2) p += __shfl_xor(p, d, 32);
  return p;
}

__device__ __forceinline__ int from_input(const uint2& w, int i) {
  return int(static_cast<int8_t>(((i & 1) ? w.y : w.x) >> (8 * (i / 2))));
}
// During fixed public calibration only, rank by activation energy
// beyond magnitude seven. Resolve ties by the original column number.
__global__ __launch_bounds__(256) void ChooseChannels(const uint2* in,
                                                      unsigned char* channels,
                                                      unsigned char* hot, int M,
                                                      int K) {
  const auto g = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float vals[256];
  float p = 0;
  constexpr int n = 256;
  for (int j = 0; j < n; ++j) {
    int row = j * M / n;
    auto x = in[(row * K + g) * 32 + tid / 8];
    float a = abs(from_input(x, tid % 8));
    float delta = fmaxf(a - 7.f, 0.f);
    p += delta * delta;
  }
  vals[tid] = p;
  __syncthreads();
  int rank = 0;
#pragma unroll 8
  for (int i = 0; i < 256; ++i)
    rank += (vals[i] > p || (vals[i] == p && i < tid));
  if (rank < 32) channels[g * 32 + rank] = tid;
  hot[g * 256 + tid] = rank < 32;
}
// Q4 weights consist of groups of 128 rows, each 256 columns.
// Gather 32 out of each 256 without extending or recoding the base weights.
__global__ __launch_bounds__(256) void PackResidual(Parts parts, uint4* packed,
                                                    const unsigned char* lut,
                                                    int cols) {
  int groups = cols / 256;
  int g = blockIdx.x % groups;
  int row = blockIdx.x / groups;
  PartRows w = FindRows(parts, row, cols);
  int x = threadIdx.x % 4;
  int r = threadIdx.x / 4;
  const auto* indices = lut + g * 32;
  uint2 index = *reinterpret_cast<const uint2*>(indices + 8 * x);
  const auto* code = reinterpret_cast<const unsigned*>(w.codes) + g * 128 * 32;
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    unsigned val = 0;
    int rr = r + b * 64;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      int pos = ((i < 4 ? index.x : index.y) >> (8 * (i % 4))) & 255;
      unsigned a = code[rr * 32 + pos / 8];
      val |= ((unsigned(a) >> (4 * (pos & 7))) & 15u) << (4 * i);
    }
    reinterpret_cast<unsigned*>(packed)[blockIdx.x * 512 + rr * 4 + x] = val;
  }
}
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
template <int kTokens, bool gated>
__launch_bounds__(kBlock) __global__
    void GemmKernel4(Parts parts, const uint4* __restrict__ x,
                     const float2* __restrict__ x_sums,
                     const uint4* __restrict__ hiw,
                     const uint4* __restrict__ hix,
                     const float* __restrict__ x_scales, int cols, int batch,
                     int row_blocks, int tok_blocks, int sweep) {
  constexpr int kStages = 4;  // 4 x 64 inputs per quantization group
  static_assert(kTokens == 128);
  static_assert(kRows <= kBlock && kTokens * kActChunks <= kBlock);
  constexpr int kTokTiles = kTokens / 32;
  constexpr int kPitch = gated ? 20 : 36;
  // Two pairs of 32-value tiles alternate. The fifth holds the residual.
  struct Inputs {
    v4i s_codes[5][kRows];
    v4i s_acts[5][kTokens];
    float2 s_scale[2][kRows];  // scale, scale * offset
    float2 s_sum[2][kTokens];
  };
  union Scratch {
    Inputs in;
    float out[kWaves][16][kPitch];
  };
  __shared__ Scratch shared;
  auto& s_codes = shared.in.s_codes;
  auto& s_acts = shared.in.s_acts;
  auto& s_scale = shared.in.s_scale;
  auto& s_sum = shared.in.s_sum;
  auto& s_out = shared.out;
  const int index = static_cast<int>(blockIdx.x);
  const int strip = index / (row_blocks * sweep);
  const int within = index - strip * row_blocks * sweep;
  const int width = min(sweep, tok_blocks - strip * sweep);
  const int block = within / width;
  PartRows w;
  if constexpr (gated) {
    // One logical block produces 64 FFN channels. The two 16-row
    // subtiles in each wave address matching rows in gate and up.
    // The original grouped layout on the device is unchanged.
    const std::size_t skip = std::size_t((block >> 1) * 128) * (cols / 256);
    const auto& p = parts.at[(threadIdx.x / 16) & 1];
    w = {p.codes + skip * 8,
         p.scale + skip,
         p.offset + skip,
         parts.at[0].y,
         19968,
         block * 64,
         128};
  } else {
    w = FindRows(parts, block, cols);
  }
  const int token0 = (strip * sweep + within % width) * kTokens;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const int wave = tid >> 5;
  const int wave_row = (wave >> 1) * kRowTiles * 16;
  const int wave_tok = (wave & 1) * kTokTiles * 16;
  const int groups = cols / 256;

  // This thread's share of the next stage. Rows past the end repeat the last
  // one; their results are not stored.
  const int code_row =
      gated ? (tid & 15) + ((tid >> 5 & 3) * 16) + ((block & 1) * 64)
            : min(tid & 127, w.tall - 1);
  const int act_row = min(token0 + (tid & 127), batch - 1);
  const int sum_row = min(token0 + (tid & (kTokens - 1)), batch - 1);
  // Use native vector registers for three prefetched stages. The HIP
  // uint4 wrapper placed these temporaries in scratch on gfx1151.
  v4u code[3];
  v4u act[3];
  v4u hotc, hota;
  int hotblk = block;
  if constexpr (gated) hotblk = (block >> 1) + ((tid >> 4) & 1) * (19968 / 128);
  unsigned short sc, ofs;
  float2 sum;
  const auto fetch = [&](int g, int minor, int idx) {
    code[idx] = __builtin_bit_cast(
        v4u,
        w.codes[(std::size_t(g) * 128 + code_row) * 8 + 2 * minor + tid / 128]);
    act[idx] = __builtin_bit_cast(
        v4u, x[act_row * (cols / 32) + g * 8 + 2 * minor + tid / 128]);
    if (minor == 0 && tid < 128) {
      hotc =
          __builtin_bit_cast(v4u, hiw[(hotblk * groups + g) * 128 + code_row]);
      hota = __builtin_bit_cast(v4u, hix[act_row * groups + g]);
      sc = w.scale[g * w.tall + code_row];
      ofs = w.offset[g * w.tall + code_row];
      sum = x_sums[std::size_t(sum_row) * groups + g];
    }
  };
  const auto commit = [&](int stage, int idx) {
    const int dest = (stage & 1) * 2 + (tid / 128);
    s_codes[dest][tid & 127] = __builtin_bit_cast(v4i, code[idx]);
    s_acts[dest][tid & 127] = __builtin_bit_cast(v4i, act[idx]);
    if (stage % kStages == 0) {
      if (tid < 128) {
        s_codes[4][tid] = __builtin_bit_cast(v4i, hotc);
        s_acts[4][tid] = __builtin_bit_cast(v4i, hota);
      }
      const int g = stage / kStages;
      if (tid < kRows)
        s_scale[g % 2][tid] = make_float2(Half(sc), Half(sc) * Half(ofs));
      if (tid < kTokens) s_sum[g % 2][tid] = sum;
    }
  };

  // A group accumulates at most 256 * 15 * 136 in magnitude.

  v8i acc[kRowTiles][kTokTiles];
  float total[kRowTiles][kTokTiles][8];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int l = 0; l < 8; ++l) total[i][j][l] = 0.0F;
    }
  }

  fetch(0, 0, 0);
  commit(0, 0);
#pragma unroll
  for (int i = 0; i < 3; ++i) fetch(0, i + 1, i);
  for (int chunk = 0; chunk < groups; ++chunk) {
#pragma unroll
    for (int step = 0; step < kStages; ++step) {
      const int stage = chunk * kStages + step;
      __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
      // Three register slots and one committed LDS tile cover the group.
      // At wrap, slot 0 receives the last pair of the next group. That
      // group visits pairs 0,3,1,2. Weight and activation always move
      // together, and the sum is integral until this group is complete.
      const int slot = step % 3;
      const int future = step + 1 + 3;
      // A speculative load at the final group must stay inside the
      // allocation. The extra values are never consumed.
      const int nextg = chunk + future / kStages;
      const int pos = future % kStages;
      if constexpr (gated) __builtin_amdgcn_sched_barrier(0);
      commit(stage + 1, slot);
      fetch(min(nextg, groups - 1), pos, slot);

      // Stage the narrow correction alongside the first 64 inputs.
      // Accumulate high bits first, rebase once, then add all eight
      // low-bit tiles using the same accumulator and double buffer.
      if (step == 0) {
        v2i a[kRowTiles][2];
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i) {
          v4i word = s_codes[4][wave_row + i * 16 + sub];
          a[i][0] = v2i{word.x, word.y};
          a[i][1] = v2i{word.z, word.w};
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int j = 0; j < kTokTiles; ++j) {
            const int token = wave_tok + j * 16 + sub;
            const auto q = s_acts[4][token];
            const v2i b{q[h * 2], q[h * 2 + 1]};
#pragma unroll
            for (int i = 0; i < kRowTiles; ++i) {
              acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
                  false, a[i][h], true, b, acc[i][j], false);
            }
          }
        }
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
          for (int j = 0; j < kTokTiles; ++j) acc[i][j] *= 16;
      }
#pragma unroll
      for (int slice = 0; slice < 2; ++slice) {
        v2i a[kRowTiles][2];
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i) {
          v4i word = s_codes[(stage & 1) * 2 + slice][wave_row + i * 16 + sub];
          a[i][0] = v2i{word.x, word.y};
          a[i][1] = v2i{word.z, word.w};
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int j = 0; j < kTokTiles; ++j) {
            const int token = wave_tok + j * 16 + sub;
            const auto q = s_acts[(stage & 1) * 2 + slice][token];
            const v2i b{q[h * 2], q[h * 2 + 1]};
#pragma unroll
            for (int i = 0; i < kRowTiles; ++i) {
              acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
                  false, a[i][h], true, b, acc[i][j], false);
            }
          }
        }
        if constexpr (!gated) __builtin_amdgcn_sched_barrier(0);
      }
      // Finish the WMMA group before the next stage or the scalar
      // scale/offset work. This is a compiler scheduling boundary only.
      __builtin_amdgcn_sched_barrier(0);
      if (stage % kStages == kStages - 1) {
        const int g = stage / kStages;
        // Element l of a lane is row 2 l + half, token `sub` of the tile.
        float2 token_sum[kTokTiles];
#pragma unroll
        for (int j = 0; j < kTokTiles; ++j)
          token_sum[j] = s_sum[g % 2][wave_tok + j * 16 + sub];
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const float2 s = s_scale[g % 2][wave_row + i * 16 + 2 * l + half];
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
              total[i][j][l] =
                  fmaf(static_cast<float>(acc[i][j][l]) * token_sum[j].x, s.x,
                       fmaf(token_sum[j].y, s.y, total[i][j][l]));
              acc[i][j][l] = 0;
            }
          }
        }
      }
    }
  }
  __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
  // Every wave gets a private transpose buffer after the last block
  // barrier. The gated path writes a single SwiGLU result per channel.
  // Keep the original division and expf evaluation order. Quantisation
  // still needs the maximum across the entire activation row.
  if constexpr (gated) {
    auto& out = s_out[wave];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      const int token = token0 + wave_tok + j * 16;
      const float x_scale = token + sub < batch ? x_scales[token + sub] : 0.0F;
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const float gate = total[0][j][l] * x_scale,
                    up = total[1][j][l] * x_scale;
        out[sub][2 * l + half] = gate / (1.0F + expf(-gate)) * up;
      }
      __builtin_amdgcn_wave_barrier();
      const int row = w.first + wave_row / 2 + (lane % 4) * 4;
#pragma unroll
      for (int t = 0; t < 16; t += 8) {
        const int local_token = t + lane / 4;
        if (token + local_token < batch)
          __builtin_memcpy(
              w.y + std::size_t(token + local_token) * w.rows + row,
              &out[local_token][(lane % 4) * 4], 16);
      }
      __builtin_amdgcn_wave_barrier();
    }
  } else {
    auto& out = s_out[wave];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      const int token = token0 + wave_tok + j * 16;
      const float x_scale = token + sub < batch ? x_scales[token + sub] : 0.0F;
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
        for (int l = 0; l < 8; ++l)
          out[sub][i * 16 + 2 * l + half] = total[i][j][l] * x_scale;
      }
      __builtin_amdgcn_wave_barrier();
      const int row = w.first + wave_row + lane;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        if (row < w.rows && token + t < batch)
          w.y[std::size_t(token + t) * w.rows + row] = out[t][lane];
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

template <bool gated>
bool TryMixed(const Parts& parts, const DeviceActivations& x, int cols,
              std::uint32_t rows, std::uint32_t blocks, hipStream_t stream,
              std::uint32_t sweep) {
  auto* state = split::current;
  if (!state || !(state->calibrating || state->enabled) || rows < 128)
    return false;
  auto it = state->banks.find(parts.at[0].codes);
  if (it == state->banks.end()) return false;
  auto& bank = it->second;
  if (bank.cols != cols || bank.blocks != static_cast<int>(blocks) ||
      bank.gated != gated || rows > split::State::max_rows || rows % 128)
    throw std::logic_error("unexpected split-activation geometry");
  const auto* in = reinterpret_cast<const uint2*>(x.codes);
  const int groups = cols / 256;
  if (state->calibrating) {
    if (bank.ready || rows != 512)
      throw std::logic_error("unexpected calibration pass");
    ChooseChannels<<<groups, 256, 0, stream>>>(in, bank.index, bank.selected,
                                               rows, groups);
    CheckLaunch("ChooseChannels");
    PackResidual<<<groups * blocks, 256, 0, stream>>>(parts, bank.weights,
                                                      bank.index, cols);
    CheckLaunch("PackResidual");
    bank.ready = true;
    // Feed the next layer the result of the original W4A8 operation.
    return false;
  }
  SplitChannels<<<(rows * groups + 7) / 8, 256, 0, stream>>>(
      in, reinterpret_cast<std::uint32_t*>(state->low), state->high,
      state->meta, bank.index, bank.selected, rows * groups, groups);
  CheckLaunch("SplitChannels");
  const auto tiles = rows / 128;
  GemmKernel4<128, gated><<<blocks * tiles, kThreads, 0, stream>>>(
      parts, state->low, state->meta, bank.weights, state->high, x.scale, cols,
      rows, blocks, tiles, std::min(sweep, tiles));
  CheckLaunch("GemmKernel4");
  return true;
}
