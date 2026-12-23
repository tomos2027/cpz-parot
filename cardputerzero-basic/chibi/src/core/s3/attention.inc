// SPDX-License-Identifier: Apache-2.0
// Stream the three 48-wide projections for each head independently. The
// values no longer need a strided pass over a [frames,576] PSRAM buffer.
template<bool extended> inline auto &headBuffer(int core) {
    if constexpr (extended)
        return local[core]->extended;
    else
        return local[core]->compact;
}
template<bool extended> inline int8_t *headInput(int t) {
    if constexpr (extended)
        return extra[t & 1] + (t / 2) * C;
    else
        return local[t & 1]->compact.x[t / 2];
}
template<bool extended> void compactAttention(const float *input, int n, Pair normalization, Dense d) {
    both([&](int core) {
        auto &a = headBuffer<extended>(core);
        float row[C];
        for (int t = core; t < n; t += 2) {
            norm<C>(input + t * C, row, normalization);
            a.scales[t] = quantize(row, headInput<extended>(t), C);
        }
    });
    both([&](int core) {
        auto &a = headBuffer<extended>(core);
        const auto *bias = fp(d.b), *scales = fp(d.scale);
        for (int h = core; h < 4; h += 2) {
            // V first. Once quantized, the float storage is free for Q and K.
            for (int p = 2; p >= 0; --p) {
                const int column = p * C + h * 48;
                copyAligned(a.weights[0], model + d.w + column * C, sizeof a.weights);
                constexpr int valueCols = extended ? 24 : 48;
                const int width = p == 2 ? valueCols : 48;
                for (int base = 0; base < 48; base += width) {
                    float peak[48] = {};
                    for (int t = 0; t < n; ++t) {
                        const auto &src = headBuffer<extended>(t & 1);
                        float v[48];
                        for (int j = 0; j < width; ++j) {
                            const int sum = dot<C>(headInput<extended>(t), a.weights[base + j]);
                            v[j] = bias[column + base + j] + float(sum) * (src.scales[t] * scales[column + base + j]);
                        }
                        if (p == 2) {
                            for (int j = 0; j < width; ++j) {
                                a.stage.values[t][j] = v[j];
                                peak[j] = std::max(peak[j], fabsf(v[j]));
                            }
                        } else {
                            for (int j = 0; j < 48; j += 2) {
                                float c = s->rot[t][j], sn = s->rot[t][j + 1];
                                float r = v[j] * c - v[j + 1] * sn;
                                v[j + 1] = v[j] * sn + v[j + 1] * c;
                                v[j] = r;
                            }
                            if (p)
                                a.ks[t] = quantize(v, a.stage.rotated.k[t], 48);
                            else
                                a.qs[t] = quantize(v, a.stage.rotated.q[t], 48) * (1.f / sqrtf(48.f));
                        }
                    }
                    if (p == 2) {
                        for (int j = 0; j < width; ++j) {
                            float f = 127 / std::max(peak[j], 1e-8f);
                            a.vs[base + j] = 1 / f;
                            for (int t = 0; t < n; ++t)
                                a.v[base + j][t] = nearest(a.stage.values[t][j] * f);
                            memset(a.v[base + j] + n, 0, ((n + 31) & ~31) - n);
                        }
                    }
                }
            }
            mixHead(h, n, a, a.stage.rotated);
        }
    });
}
