// SPDX-License-Identifier: Apache-2.0
// Share a flash row across the active tokens in each 8-row SRAM tile.
// The input buffer (tile.relu or s->wide) is disjoint from this scratch.
// Only integer sums are regrouped. 1024*127*127 fits in int32_t.
void sharedDown(int core, float *dst, const float *input, int n, Dense down) {
    auto &tile = local[core]->fc;
    auto &work = tile.sharedDown;
    const float *bias = fp(down.b), *scale = fp(down.scale);
    for (int first = 0; first < n; first += 8) {
        int count = std::min(n - first, 8);
        for (int t = 0; t < count; ++t)
            tile.scales[t] = quantize(input + (first + t) * 1024, work.q[t], 1024);
        memset(work.sum, 0, count * sizeof(work.sum[0]));
        for (int k = 0; k < 1024; ++k) {
            const int8_t *row = model + down.w + k * D;
            bool resident = false;
            for (int t = 0; t < count; ++t) {
                int v = work.q[t][k];
                if (!v) continue;
                if (!resident) {
                    copyAligned(work.row, row, D);
                    resident = true;
                }
#pragma GCC unroll 8
                for (int j = 0; j < D; ++j)
                    work.sum[t][j] += v * work.row[j];
            }
        }
        for (int t = 0; t < count; ++t) {
            float *out = dst + (first + t) * D;
            float a = tile.scales[t];
            for (int j = 0; j < D; ++j)
                out[j] += bias[j] + float(work.sum[t][j]) * (a * scale[j]);
        }
    }
}
// SPDX-License-Identifier: Apache-2.0
// The input here is either an encoder character or an accent mora, never
// one of the longer CTC slot sequences. Both projections keep all channels.
void projectActive(float *state, const float *temp, int n, Dense up, Dense down) {
    constexpr int batch = sizeof(local[0]->fc.x) / (1024 * sizeof(float));
    if (n > 2 * batch) {
        dense<D, Relu>(temp, s->wide, n, up);
        both([&](int core) {
            int first = n * core / 2, last = n * (core+1) / 2;
            sharedDown(core, state + first*D, s->wide + first*1024, last-first, down);
        });
        return;
    }
    for (int base = 0; base < n; base += 2 * batch) {
        const int count = std::min(2 * batch, n - base);
        // Keep the intermediate ReLUs in SRAM. The weights buffer doubles
        // as quantized input after each flash block has been processed.
        both([&](int core) {
            auto &tile = local[core]->fc;
            const int first = count * core / 2, last = count * (core + 1) / 2;
            for (int t = first; t < last; t++)
                tile.scales[t - first] = quantize(temp + (base + t) * D, tile.weights + (t - first) * D, D);
        });
        both([&](int core) {
            auto *weights = local[core]->fc.weights + batch * D;
            const int end = (core + 1) * 512;
            for (int j0 = core * 512; j0 < end; j0 += 64) {
                copyAligned(weights, model + up.w + j0 * D, 64 * D);
                for (int half = 0; half < 2; ++half) {
                    auto &tile = local[half]->fc;
                    const int m = (count + half) / 2;
                    for (int t = 0; t < m; ++t) {
                        auto *row = tile.relu[t] + j0;
                        const float a = tile.scales[t];
                        for (int j = 0; j < 64; ++j) {
                            int v = dot<D>(tile.weights + t * D, weights + j * D);
                            row[j] = std::max(0.f, fp(up.b)[j0 + j] + float(v) * (a * fp(up.scale)[j0 + j]));
                        }
                    }
                }
            }
        });
        both([&](int core) {
            int first = count * core / 2, last = count * (core+1) / 2;
            sharedDown(core, state + (base+first)*D, local[core]->fc.relu[0],
                       last-first, down);
        });
    }
}

// The full 92-class float readout exceeds the data cache. Preserve its
// accumulation order and first-index tie breaking, reusing each weight
// block across up to 32 slot rows per core.
void classifySlots(int n, const uint8_t *which, uint8_t *symbols, int offset=0) {
    both([&](int core) {
        auto &a = local[core]->classifier;
        const int end = (core + 1) * n / 2;
        for (int base = core * n / 2; base < end; base += 32) {
            int count = std::min(32, end - base);
            float best[32];
            for (int i = 0; i < count; ++i)
                norm<D>(s->state + (offset + base + i) * D, a.input[i], w::normRead);
            for (int first = 0; first < 92; first += 20) {
                int width = std::min(20, 92 - first);
                memcpy(a.weights, fp(w::logits.w) + first * D, width * D * sizeof(float));
                for (int i = 0; i < count; ++i) {
                    int t = base + i;
                    auto &label = symbols[which[t / Slots] * Slots + t % Slots];
                    for (int j = 0; j < width; ++j) {
                        float score = fp(w::logits.b)[first + j];
                        for (int k = 0; k < D; ++k)
                            score += a.input[i][k] * a.weights[j][k];
                        if (first + j == 0 || score > best[i]) {
                            best[i] = score;
                            label = first + j;
                        }
                    }
                }
            }
        }
    });
}
