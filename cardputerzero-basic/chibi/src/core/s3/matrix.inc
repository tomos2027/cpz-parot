// SPDX-License-Identifier: Apache-2.0
// Lossless representation of the existing GELU lookup. Values beyond
// the positive edge pass through the original float buffer unchanged.
float geluPeak[2][F];
inline uint16_t *geluRow(int t) {
    constexpr int slots = ExtraBytes / (640 * sizeof(uint16_t));
    if (t < slots * 2 && extra[t & 1])
        return reinterpret_cast<uint16_t *>(extra[t & 1]) + (t / 2) * 640;
    // Only the token encoder uses GELU in this distilled graph.
    static_assert(MaxTokens*640<=F*Hop);
    return reinterpret_cast<uint16_t*>(s->pcm)+t*640;
}
// Each core quantizes half the rows. Both cores can then use both sets of
// activations while streaming disjoint, contiguous weight ranges from flash.
// Wide projections trade output columns for more resident input rows.
// For 640 and 1024 features a pair of tiles can hold 128 and 80 rows.
template <int K> inline auto &matrixTile(int core) {
    if constexpr (K == 640 || K == 1024)
        return local[core]->projection;
    else
        return local[core]->fc;
}
template <int K, Mode mode, class Source> void mappedDense(Source inputRow, float *y, int n, Dense d) {
    constexpr int rowsPerCore = std::min(256, int(sizeof(matrixTile<K>(0).x) / K));
    constexpr int cols = (sizeof(matrixTile<K>(0).weights) / K) & ~7;
    const float *b = fp(d.b), *scale = fp(d.scale);
    for (int base = 0; base < n; base += 2 * rowsPerCore) {
        const int count = std::min(2 * rowsPerCore, n - base);
        both([&](int core) {
            auto &tile = matrixTile<K>(core);
            const int first = count * core / 2, last = count * (core + 1) / 2;
            for (int t = first; t < last; t++)
                tile.scales[t - first] = inputRow(base + t, tile.x + (t - first) * K);
        });
        both([&](int core) {
            const int mid = (d.out / 2 + 3) & ~7;
            const int end = core ? d.out : mid;
            auto *weights = matrixTile<K>(core).weights;
            for (int j0 = core ? mid : 0; j0 < end; j0 += cols) {
                const int width = std::min(cols, end - j0);
                // Fetch each scale and bias once, outside the hot dot loop.
                float bias[cols], gain[cols];
                memcpy(bias, b + j0, width * sizeof(float));
                memcpy(gain, scale + j0, width * sizeof(float));
                copyAligned(weights, model + d.w + j0 * K, width * K);
                for (int half = 0; half < 2; ++half) {
                    const auto &in = matrixTile<K>(half);
                    const int first = count * half / 2, last = count * (half + 1) / 2;
                    for (int t = first; t < last; t++) {
                        auto *dst = y + (base + t) * d.out + j0;
                        float peak = 1e-8f;
                        uint16_t *codes = nullptr;
                        if constexpr (mode == PackedGelu) {
                            codes = geluRow(base + t) + j0;
                            if (j0 != (core ? mid : 0))
                                peak = geluPeak[core][base + t];
                        }
                        const float a = in.scales[t - first];
                        const auto *input = in.x + (t - first) * K;
#pragma GCC unroll 2
                        for (int j = 0; j < width; ++j) {
                            const int v = dot<K>(input, weights + j * K);
                            float z = bias[j] + float(v) * (a * gain[j]);
                            if constexpr (mode == PackedGelu) {
                                if (z >= 5.f) {
                                    codes[j] = 1026;
                                    dst[j] = z;
                                } else if (z <= -5.f) {
                                    codes[j] = 1025;
                                    continue;
                                } else {
                                    int k = nearest(z * 100) + 512;
                                    codes[j] = k;
                                    z = gelus[k];
                                }
                                peak = std::max(peak, fabsf(z));
                                continue;
                            } else if constexpr (mode == Gelu)
                                z = gelu(z);
                            if constexpr (mode == Relu)
                                z = std::max(z, 0.f);
                            if constexpr (mode == Add)
                                z += dst[j];
                            dst[j] = z;
                        }
                        if constexpr (mode == PackedGelu)
                            geluPeak[core][base + t] = peak;
                    }
                }
            }
        });
    }
}
