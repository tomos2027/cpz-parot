// SPDX-License-Identifier: Apache-2.0
// Decoder distilled from the selected Full teacher. The five W8A8 layers use the
// same dot products as TTS. Weights, bias and scale are contiguous.
constexpr Dense decoderLayer(int start, int k, int width) {
    return {start, start + k * width, start + (k + 4) * width, k, width};
}
constexpr int after(Dense d) { return (d.scale + d.out * 4 + 15) & ~15; }
constexpr Dense hqProject = decoderLayer(0, C, 256);
constexpr Dense hqA = decoderLayer(after(hqProject), 272, 288);
constexpr Dense hqB = decoderLayer(after(hqA), 288, 288);
constexpr Dense hqC = decoderLayer(after(hqB), 288, 256);
constexpr Dense hqPredict = decoderLayer(after(hqC), 256, 135);
static_assert(after(hqPredict) == 328512);
#include "pitch.inc"
#ifndef ESP_PLATFORM
#ifdef CHIBI_CIRCLE
// Shared with chibi_bridge.cpp (loaded from the SD card before
// chibi::init); C linkage matches its extern "C" declaration.
// extern "C" block (not a per-symbol extern) so this stays a
// definition - a bare extern would only declare it in C++.
extern "C" {
alignas(128) int8_t chibi_decoder[after(f0Out)];
}
#else
alignas(128) int8_t chibi_decoder[after(f0Out)];
#endif
#endif

// Contextual phone features are computed once per invocation. The wide
// decoder ping-pongs between two halves of the existing 640-channel scratch.
void decode(int n, const int *id, const int *counts, int *reduced, int &frames, int64_t &predicted) {
    auto saved = model;
    constexpr int current = 128, side = 64, width = current + 2 * side;
    float *input = s->wide;
    float *next = s->wide + F * 320;
    static_assert(MaxTokens * width <= (F + 6) * C);
#ifdef CHIBI_MAPPED
    model = chibi_decoder;
#else
    model = packedDecoder;
#endif
    dense<C, Set>(s->enc, s->tmp, n, hqProject);
    int left = 0, at = 0;
    for (int i = 0; i < n; i++) {
        int k = counts[i], m = std::min(k, id[i] < 8 ? 4 : 7);
        reduced[i] = m;
        if (!k)
            continue;
        int right = i + 1;
        while (right < n && !counts[right])
            right++;
        right = std::min(right, n - 1);
        for (int j = 0; j < m; j++, at++) {
            float *x = input + (width + 16) * at;
            memcpy(x, s->tmp + i * width, current * sizeof(float));
            memcpy(x + current, s->tmp + left * width + current, side * sizeof(float));
            memcpy(x + current + side, s->tmp + right * width + current + side, side * sizeof(float));
            int t = m == 1 ? 0 : (j * (k - 1) + (m - 1) / 2) / (m - 1);
            float r = (t + .5f) / k;
            float extra[] = {r * 2 - 1,
                             4 * r * (1 - r),
                             log1pf(k) - 2,
                             1 - std::min(t, 4) * .25f,
                             1 - std::min(k - 1 - t, 4) * .25f,
                             float(t == 0),
                             float(t == k - 1),
                             float(id[i] < 8),
                             float(id[i] >= 8 && id[i] <= 12),
                             float(id[i] >= 18),
                             float(id[i] == 1),
                             float(id[i] == 2),
                             float(id[i] == 35),
                             cosf(3.14159265f * r),
                             sinf(6.28318531f * r),
                             cosf(6.28318531f * r)};
            for (int h = 0; h < 16; h++)
                x[width + h] = 2 * extra[h];
        }
        left = i;
    }
    frames = at;
    dense<272, Gelu>(input, next, at, hqA);
    predicted = now();
    dense<288, Gelu>(next, input, at, hqB);
    dense<288, Gelu>(input, next, at, hqC);
    dense<256, Set>(next, input, at, hqPredict);
    for (int i = 0; i < at; i++) {
        const float *v = s->wide + i * 135;
        s->pitch[i] = std::clamp(400 * fastExp(v[0]), 50.f, 1100.f);
        memcpy(s->h + i * 98, v + 1, 98 * 4);
        memcpy(s->g + i * 36, v + 99, 36 * 4);
    }
#ifndef CHIBI_PITCH_PREP
    refinePitch(n, id, counts, reduced);
#endif
    model = saved;
}
