// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "voice.h"
namespace chibi {
constexpr int MaxFrames = 480, MaxTokens = 96, Rate = 24000, Hop = 256;
struct Result {
    int16_t *pcm;
    int samples;
    // Keshin2D mouth index per original 256-sample frame.
    uint8_t mouth[MaxFrames];
    int64_t elapsed, encoder, prosody, acoustic, vocoder, matrix, attention;
    float rtf() const { return samples ? elapsed * 0.024f / samples : 0; }
};
// Single caller. PCM and model storage must remain valid until playback ends.
bool init(const void *weights);
Result speak(const char *line, bool fast = true, bool distilled = false, bool reuseWeights = false);
void synthInit();
#if 1
void excite(int frames, const float *f0, float *source);
#ifdef CHIBI_MAPPED
void renderNoise(int frames, const float *params, float *source, float *out, float *scratch);
void renderVoiced(int frames, const float *params, const float *source, float *out, int from, int to, float *scratch);
#else
void renderNoise(int frames, const float *params, float *source, float *out);
void renderVoiced(int frames, const float *params, const float *source, float *out, int from, int to);
#endif
#endif
struct Complex {
    float r, i;
};
void filter(int branch, int frames, const float *params, const float *f0, float *out, float *source,
            bool fast, Complex *pair = nullptr);
} // namespace chibi
