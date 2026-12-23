// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chibi_asr/chibi_asr.h"

#include <vector>

namespace chibi_asr {
namespace detail {

void build_hann_window(int window, std::vector<float> &out);
void build_mel_filters(const Config &cfg, std::vector<float> &out);  // [n_fft/2+1, n_mels]

// Compute normalized log-mel spectrogram: samples[n_samples] -> out[T_mel, n_mels]
int compute_log_mel(const float *samples, int n_samples, const Config &cfg,
                    const float *hann_win, const float *mel_fb,
                    const float *mean, const float *std_dev,
                    float *out);

}  // namespace detail
}  // namespace chibi_asr
