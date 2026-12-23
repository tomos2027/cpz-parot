// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chibi_asr/chibi_asr.h"

#include <utility>
#include <vector>

namespace chibi_asr {
namespace detail {

struct DisplayCtcOutput {
    std::vector<int> greedy_tokens;
    std::vector<std::pair<std::vector<int>, float>> prefix_beams;
    std::vector<float> lse;       // [T] log-sum-exp per frame
    std::vector<float> blank_lp;  // [T] log P(blank | t)
};

// Incremental CTC greedy state (for streaming chunks)
struct CtcGreedyState {
    int prev_tok = -1;
    std::vector<int> tokens;

    void push_frame(const float *logits, int V);
};

// Run kana CTC head (F32) and return greedy tokens
std::vector<int> run_kana_ctc_greedy(const Recognizer &rec, const float *enc_out, int T);

// Run display CTC head in memory-efficient 16-frame chunks -> greedy + prefix beam + lse/blank_lp
DisplayCtcOutput run_display_ctc_chunked(const Recognizer &rec, const float *enc_out, int T, bool do_prefix_beam);

// Compute exact CTC log-probability for each candidate sequence using sparse text_head row recomputation
std::vector<float> compute_ctc_scores(const Recognizer &rec, const float *enc_out, int T,
                                      const std::vector<float> &lse, const std::vector<float> &blank_lp,
                                      const std::vector<std::vector<int>> &candidates);

}  // namespace detail
}  // namespace chibi_asr
