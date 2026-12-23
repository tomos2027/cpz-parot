// Modified by ailog for the ESP32-S3 offline ASR and speech synthesis demo.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "ctc.h"
#include "nn_ops.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>

namespace chibi_asr {
namespace detail {

void CtcGreedyState::push_frame(const float *logits, int V) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < V; i++) {
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    if (best != 0 && best != prev_tok) {
        tokens.push_back(best);
    }
    prev_tok = best;
}

int peaks[256];
std::vector<int> run_kana_ctc_greedy(const Recognizer &rec, const float *enc_out, int T) {
    const auto &hw = rec.tensor("head.weight");
    const float *hb = rec.tensor("head.bias").f32();
    const int V = hw.rows;
    AlignedBuf<float> logits((size_t)T * V);
    linear_f32(enc_out, T, hw, hb, logits.data(), rec.staging(), rec.staging_bytes());
    CtcGreedyState st;
    for (int t = 0; t < T; t++) {
        auto n = st.tokens.size();
        st.push_frame(logits.data() + (size_t)t * V, V);
        if(n<256 && st.tokens.size()>n) peaks[n]=t;
    }
    return st.tokens;
}

}}
