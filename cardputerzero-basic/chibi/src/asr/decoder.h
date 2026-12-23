// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chibi_asr/chibi_asr.h"
#include "nn_ops.h"

#include <utility>
#include <vector>

namespace chibi_asr {
namespace detail {

// Tensors of one decoder layer, looked up once per utterance instead of by name at every step
struct DecoderLayerWeights {
    const TensorView *norm1_w, *norm1_b, *qkv_w, *qkv_b, *self_q_norm_w, *self_q_norm_b, *self_k_norm_w,
        *self_k_norm_b, *self_out_w, *self_out_b, *norm2_w, *norm2_b, *q_w, *q_b, *cross_q_norm_w, *cross_q_norm_b,
        *cross_out_w, *cross_out_b, *ff_norm_w, *ff_norm_b, *ff_up_w, *ff_up_b, *ff_down_w, *ff_down_b;
};

// Precomputed int8-packed Cross-Attention KV cache for all 6 decoder layers
struct DecoderCrossCache {
    std::vector<DecoderLayerWeights> w;
    const TensorView *embed = nullptr, *norm_w = nullptr, *norm_b = nullptr;

    int T_enc = 0;
    int T_pad = 0;
    int T_blocks = 0;
    int layers = 0;
    int heads = 0;
    int dh = 0;

    // [layers, heads, T_blocks * dh * 16]
    AlignedBuf<int8_t> k_pack;
    // [layers, heads, T_pad]
    AlignedBuf<float>  k_s;
    // [layers, heads, (dh/16) * T_pad * 16]
    AlignedBuf<int8_t> v_pack;
    // [layers, heads, T_pad]
    AlignedBuf<float>  v_s;

    void build(const Recognizer &rec, const float *enc_out, int T);
};

// Self-attention K and V of one decoder position, all layers, per node. A hypothesis is the chain of its
// positions' nodes, so hypotheses share their common past: the beam search reorders without copying, and rescoring
// attends to the beam search's nodes.
class KVPool {
public:
    void init(int layers, int d, int heads);
    int add();
    int8_t *kq(int node, int l) { return base(node) + (size_t)l * d_; }
    int8_t *vq(int node, int l) { return base(node) + (size_t)(L_ + l) * d_; }
    float *ks(int node, int l) { return reinterpret_cast<float *>(base(node) + (size_t)2 * L_ * d_) + l * heads_; }
    float *vs(int node, int l) { return ks(node, l) + (size_t)L_ * heads_; }

private:
    static constexpr int BLOCK = 64;
    int L_ = 0, d_ = 0, heads_ = 0, count_ = 0;
    size_t node_bytes_ = 0;
    std::vector<AlignedBuf<int8_t>> blocks_;
    int8_t *base(int node) { return blocks_[node / BLOCK].data() + (size_t)(node % BLOCK) * node_bytes_; }
};

// A sequence's decoder log-likelihood so far: the sum over positions [0, covered) and the node chain of those
// positions, the history its next position attends to.
struct DecoderPartial {
    float sum = 0.0f;
    int covered = 0;
    std::vector<int> chain;
};

// Beam search: returns [(tokens, log_likelihood_with_eos)], best first by score/(len+1). For each of `extra`
// (sequences to rescore later), `partial` gathers the positions whose prefix a beam hypothesis computed.
std::vector<std::pair<std::vector<int>, float>>
run_decoder_beam(const Recognizer &rec, const DecoderCrossCache &cross, int T_enc, KVPool &pool,
                 const std::vector<std::vector<int>> &extra, std::vector<DecoderPartial> &partial);

// Decoder log-likelihood (end mark included) of each sequence, carrying on from `partial`; sequences sharing a
// prefix share its steps.
std::vector<float>
run_decoder_scores(const Recognizer &rec, const DecoderCrossCache &cross, KVPool &pool,
                   const std::vector<std::vector<int>> &seqs, const std::vector<DecoderPartial> &partial);

}  // namespace detail
}  // namespace chibi_asr
