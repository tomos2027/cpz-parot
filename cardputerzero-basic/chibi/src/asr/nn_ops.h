// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chibi_asr/fast_math.h"
#include "chibi_asr/kernels.h"
#include "chibi_asr/model_format.h"
#include "matmul_internal.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace chibi_asr {
namespace detail {

inline int align16(int n) { return (n + 15) & ~15; }

template <typename T>
struct AlignedBuf {
    T *ptr = nullptr;
    size_t n = 0;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t count, bool prefer_internal = false) { reset(count, prefer_internal); }
    ~AlignedBuf() { if (ptr) free_aligned(ptr); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
    AlignedBuf(AlignedBuf &&o) noexcept : ptr(o.ptr), n(o.n) { o.ptr = nullptr; o.n = 0; }
    AlignedBuf &operator=(AlignedBuf &&o) noexcept {
        if (this != &o) {
            if (ptr) free_aligned(ptr);
            ptr = o.ptr; n = o.n;
            o.ptr = nullptr; o.n = 0;
        }
        return *this;
    }

    void reset(size_t count, bool prefer_internal = false) {
        if (ptr) free_aligned(ptr);
        ptr = count ? static_cast<T *>(alloc_aligned(count * sizeof(T), prefer_internal)) : nullptr;
        n = count;
    }
    T *data() { return ptr; }
    const T *data() const { return ptr; }
    size_t size() const { return n; }
    T &operator[](size_t i) { return ptr[i]; }
    const T &operator[](size_t i) const { return ptr[i]; }
};

// Half-split RoPE table matching model.py:rope(x, base)
// half = dh / 2; freqs[i] = 1.0 / (base ** (i / half))
struct HalfRotaryTable {
    int half = 0;
    int len = 0;
    int start = 0;               // position of the first row
    std::vector<float> cos_tab;  // [len, half]
    std::vector<float> sin_tab;  // [len, half]

    HalfRotaryTable() = default;
    HalfRotaryTable(int max_len, int dh, float base, int start = 0);
};

IRAM_ATTR inline void apply_half_rope(float * __restrict v, int half,
                                      const float * __restrict cs, const float * __restrict sn) {
    for (int i = 0; i < half; i++) {
        float x1 = v[i];
        float x2 = v[i + half];
        float c = cs[i], s = sn[i];
        v[i]        = x1 * c - x2 * s;
        v[i + half] = x1 * s + x2 * c;
    }
}

void layer_norm_vec(const float *src, float *dst, int C, const float *w, const float *b, float eps);
void layer_norm(const float *x, float *out, int T, int C, const float *w, const float *b, float eps);
void layer_norm_quant_sym(const float *x, int T, int C, const float *w, const float *b, float eps,
                          int8_t *out_q, float *out_s);

void linear_f32(const float *x, int T, const TensorView &w, const float *bias, float *out,
                int8_t *staging, size_t staging_bytes);

void matmul_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T,
                   const TensorView &w, const float *bias, float *out, int out_stride,
                   int8_t *staging, size_t staging_bytes,
                   int row_offset = 0, int row_count = -1,
                   bool add_to_out = false, float out_scale_mul = 1.0f);

void matmul_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T,
                            const TensorView &w, const float *bias, ActKind act,
                            int8_t *out_q, float *out_scale, float *out_mid,
                            int8_t *staging, size_t staging_bytes);

void linear_quant(const float *x, int T, const TensorView &w, const float *bias, float *out,
                  int8_t *staging, size_t staging_bytes,
                  bool asym = false, bool add_to_out = false, float out_scale_mul = 1.0f);

// Decode a single row `row_id` from packed Q4_1 / Q8 / F32 tensor into fp32 `out[w.cols]`
void dequant_row_packed(const TensorView &w, int row_id, float *out);

// Log-softmax on a single vector [V] -> returns log_sum_exp (also writes log_probs to dst)
float log_softmax_vec(const float *logits, int V, float *log_probs);

}  // namespace detail
}  // namespace chibi_asr
