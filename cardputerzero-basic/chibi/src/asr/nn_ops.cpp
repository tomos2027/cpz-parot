// Modified by ailog for the ESP32-S3 offline ASR and speech synthesis demo.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "nn_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace chibi_asr {
namespace detail {

HalfRotaryTable::HalfRotaryTable(int max_len, int dh, float base, int start)
    : half(dh / 2), len(max_len), start(start), cos_tab((size_t)max_len * (dh / 2)), sin_tab((size_t)max_len * (dh / 2)) {
    std::vector<double> inv_freq(half);
    for (int i = 0; i < half; i++) {
        inv_freq[i] = 1.0 / std::pow((double)base, (double)i / (double)half);
    }
    for (int t = 0; t < max_len; t++) {
        float *cp = cos_tab.data() + (size_t)t * half;
        float *sp = sin_tab.data() + (size_t)t * half;
        for (int i = 0; i < half; i++) {
            double ang = (double)(start + t) * inv_freq[i];
            cp[i] = (float)std::cos(ang);
            sp[i] = (float)std::sin(ang);
        }
    }
}

IRAM_ATTR void layer_norm_vec(const float * __restrict src, float * __restrict dst, int C,
                              const float * __restrict w, const float * __restrict b, float eps) {
    const float inv_c = 1.0f / (float)C;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 4 <= C; i += 4) {
        s0 += src[i + 0]; s1 += src[i + 1]; s2 += src[i + 2]; s3 += src[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < C; i++) sum += src[i];
    float mean = sum * inv_c;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    i = 0;
    for (; i + 4 <= C; i += 4) {
        float d0 = src[i + 0] - mean, d1 = src[i + 1] - mean;
        float d2 = src[i + 2] - mean, d3 = src[i + 3] - mean;
        v0 += d0 * d0; v1 += d1 * d1; v2 += d2 * d2; v3 += d3 * d3;
    }
    float var = (v0 + v1) + (v2 + v3);
    for (; i < C; i++) { float d = src[i] - mean; var += d * d; }
    float inv_std = 1.0f / std::sqrt(var * inv_c + eps);
    i = 0;
    for (; i + 4 <= C; i += 4) {
        dst[i + 0] = (src[i + 0] - mean) * inv_std * w[i + 0] + b[i + 0];
        dst[i + 1] = (src[i + 1] - mean) * inv_std * w[i + 1] + b[i + 1];
        dst[i + 2] = (src[i + 2] - mean) * inv_std * w[i + 2] + b[i + 2];
        dst[i + 3] = (src[i + 3] - mean) * inv_std * w[i + 3] + b[i + 3];
    }
    for (; i < C; i++) dst[i] = (src[i] - mean) * inv_std * w[i] + b[i];
}

void layer_norm(const float *x, float *out, int T, int C, const float *w, const float *b, float eps) {
    alignas(16) float w_s[256], b_s[256];
    const float *wp = w, *bp = b;
    if (C <= 256) {
        std::memcpy(w_s, w, (size_t)C * sizeof(float));
        std::memcpy(b_s, b, (size_t)C * sizeof(float));
        wp = w_s; bp = b_s;
    }
    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        alignas(16) float src_s[256], dst_s[256];
        for (int t = t0; t < t1; t++) {
            const float *src = x + (size_t)t * C;
            float *dst = out + (size_t)t * C;
            if (C <= 256) {
                std::memcpy(src_s, src, (size_t)C * sizeof(float));
                layer_norm_vec(src_s, dst_s, C, wp, bp, eps);
                std::memcpy(dst, dst_s, (size_t)C * sizeof(float));
            } else {
                layer_norm_vec(src, dst, C, wp, bp, eps);
            }
        }
    });
}

void layer_norm_quant_sym(const float *x, int T, int C, const float *w, const float *b, float eps,
                          int8_t *out_q, float *out_s) {
    alignas(16) float w_s[256], b_s[256];
    std::memcpy(w_s, w, (size_t)C * sizeof(float));
    std::memcpy(b_s, b, (size_t)C * sizeof(float));
    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        alignas(16) float src_s[256], tmp[256];
        alignas(16) int8_t q_s[256];
        for (int t = t0; t < t1; t++) {
            std::memcpy(src_s, x + (size_t)t * C, (size_t)C * sizeof(float));
            layer_norm_vec(src_s, tmp, C, w_s, b_s, eps);
            out_s[t] = quantize_row_s8(tmp, C, C, q_s);
            std::memcpy(out_q + (size_t)t * C, q_s, (size_t)C);
        }
    });
}

void linear_f32(const float *x, int T, const TensorView &w, const float *bias, float *out,
                int8_t * /*staging*/, size_t /*staging_bytes*/) {
    const int N = w.rows, K = w.cols;
    const float *wf = w.f32();
    parallel_for_chunks(T, balanced_chunk(T, 8), [&](int t0, int t1) {
        for (int t = t0; t < t1; t++) {
            const float *xp = x + (size_t)t * K;
            float *yp = out + (size_t)t * N;
            for (int n = 0; n < N; n++) {
                const float *wp = wf + (size_t)n * K;
                float s0 = bias ? bias[n] : 0.0f;
                float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                int k = 0;
                for (; k + 4 <= K; k += 4) {
                    s0 += xp[k + 0] * wp[k + 0];
                    s1 += xp[k + 1] * wp[k + 1];
                    s2 += xp[k + 2] * wp[k + 2];
                    s3 += xp[k + 3] * wp[k + 3];
                }
                float sum = (s0 + s1) + (s2 + s3);
                for (; k < K; k++) sum += xp[k] * wp[k];
                yp[n] = sum;
            }
        }
    });
}

void matmul_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T,
                   const TensorView &w, const float *bias, float *out, int out_stride,
                   int8_t *staging, size_t staging_bytes,
                   int row_offset, int row_count, bool add_to_out, float out_scale_mul) {
    const int K_pad = w.cols_pad;
    const int N = (row_count < 0) ? w.rows : row_count;
    const int N_pad = align16(N);
    const int block_off = row_offset / 16;
    const float *rs_ptr = (x_mid && w.row_sum) ? (w.row_sum + row_offset) : nullptr;
    const float *b_ptr = bias ? (bias + row_offset) : nullptr;

    if (w.dtype == DTYPE_Q4_PACKED && w.group_size == K_pad) {
        const size_t blk_bytes = (size_t)K_pad * 8;
        matmul_q4_row_packed(x_q, x_scale, x_mid, T, K_pad,
                             w.u8() + (size_t)block_off * blk_bytes,
                             w.scale + row_offset, w.scale + w.rows_pad + row_offset,
                             rs_ptr, b_ptr, N, N_pad,
                             out, out_stride, staging, staging_bytes, add_to_out, out_scale_mul);
    } else if (w.dtype == DTYPE_Q4_PACKED) {
        const int G = w.group_size;
        const int n_groups = K_pad / G;
        const size_t blk_bytes = (size_t)n_groups * (size_t)G * 8;
        const size_t blk_sm_u16 = (size_t)n_groups * 32;
        matmul_q4_packed(x_q, x_scale, x_mid, T, K_pad, G,
                         w.u8() + (size_t)block_off * blk_bytes,
                         w.scale_f16() + (size_t)block_off * blk_sm_u16,
                         rs_ptr, b_ptr, N, N_pad,
                         out, out_stride, staging, staging_bytes, add_to_out, out_scale_mul);
    } else {
        const int8_t *w_ptr = w.i8() + (size_t)block_off * K_pad * 16;
        matmul_q8_packed(x_q, x_scale, x_mid, T, K_pad,
                         w_ptr, w.scale + row_offset, rs_ptr, b_ptr, N, N_pad,
                         out, out_stride, staging, staging_bytes, add_to_out, out_scale_mul);
    }
}

void matmul_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T,
                            const TensorView &w, const float *bias, ActKind act,
                            int8_t *out_q, float *out_scale, float *out_mid,
                            int8_t *staging, size_t staging_bytes) {
    const int K_pad = w.cols_pad;
    const int N = w.rows;
    const float *rs_ptr = (x_mid && w.row_sum) ? w.row_sum : nullptr;
    if (w.dtype == DTYPE_Q4_PACKED && w.group_size == K_pad) {
        matmul_q4_row_fused_act_quant(x_q, x_scale, x_mid, T, K_pad,
                                      w.u8(), w.scale, w.scale + w.rows_pad, rs_ptr, bias,
                                      N, act, out_q, out_scale, out_mid, staging, staging_bytes);
    } else if (w.dtype == DTYPE_Q4_PACKED) {
        matmul_q4_fused_act_quant(x_q, x_scale, x_mid, T, K_pad, w.group_size,
                                  w.u8(), w.scale_f16(), rs_ptr, bias,
                                  N, act, out_q, out_scale, out_mid, staging, staging_bytes);
    } else {
        matmul_q8_fused_act_quant(x_q, x_scale, x_mid, T, K_pad,
                                  w.i8(), w.scale, rs_ptr, bias,
                                  N, act, out_q, out_scale, out_mid, staging, staging_bytes);
    }
}

void linear_quant(const float *x, int T, const TensorView &w, const float *bias, float *out,
                  int8_t *staging, size_t staging_bytes, bool asym, bool add_to_out, float out_scale_mul) {
    if (w.dtype == DTYPE_F32) {
        if (!add_to_out && out_scale_mul == 1.0f) {
            linear_f32(x, T, w, bias, out, staging, staging_bytes);
        } else {
            AlignedBuf<float> tmp((size_t)T * w.rows);
            linear_f32(x, T, w, bias, tmp.data(), staging, staging_bytes);
            size_t tot = (size_t)T * w.rows;
            if (add_to_out) {
                for (size_t i = 0; i < tot; i++) out[i] += tmp[i] * out_scale_mul;
            } else {
                for (size_t i = 0; i < tot; i++) out[i] = tmp[i] * out_scale_mul;
            }
        }
        return;
    }
    const int K = w.cols;
    const int K_pad = w.cols_pad;
    const int N = w.rows;
    AlignedBuf<int8_t> x_q((size_t)T * K_pad);
    AlignedBuf<float> x_s((size_t)T);
    AlignedBuf<float> x_m;
    if (asym) x_m.reset((size_t)T);

    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        for (int t = t0; t < t1; t++) {
            if (asym) x_s[t] = quantize_row_asym_s8(x + (size_t)t * K, K, K_pad, x_q.data() + (size_t)t * K_pad, &x_m[t]);
            else x_s[t] = quantize_row_s8(x + (size_t)t * K, K, K_pad, x_q.data() + (size_t)t * K_pad);
        }
    });

    matmul_packed(x_q.data(), x_s.data(), asym ? x_m.data() : nullptr, T,
                  w, bias, out, N, staging, staging_bytes, 0, -1, add_to_out, out_scale_mul);
}

void dequant_row_packed(const TensorView &w, int row_id, float *out) {
    const int K = w.cols;
    const int K_pad = w.cols_pad;
    if (w.dtype == DTYPE_F32) {
        std::memcpy(out, w.f32() + (size_t)row_id * K, (size_t)K * sizeof(float));
        return;
    }
    const int bi = row_id >> 4;
    const int o = row_id & 15;
    if (w.dtype == DTYPE_Q8_PACKED) {
        const float sc = w.scale[row_id];
        const int8_t *blk = w.i8() + (size_t)bi * K_pad * 16 + o;
        for (int k = 0; k < K; k++) {
            out[k] = (float)blk[k * 16] * sc;
        }
    } else if (w.dtype == DTYPE_Q4_PACKED && w.group_size == K_pad) {
        const float sc = w.scale[row_id];
        const float mn = w.scale[w.rows_pad + row_id];
        auto p=w.u8()+size_t(row_id)*K_pad/2;
        for(int j=0;j<K;j++){
            unsigned code=p[(j/8)*4+(j&3)];
            out[j]=float((code>>((j&4)?4:0))&15)*sc+mn;
        }
    } else if (w.dtype == DTYPE_Q4_PACKED) {
        const int G = w.group_size;
        const int n_groups = K_pad / G;
        const uint8_t *blk = w.u8() + (size_t)bi * (size_t)n_groups * (size_t)G * 8 + o;
        const uint16_t *sm = w.scale_f16() + (size_t)bi * (size_t)n_groups * 32;
        for (int g = 0; g < n_groups; g++) {
            const float sc = fp16_to_f32(sm[(size_t)g * 32 + o]);
            const float mn = fp16_to_f32(sm[(size_t)g * 32 + 16 + o]);
            const uint8_t *gb = blk + (size_t)g * (size_t)G * 8;
            const int k0 = g * G;
            for (int j = 0; j < G / 2; j++) {
                int idx = k0 + 2 * j;
                if (idx >= K) break;
                uint8_t b = gb[(size_t)j * 16];
                out[idx] = (float)(b & 0x0Fu) * sc + mn;
                if (idx + 1 < K) out[idx + 1] = (float)(b >> 4) * sc + mn;
            }
        }
    }
}

IRAM_ATTR float log_softmax_vec(const float * __restrict logits, int V, float * __restrict log_probs) {
    float mx = logits[0];
    for (int i = 1; i < V; i++) {
        if (logits[i] > mx) mx = logits[i];
    }
    float sum_e = 0.0f;
    for (int i = 0; i < V; i++) {
        float d = logits[i] - mx;
        sum_e += (d > -80.0f) ? fast_expf(d) : 0.0f;
    }
    float lse = mx + fast_logf(sum_e);
    if (log_probs) {
        for (int i = 0; i < V; i++) log_probs[i] = logits[i] - lse;
    }
    return lse;
}

}  // namespace detail
}  // namespace chibi_asr
