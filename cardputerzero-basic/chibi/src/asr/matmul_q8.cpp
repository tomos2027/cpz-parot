// Modified by ailog for the ESP32-S3 offline ASR and speech synthesis demo.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "chibi_asr/kernels.h"
#include "matmul_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace chibi_asr {

using namespace detail;

IRAM_ATTR float quantize_row_s8(const float * __restrict x, int k, int k_pad, int8_t * __restrict q) {
    // inv comes from the row extrema. For finite audio features this maps
    // the largest magnitude to 127 (away from the 127.5 rounding threshold).
    float max_abs = 0.0f;
    int i = 0;
    for (; i + 4 <= k; i += 4) {
        float a0 = std::fabs(x[i + 0]), a1 = std::fabs(x[i + 1]);
        float a2 = std::fabs(x[i + 2]), a3 = std::fabs(x[i + 3]);
        max_abs = std::fmax(max_abs, std::fmax(std::fmax(a0, a1), std::fmax(a2, a3)));
    }
    for (; i < k; i++) max_abs = std::fmax(max_abs, std::fabs(x[i]));
    if (max_abs == 0.0f) {
        std::memset(q, 0, k_pad);
        return 1.0f;
    }
    float scale = max_abs / 127.0f;
    float inv = 127.0f / max_abs;
    i = 0;
    for (; i + 4 <= k; i += 4) {
        int v0 = (int)(x[i + 0] * inv + 127.5f) - 127;
        int v1 = (int)(x[i + 1] * inv + 127.5f) - 127;
        int v2 = (int)(x[i + 2] * inv + 127.5f) - 127;
        int v3 = (int)(x[i + 3] * inv + 127.5f) - 127;
        q[i + 0] = (int8_t)v0;
        q[i + 1] = (int8_t)v1;
        q[i + 2] = (int8_t)v2;
        q[i + 3] = (int8_t)v3;
    }
    for (; i < k; i++) {
        int v = (int)(x[i] * inv + 127.5f) - 127;
        q[i] = (int8_t)v;
    }
    for (int j = k; j < k_pad; j++) q[j] = 0;
    return scale;
}

IRAM_ATTR float quantize_row_asym_s8(const float * __restrict x, int k, int k_pad, int8_t * __restrict q, float *out_mid) {
    float mn = x[0], mx = x[0];
    int i = 1;
    for (; i + 4 <= k; i += 4) {
        float x0 = x[i + 0], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
        mn = std::fmin(mn, std::fmin(std::fmin(x0, x1), std::fmin(x2, x3)));
        mx = std::fmax(mx, std::fmax(std::fmax(x0, x1), std::fmax(x2, x3)));
    }
    for (; i < k; i++) {
        mn = std::fmin(mn, x[i]);
        mx = std::fmax(mx, x[i]);
    }
    float mid = 0.5f * (mn + mx);
    float half = 0.5f * (mx - mn);
    *out_mid = mid;
    if (half < 1e-12f) {
        std::memset(q, 0, k_pad);
        return 1.0f;
    }
    float scale = half / 127.0f;
    float inv = 127.0f / half;
    i = 0;
    for (; i + 4 <= k; i += 4) {
        int v0 = (int)((x[i + 0] - mn) * inv + 0.5f) - 127;
        int v1 = (int)((x[i + 1] - mn) * inv + 0.5f) - 127;
        int v2 = (int)((x[i + 2] - mn) * inv + 0.5f) - 127;
        int v3 = (int)((x[i + 3] - mn) * inv + 0.5f) - 127;
        q[i + 0] = (int8_t)v0;
        q[i + 1] = (int8_t)v1;
        q[i + 2] = (int8_t)v2;
        q[i + 3] = (int8_t)v3;
    }
    for (; i < k; i++) {
        int v = (int)((x[i] - mn) * inv + 0.5f) - 127;
        q[i] = (int8_t)v;
    }
    for (int j = k; j < k_pad; j++) q[j] = 0;
    return scale;
}

void matmul_q8_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                      const int8_t *w_pack, const float *w_scale, const float *w_row_sum, const float *bias,
                      int N, int N_pad, float *out, int out_stride,
                      int8_t *staging_buf, size_t staging_bytes, bool add_to_out, float out_scale_mul) {
    const int k_chunks = K_pad / 16;
    const int n_blocks = N_pad / 16;
    const size_t block_bytes = (size_t)K_pad * 16;
    const bool use_pie = pie_is_enabled();
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    int max_tile_blocks = std::min(n_blocks, 64);
    const bool use_staging = (staging_buf != nullptr && staging_bytes >= block_bytes && T > 48);
    if (use_staging) {
        int fit = (int)(staging_bytes / block_bytes);
        max_tile_blocks = std::min(max_tile_blocks, std::max(1, fit));
    }

    auto &ks = kernel_scratch();
    const int max_fchunk = (K_pad <= 256) ? 16 : ((K_pad <= 640) ? 12 : 8);
    const int frame_chunk = balanced_chunk(T, max_fchunk);

    for (int nb0 = 0; nb0 < n_blocks; nb0 += max_tile_blocks) {
        int nb_cnt = std::min(max_tile_blocks, n_blocks - nb0);
        int tile_o0 = nb0 * 16;
        int tile_n = std::min(nb_cnt * 16, N - tile_o0);
        const int8_t *w_base = w_pack + (size_t)nb0 * block_bytes;
        if (use_staging) {
            std::memcpy(staging_buf, w_base, (size_t)nb_cnt * block_bytes);
            w_base = staging_buf;
        }
        std::memcpy(ks.ws, w_scale + tile_o0, (size_t)tile_n * sizeof(float));
        if (use_asym) std::memcpy(ks.rs, w_row_sum + tile_o0, (size_t)tile_n * sizeof(float));
        if (bias) std::memcpy(ks.bp, bias + tile_o0, (size_t)tile_n * sizeof(float));
        else std::memset(ks.bp, 0, (size_t)tile_n * sizeof(float));

        const int b_l1_tile = std::max(1, std::min(16, (int)(32768 / block_bytes)));
        parallel_for_chunks(T, frame_chunk, [&](int t0, int t1) {
            const int cnt = t1 - t0;
            alignas(16) int8_t xq_batch[4096];
            alignas(16) int32_t acc_sub[16 * 16];
            const bool batch_fits = ((size_t)cnt * K_pad <= sizeof(xq_batch));
            if (batch_fits) {
                std::memcpy(xq_batch, x_q + (size_t)t0 * K_pad, (size_t)cnt * K_pad);
            }

            for (int bi0 = 0; bi0 < nb_cnt; bi0 += b_l1_tile) {
                const int b_cnt = std::min(b_l1_tile, nb_cnt - bi0);
                const int loc_o = bi0 * 16;
                const int sub_n = std::min(b_cnt * 16, tile_n - loc_o);
                const int8_t *w_sub = w_base + (size_t)bi0 * block_bytes;

                for (int ti = 0; ti < cnt; ti++) {
                    const int t = t0 + ti;
                    const int8_t *xq = batch_fits ? (xq_batch + (size_t)ti * K_pad) : (x_q + (size_t)t * K_pad);
                    const float xs = x_scale[t];
                    const float xm = use_asym ? x_mid[t] : 0.0f;

                    if (use_pie) pie_gemv_s8_16_multi(xq, w_sub, k_chunks, b_cnt, acc_sub);
                    else gemv_s8_16_multi_c(xq, w_sub, k_chunks, b_cnt, acc_sub);

                    float *dst = out + (size_t)t * out_stride + tile_o0 + loc_o;
                    if (add_to_out) {
                        if (use_asym) dequant_asym_add_n(acc_sub, ks.ws + loc_o, ks.rs + loc_o, ks.bp + loc_o, xs, xm, sub_n, dst, out_scale_mul);
                        else dequant_sym_add_n(acc_sub, ks.ws + loc_o, ks.bp + loc_o, xs, sub_n, dst, out_scale_mul);
                    } else {
                        if (use_asym) dequant_asym_bias_n(acc_sub, ks.ws + loc_o, ks.rs + loc_o, ks.bp + loc_o, xs, xm, sub_n, dst, out_scale_mul);
                        else dequant_sym_bias_n(acc_sub, ks.ws + loc_o, ks.bp + loc_o, xs, sub_n, dst, out_scale_mul);
                    }
                }
            }
        });
    }
}

void matmul_q8_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                               const int8_t *w_pack, const float *w_scale, const float *w_row_sum, const float *bias,
                               int N, ActKind act,
                               int8_t *out_q, float *out_scale, float *out_mid,
                               int8_t *staging_buf, size_t staging_bytes) {
    float *tmp = static_cast<float *>(alloc_aligned((size_t)T * N * sizeof(float), false));
    matmul_q8_packed(x_q, x_scale, x_mid, T, K_pad, w_pack, w_scale, w_row_sum, bias,
                     N, N, tmp, N, staging_buf, staging_bytes, false, 1.0f);
    apply_act_and_quant_rows(tmp, T, N, act, out_q, out_scale, out_mid);
    free_aligned(tmp);
}

}  // namespace chibi_asr
