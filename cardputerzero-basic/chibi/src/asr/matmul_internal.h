// Modified by ailog for the ESP32-S3 offline ASR and speech synthesis demo.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chibi_asr/fast_math.h"
#include "chibi_asr/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef ESP_PLATFORM
#include <esp_attr.h>
#else
#ifndef IRAM_ATTR
#define IRAM_ATTR
#endif
#endif

namespace chibi_asr {
namespace detail {

struct KernelScratch {
    alignas(16) float ws[1024];
    alignas(16) float rs[1024];
    alignas(16) float bp[1024];
};

KernelScratch &kernel_scratch();

inline int balanced_chunk(int T, int max_chunk) {
    if (get_num_threads() <= 1 || T <= 1) return max_chunk;
    int n_chunks = (T + max_chunk - 1) / max_chunk;
    if (n_chunks < 2) n_chunks = 2;
    else if (n_chunks & 1) n_chunks++;
    return std::min(max_chunk, std::max(1, (T + n_chunks - 1) / n_chunks));
}

template <typename T, size_t STACK_N>
struct SmallBuf {
    alignas(16) T stack[STACK_N];
    T *heap = nullptr;
    T *ptr = stack;

    explicit SmallBuf(size_t n) {
        if (n > STACK_N) {
            heap = static_cast<T *>(alloc_aligned(n * sizeof(T), false));
            ptr = heap;
        }
    }
    ~SmallBuf() {
        if (heap) free_aligned(heap);
    }
    SmallBuf(const SmallBuf &) = delete;
    SmallBuf &operator=(const SmallBuf &) = delete;
    T *data() { return ptr; }
    const T *data() const { return ptr; }
};

IRAM_ATTR inline float apply_act_lut(float v, ActKind act, const float *gtab, const float *stab) {
    if (act == ACT_SILU) {
        if (v <= SiluLut::XMIN) return 0.0f;
        if (v >= SiluLut::XMAX) return v;
        return stab[(int)((v - SiluLut::XMIN) * SiluLut::INV_STEP + 0.5f)];
    }
    if (act == ACT_GELU) {
        if (v <= GeluLut::XMIN) return 0.0f;
        if (v >= GeluLut::XMAX) return v;
        return gtab[(int)((v - GeluLut::XMIN) * GeluLut::INV_STEP + 0.5f)];
    }
    if (act == ACT_RELU) return std::fmax(0.0f, v);
    return v;
}

IRAM_ATTR inline void dequant_sym_bias_n(const int32_t * __restrict acc, const float * __restrict ws,
                                         const float * __restrict bp, float xs, int n, float * __restrict dst,
                                         float mul = 1.0f) {
    const float xsm = xs * mul;
    if (mul == 1.0f) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            dst[i + 0] = (float)acc[i + 0] * (xsm * ws[i + 0]) + bp[i + 0];
            dst[i + 1] = (float)acc[i + 1] * (xsm * ws[i + 1]) + bp[i + 1];
            dst[i + 2] = (float)acc[i + 2] * (xsm * ws[i + 2]) + bp[i + 2];
            dst[i + 3] = (float)acc[i + 3] * (xsm * ws[i + 3]) + bp[i + 3];
        }
        for (; i < n; i++) dst[i] = (float)acc[i] * (xsm * ws[i]) + bp[i];
    } else {
        for (int i = 0; i < n; i++) dst[i] = ((float)acc[i] * (xs * ws[i]) + bp[i]) * mul;
    }
}

IRAM_ATTR inline void dequant_sym_add_n(const int32_t * __restrict acc, const float * __restrict ws,
                                        const float * __restrict bp, float xs, int n, float * __restrict dst,
                                        float mul = 1.0f) {
    if (mul == 1.0f) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            dst[i + 0] += (float)acc[i + 0] * (xs * ws[i + 0]) + bp[i + 0];
            dst[i + 1] += (float)acc[i + 1] * (xs * ws[i + 1]) + bp[i + 1];
            dst[i + 2] += (float)acc[i + 2] * (xs * ws[i + 2]) + bp[i + 2];
            dst[i + 3] += (float)acc[i + 3] * (xs * ws[i + 3]) + bp[i + 3];
        }
        for (; i < n; i++) dst[i] += (float)acc[i] * (xs * ws[i]) + bp[i];
    } else {
        for (int i = 0; i < n; i++) dst[i] += ((float)acc[i] * (xs * ws[i]) + bp[i]) * mul;
    }
}

IRAM_ATTR inline void dequant_asym_bias_n(const int32_t * __restrict acc, const float * __restrict ws,
                                          const float * __restrict rs, const float * __restrict bp,
                                          float xs, float xm, int n, float * __restrict dst, float mul = 1.0f) {
    if (mul == 1.0f) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            dst[i + 0] = (float)acc[i + 0] * (xs * ws[i + 0]) + xm * rs[i + 0] + bp[i + 0];
            dst[i + 1] = (float)acc[i + 1] * (xs * ws[i + 1]) + xm * rs[i + 1] + bp[i + 1];
            dst[i + 2] = (float)acc[i + 2] * (xs * ws[i + 2]) + xm * rs[i + 2] + bp[i + 2];
            dst[i + 3] = (float)acc[i + 3] * (xs * ws[i + 3]) + xm * rs[i + 3] + bp[i + 3];
        }
        for (; i < n; i++) dst[i] = (float)acc[i] * (xs * ws[i]) + xm * rs[i] + bp[i];
    } else {
        for (int i = 0; i < n; i++) dst[i] = ((float)acc[i] * (xs * ws[i]) + xm * rs[i] + bp[i]) * mul;
    }
}

IRAM_ATTR inline void dequant_asym_add_n(const int32_t * __restrict acc, const float * __restrict ws,
                                         const float * __restrict rs, const float * __restrict bp,
                                         float xs, float xm, int n, float * __restrict dst, float mul = 1.0f) {
    if (mul == 1.0f) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            dst[i + 0] += (float)acc[i + 0] * (xs * ws[i + 0]) + xm * rs[i + 0] + bp[i + 0];
            dst[i + 1] += (float)acc[i + 1] * (xs * ws[i + 1]) + xm * rs[i + 1] + bp[i + 1];
            dst[i + 2] += (float)acc[i + 2] * (xs * ws[i + 2]) + xm * rs[i + 2] + bp[i + 2];
            dst[i + 3] += (float)acc[i + 3] * (xs * ws[i + 3]) + xm * rs[i + 3] + bp[i + 3];
        }
        for (; i < n; i++) dst[i] += (float)acc[i] * (xs * ws[i]) + xm * rs[i] + bp[i];
    } else {
        for (int i = 0; i < n; i++) dst[i] += ((float)acc[i] * (xs * ws[i]) + xm * rs[i] + bp[i]) * mul;
    }
}

IRAM_ATTR inline void quantize_minmax_row_s8(const float * __restrict work, int N, float mn, float inv, int8_t * __restrict oq) {
    for (int i = 0; i < N; i += 4) {
        int q0 = (int)((work[i + 0] - mn) * inv + 0.5f) - 127;
        int q1 = (int)((work[i + 1] - mn) * inv + 0.5f) - 127;
        int q2 = (int)((work[i + 2] - mn) * inv + 0.5f) - 127;
        int q3 = (int)((work[i + 3] - mn) * inv + 0.5f) - 127;
        oq[i + 0] = (int8_t)q0;
        oq[i + 1] = (int8_t)q1;
        oq[i + 2] = (int8_t)q2;
        oq[i + 3] = (int8_t)q3;
    }
}

IRAM_ATTR inline void finalize_asym_quant_row(const float * __restrict src, int N, float mn, float mx,
                                              int8_t * __restrict oq_sram, int8_t * __restrict out_q_row,
                                              float &out_s, float &out_m) {
    float mid = 0.5f * (mn + mx);
    float half = 0.5f * (mx - mn);
    out_m = mid;
    if (half < 1e-12f) {
        out_s = 1.0f;
        std::memset(out_q_row, 0, (size_t)N);
    } else {
        out_s = half / 127.0f;
        quantize_minmax_row_s8(src, N, mn, 127.0f / half, oq_sram);
        std::memcpy(out_q_row, oq_sram, (size_t)N);
    }
}

IRAM_ATTR inline void finalize_asym_quant_split_row(const float * __restrict lo, const float * __restrict hi, int half_n,
                                                    float mn, float mx, int8_t * __restrict oq_sram,
                                                    int8_t * __restrict out_q_row, float &out_s, float &out_m) {
    const int N = half_n * 2;
    float mid = 0.5f * (mn + mx);
    float half = 0.5f * (mx - mn);
    out_m = mid;
    if (half < 1e-12f) {
        out_s = 1.0f;
        std::memset(out_q_row, 0, (size_t)N);
    } else {
        out_s = half / 127.0f;
        float inv = 127.0f / half;
        quantize_minmax_row_s8(lo, half_n, mn, inv, oq_sram);
        quantize_minmax_row_s8(hi, half_n, mn, inv, oq_sram + half_n);
        std::memcpy(out_q_row, oq_sram, (size_t)N);
    }
}

inline void apply_act_and_quant_rows(float *tmp, int T, int N, ActKind act,
                                     int8_t *out_q, float *out_scale, float *out_mid) {
    const float *gtab = gelu_lut().tab;
    const float *stab = silu_lut().tab;
    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        alignas(16) int8_t oq_sram[1024];
        const bool use_sram = (N <= 1024);
        for (int t = t0; t < t1; t++) {
            float *row = tmp + (size_t)t * N;
            for (int i = 0; i < N; i++) row[i] = apply_act_lut(row[i], act, gtab, stab);
            if (use_sram) {
                out_scale[t] = quantize_row_asym_s8(row, N, N, oq_sram, &out_mid[t]);
                std::memcpy(out_q + (size_t)t * N, oq_sram, (size_t)N);
            } else {
                out_scale[t] = quantize_row_asym_s8(row, N, N, out_q + (size_t)t * N, &out_mid[t]);
            }
        }
    });
}

}  // namespace detail
}  // namespace chibi_asr
