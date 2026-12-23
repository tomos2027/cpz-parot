// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "chibi_asr/kernels.h"

#ifdef ESP_PLATFORM
#include "sdkconfig.h"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace chibi_asr {

void gemv_s8_16_c(const int8_t *x_q, const int8_t *w_blk, int k_chunks16, int32_t *acc16) {
    int32_t acc[16] = {};
    int K = k_chunks16 * 16;
    for (int k = 0; k < K; k++) {
        int32_t xv = x_q[k];
        const int8_t *wp = w_blk + k * 16;
        for (int o = 0; o < 16; o++) acc[o] += xv * wp[o];
    }
    std::memcpy(acc16, acc, sizeof(acc));
}

void gemv_s8_16_multi_c(const int8_t *x_q, const int8_t *w_base, int k_chunks16, int n_blocks, int32_t *acc_out) {
    const size_t block_bytes = (size_t)k_chunks16 * 16 * 16;
    for (int b = 0; b < n_blocks; b++) {
        gemv_s8_16_c(x_q, w_base + (size_t)b * block_bytes, k_chunks16, acc_out + (size_t)b * 16);
    }
}

void gemm_s8_16_mf_c(const int8_t *x_q_base, const int8_t *w_blk, int k_chunks16, int n_frames, int32_t *acc_out) {
    const size_t k_bytes = (size_t)k_chunks16 * 16;
    for (int f = 0; f < n_frames; f++) {
        gemv_s8_16_c(x_q_base + (size_t)f * k_bytes, w_blk, k_chunks16, acc_out + (size_t)f * 16);
    }
}

void gemm_s8_16_blk_mf_c(const int8_t *x_q_base, const int8_t *w_base, int k_chunks16, int n_blocks, int n_frames, int32_t *acc_out) {
    const size_t k_bytes = (size_t)k_chunks16 * 16;
    const size_t out_row = (size_t)n_blocks * 16;
    for (int f = 0; f < n_frames; f++) {
        gemv_s8_16_multi_c(x_q_base + (size_t)f * k_bytes, w_base, k_chunks16, n_blocks, acc_out + (size_t)f * out_row);
    }
}

void gemm_q4_grp_mf_c(const int8_t *x_q_base, const uint8_t *w_q4_grp, int x_stride, int g_chunks16, int n_frames, int32_t *acc_out) {
    const int G = g_chunks16 * 16;
    const int half_g = G / 2;
    for (int f = 0; f < n_frames; f++) {
        const int8_t *x = x_q_base + (size_t)f * x_stride;
        int32_t acc[16] = {};
        for (int j = 0; j < half_g; j++) {
            const uint8_t *wp = w_q4_grp + (size_t)j * 16;
            int32_t x0 = x[2 * j];
            int32_t x1 = x[2 * j + 1];
            for (int o = 0; o < 16; o++) {
                uint8_t b = wp[o];
                acc[o] += x0 * (int32_t)(b & 0x0Fu) + x1 * (int32_t)(b >> 4);
            }
        }
        std::memcpy(acc_out + (size_t)f * 16, acc, sizeof(acc));
    }
}

void gemm_q4_row_mf_c(const int8_t *x_q_base, const uint8_t *w_q4_blk, int x_stride, int k_chunks16, int n_frames, int32_t *acc_out, int8_t * /*w_s8_scratch*/) {
    gemm_q4_grp_mf_c(x_q_base, w_q4_blk, x_stride, k_chunks16, n_frames, acc_out);
}

void unpack_q4_to_s8_c(const uint8_t *src_q4, int8_t *dst_s8, int n_vecs16) {
    for (int v = 0; v < n_vecs16; v++) {
        const uint8_t *s = src_q4 + (size_t)v * 16;
        int8_t *d0 = dst_s8 + (size_t)v * 32;
        int8_t *d1 = d0 + 16;
        for (int o = 0; o < 16; o++) {
            d0[o] = (int8_t)(s[o] & 0x0Fu);
            d1[o] = (int8_t)(s[o] >> 4);
        }
    }
}

namespace {
bool g_pie_enabled = false;
}  // namespace

bool pie_is_enabled() { return g_pie_enabled; }
void pie_set_enabled(bool en) { g_pie_enabled = en; }

#if !(defined(ESP_PLATFORM) && CONFIG_IDF_TARGET_ESP32P4)
extern "C" void pie_gemv_s8_16(const int8_t *x_q, const int8_t *w_blk, int k_chunks16, int32_t *acc16) {
    gemv_s8_16_c(x_q, w_blk, k_chunks16, acc16);
}
extern "C" void pie_gemv_s8_16_multi(const int8_t *x_q, const int8_t *w_base, int k_chunks16, int n_blocks, int32_t *acc_out) {
    gemv_s8_16_multi_c(x_q, w_base, k_chunks16, n_blocks, acc_out);
}
extern "C" void pie_gemm_s8_16_mf(const int8_t *x_q_base, const int8_t *w_blk, int k_chunks16, int n_frames, int32_t *acc_out) {
    gemm_s8_16_mf_c(x_q_base, w_blk, k_chunks16, n_frames, acc_out);
}
extern "C" void pie_gemm_s8_16_blk_mf(const int8_t *x_q_base, const int8_t *w_base, int k_chunks16, int n_blocks, int n_frames, int32_t *acc_out) {
    gemm_s8_16_blk_mf_c(x_q_base, w_base, k_chunks16, n_blocks, n_frames, acc_out);
}
extern "C" void pie_gemm_q4_grp_mf(const int8_t *x_q_base, const uint8_t *w_q4_grp, int x_stride, int g_chunks16, int n_frames, int32_t *acc_out) {
    gemm_q4_grp_mf_c(x_q_base, w_q4_grp, x_stride, g_chunks16, n_frames, acc_out);
}
extern "C" void pie_gemm_q4_row_mf(const int8_t *x_q_base, const uint8_t *w_q4_blk, int x_stride, int k_chunks16, int n_frames, int32_t *acc_out, int8_t *w_s8_scratch) {
    gemm_q4_row_mf_c(x_q_base, w_q4_blk, x_stride, k_chunks16, n_frames, acc_out, w_s8_scratch);
}
extern "C" void pie_unpack_q4_to_s8(const uint8_t *src_q4, int8_t *dst_s8, int n_vecs16) {
    unpack_q4_to_s8_c(src_q4, dst_s8, n_vecs16);
}
#endif

bool pie_self_test(bool verbose) {
#if !(defined(ESP_PLATFORM) && CONFIG_IDF_TARGET_ESP32P4)
    g_pie_enabled = false;
    if (verbose) std::printf("[PIE] host build: using C kernel\n");
    return false;
#else
    const int ks[] = {1, 4, 16, 64};
    alignas(16) int8_t x[1024];
    auto *w = static_cast<int8_t *>(alloc_aligned(1024 * 16, true));
    alignas(16) int32_t ref[16], got[16];
    if (!w) return false;

    uint32_t rng = 0x12345678u;
    auto next_s8 = [&]() -> int8_t {
        rng = rng * 1664525u + 1013904223u;
        int v = (int)((rng >> 24) & 0xFF) - 128;
        return (int8_t)(v < -127 ? -127 : v);
    };

    bool ok = true;
    for (int kc : ks) {
        int K = kc * 16;
        for (int i = 0; i < K; i++) x[i] = next_s8();
        for (int i = 0; i < K * 16; i++) w[i] = next_s8();
        gemv_s8_16_c(x, w, kc, ref);
        pie_gemv_s8_16(x, w, kc, got);
        for (int o = 0; o < 16; o++) {
            if (ref[o] != got[o]) { ok = false; break; }
        }
        if (!ok) break;
    }

    if (ok) {
        auto *xb = static_cast<int8_t *>(alloc_aligned(4 * 256, true));
        auto *wb = static_cast<int8_t *>(alloc_aligned(16 * 64 * 16, true));
        auto *rb = static_cast<int32_t *>(alloc_aligned(4 * 256 * sizeof(int32_t), true));
        auto *gb = static_cast<int32_t *>(alloc_aligned(4 * 256 * sizeof(int32_t), true));
        if (!xb || !wb || !rb || !gb) {
            ok = false;
        } else {
            const int bcfgs[][3] = {{4, 16, 4}, {16, 4, 4}, {4, 7, 3}};
            for (auto &cf : bcfgs) {
                int kc = cf[0], nb = cf[1], nf = cf[2];
                for (int i = 0; i < nf * kc * 16; i++) xb[i] = next_s8();
                for (int i = 0; i < nb * kc * 256; i++) wb[i] = next_s8();
                gemm_s8_16_blk_mf_c(xb, wb, kc, nb, nf, rb);
                pie_gemm_s8_16_blk_mf(xb, wb, kc, nb, nf, gb);
                for (int o = 0; o < nf * nb * 16; o++) {
                    if (rb[o] != gb[o]) { ok = false; break; }
                }
                if (!ok) break;
            }
        }
        free_aligned(xb); free_aligned(wb); free_aligned(rb); free_aligned(gb);
    }

    if (ok) {
        // pie_gemm_q4_row_mf: K=256 (1 tile), K=1024 (4 tiles), K=2432 (10 tiles!)
        auto *xr = static_cast<int8_t *>(alloc_aligned(16 * 2432, false));
        auto *wr = static_cast<uint8_t *>(alloc_aligned(152 * 128, false));
        auto *ws = static_cast<int8_t *>(alloc_aligned(4096, true));
        alignas(16) int32_t ref_q[16 * 16], got_q[16 * 16];
        if (!xr || !wr || !ws) {
            ok = false;
        } else {
            const int rcfgs[][3] = {{16, 1, 256}, {16, 12, 256}, {64, 8, 1024}, {152, 4, 2432}};
            for (auto &cf : rcfgs) {
                int kc = cf[0], nf = cf[1], xst = cf[2];
                for (int i = 0; i < nf * xst; i++) xr[i] = next_s8();
                for (int i = 0; i < kc * 128; i++) wr[i] = (uint8_t)next_s8();
                gemm_q4_row_mf_c(xr, wr, xst, kc, nf, ref_q, ws);
                pie_gemm_q4_row_mf(xr, wr, xst, kc, nf, got_q, ws);
                for (int o = 0; o < nf * 16; o++) {
                    if (ref_q[o] != got_q[o]) {
                        if (verbose) std::printf("[PIE] FAIL q4_row kc=%d nf=%d o=%d ref=%ld got=%ld\n", kc, nf, o, (long)ref_q[o], (long)got_q[o]);
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
        }
        free_aligned(xr); free_aligned(wr); free_aligned(ws);
    }

    free_aligned(w);
    g_pie_enabled = ok;
    if (verbose) std::printf("[PIE] self-test: %s\n", ok ? "PASS (PIE enabled)" : "FAIL (fallback to C)");
    return ok;
#endif
}

}  // namespace chibi_asr
