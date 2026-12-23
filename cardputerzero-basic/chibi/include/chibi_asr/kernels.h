// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>

namespace chibi_asr {

enum ActKind {
    ACT_NONE = 0,
    ACT_RELU = 1,
    ACT_GELU = 2,
    ACT_SILU = 3,
};

void *alloc_aligned(size_t bytes, bool prefer_internal = false);
void *alloc_internal_only(size_t bytes);
void free_aligned(void *ptr);

void mem_reset_peak();
void mem_sample_peak();
size_t mem_min_free_psram();
size_t mem_min_free_internal();

void set_low_memory(bool en);
bool is_low_memory();

float quantize_row_s8(const float *x, int k, int k_pad, int8_t *q);
float quantize_row_asym_s8(const float *x, int k, int k_pad, int8_t *q, float *out_mid);

void gemv_s8_16_c(const int8_t *x_q, const int8_t *w_blk, int k_chunks16, int32_t *acc16);
void gemv_s8_16_multi_c(const int8_t *x_q, const int8_t *w_base, int k_chunks16, int n_blocks, int32_t *acc_out);
void gemm_s8_16_mf_c(const int8_t *x_q_base, const int8_t *w_blk, int k_chunks16, int n_frames, int32_t *acc_out);
void gemm_s8_16_blk_mf_c(const int8_t *x_q_base, const int8_t *w_base, int k_chunks16, int n_blocks, int n_frames, int32_t *acc_out);
void gemm_q4_grp_mf_c(const int8_t *x_q_base, const uint8_t *w_q4_grp, int x_stride, int g_chunks16, int n_frames, int32_t *acc_out);
void gemm_q4_row_mf_c(const int8_t *x_q_base, const uint8_t *w_q4_blk, int x_stride, int k_chunks16, int n_frames, int32_t *acc_out, int8_t *w_s8_scratch);
void unpack_q4_to_s8_c(const uint8_t *src_q4, int8_t *dst_s8, int n_vecs16);

extern "C" {
void pie_gemv_s8_16(const int8_t *x_q, const int8_t *w_blk, int k_chunks16, int32_t *acc16);
void pie_gemv_s8_16_multi(const int8_t *x_q, const int8_t *w_base, int k_chunks16, int n_blocks, int32_t *acc_out);
void pie_gemm_s8_16_mf(const int8_t *x_q_base, const int8_t *w_blk, int k_chunks16, int n_frames, int32_t *acc_out);
void pie_gemm_s8_16_blk_mf(const int8_t *x_q_base, const int8_t *w_base, int k_chunks16, int n_blocks, int n_frames, int32_t *acc_out);
void pie_gemm_q4_grp_mf(const int8_t *x_q_base, const uint8_t *w_q4_grp, int x_stride, int g_chunks16, int n_frames, int32_t *acc_out);
void pie_gemm_q4_row_mf(const int8_t *x_q_base, const uint8_t *w_q4_blk, int x_stride, int k_chunks16, int n_frames, int32_t *acc_out, int8_t *w_s8_scratch);
void pie_unpack_q4_to_s8(const uint8_t *src_q4, int8_t *dst_s8, int n_vecs16);
}

bool pie_self_test(bool verbose = false);
bool pie_is_enabled();
void pie_set_enabled(bool en);

void matmul_q8_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                      const int8_t *w_pack, const float *w_scale, const float *w_row_sum, const float *bias,
                      int N, int N_pad, float *out, int out_stride,
                      int8_t *staging_buf = nullptr, size_t staging_bytes = 0,
                      bool add_to_out = false, float out_scale_mul = 1.0f);

void matmul_q8_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                               const int8_t *w_pack, const float *w_scale, const float *w_row_sum, const float *bias,
                               int N, ActKind act,
                               int8_t *out_q, float *out_scale, float *out_mid,
                               int8_t *staging_buf = nullptr, size_t staging_bytes = 0);

void matmul_q4_row_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                          const uint8_t *w_pack, const float *w_scale, const float *w_min, const float *w_row_sum, const float *bias,
                          int N, int N_pad, float *out, int out_stride,
                          int8_t *staging_buf = nullptr, size_t staging_bytes = 0,
                          bool add_to_out = false, float out_scale_mul = 1.0f);

void matmul_q4_row_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                                   const uint8_t *w_pack, const float *w_scale, const float *w_min, const float *w_row_sum, const float *bias,
                                   int N, ActKind act,
                                   int8_t *out_q, float *out_scale, float *out_mid,
                                   int8_t *staging_buf = nullptr, size_t staging_bytes = 0);

void matmul_q4_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad, int group_size,
                      const uint8_t *w_pack, const uint16_t *w_sm_f16, const float *w_row_sum, const float *bias,
                      int N, int N_pad, float *out, int out_stride,
                      int8_t *staging_buf = nullptr, size_t staging_bytes = 0,
                      bool add_to_out = false, float out_scale_mul = 1.0f);

void matmul_q4_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad, int group_size,
                               const uint8_t *w_pack, const uint16_t *w_sm_f16, const float *w_row_sum, const float *bias,
                               int N, ActKind act,
                               int8_t *out_q, float *out_scale, float *out_mid,
                               int8_t *staging_buf = nullptr, size_t staging_bytes = 0);

void set_num_threads(int threads);
int get_num_threads();
void parallel_for_chunks(int total, int chunk_size, const std::function<void(int start, int end)> &fn);
void parallel_pair(const std::function<void()> &fn0, const std::function<void()> &fn1);

int64_t now_us();

}  // namespace chibi_asr
