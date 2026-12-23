// Modified by ailog for the ESP32-S3 offline ASR and speech synthesis demo.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "encoder.h"

#include <algorithm>
#include <cstring>

namespace chibi_asr {
namespace detail {

int run_subsample_tiled(const Recognizer &rec, const float *mel, int T_mel, float *out) {
    const auto &cfg = rec.config();
    const int t1 = (T_mel >= 3) ? ((T_mel - 3) / 2 + 1) : 0;
    const int T_enc = (t1 >= 3) ? ((t1 - 3) / 2 + 1) : 0;
    if (T_enc <= 0) return 0;

    const int n_mels = cfg.n_mels;           // 80
    const int ch = cfg.subsample_channels;   // 128
    const int f1 = (n_mels - 3) / 2 + 1;     // 39
    const int f2 = (f1 - 3) / 2 + 1;         // 19
    const int d = cfg.d;                     // 256

    // The two 3x3 stride-2 convolutions depend on exactly seven mel rows.
    // Compute each run of identical boundary windows once, then restore all
    // rows before attention. No previous utterance or decoder state is reused.
    int first=0,last=T_enc-1;
    auto identical=[&](int a,int b){
        return std::memcmp(mel+4*a*n_mels,mel+4*b*n_mels,7*n_mels*sizeof(float))==0;
    };
    while(first<last && identical(first,first+1))++first;
    while(first<last && identical(last,last-1))--last;

    const float *c1_w = rec.tensor("subsample.conv1.weight").f32();  // [128, 9]
    const float *c1_b = rec.tensor("subsample.conv1.bias").f32();
    const auto  &c2_w = rec.tensor("subsample.conv2.weight");        // [128, 1152]
    const float *c2_b = rec.tensor("subsample.conv2.bias").f32();
    const auto  &out_w = rec.tensor("subsample.out.weight");         // [256, 2432]
    const float *out_b = rec.tensor("subsample.out.bias").f32();
    const auto  &glut = gelu_lut();

    // Tile over encoder output frames (8 frames to fit alongside the full reading model)
    constexpr int TILE_E = 8;
    const int max_c1_t = 2 * TILE_E + 1;
    AlignedBuf<float>  c1_buf((size_t)max_c1_t * f1 * ch);
    AlignedBuf<int8_t> im2col_q((size_t)TILE_E * f2 * (9 * ch));
    AlignedBuf<float>  im2col_s((size_t)TILE_E * f2);
    AlignedBuf<float>  c2_buf((size_t)TILE_E * f2 * ch);

    // Batch the final projection, preserving the frame-wise quantizer.
    const int kOut=f2*ch;
    AlignedBuf<int8_t> proj((last-first+1)*out_w.cols_pad);
    AlignedBuf<float> scales(last-first+1);
    for (int e0 = first; e0 <= last; e0 += TILE_E) {
        const int ec = std::min(TILE_E, last+1-e0);
        const int c1_t0 = 2 * e0;
        const int c1_tc = 2 * ec + 1;  // exact frames needed for conv2 [e0..e0+ec)

        // 1. Conv1 (1 -> 128, 3x3 stride 2) + GELU -> c1_buf[c1_tc, f1, 128]
        parallel_for_chunks(c1_tc, balanced_chunk(c1_tc, 4), [&](int a, int b) {
            for (int ti = a; ti < b; ti++) {
                const int m0 = (c1_t0 + ti) * 2;
                const float *r0 = mel + (size_t)(m0 + 0) * n_mels;
                const float *r1 = mel + (size_t)(m0 + 1) * n_mels;
                const float *r2 = mel + (size_t)(m0 + 2) * n_mels;
                for (int fi = 0; fi < f1; fi++) {
                    const int mf = fi * 2;
                    const float p0 = r0[mf], p1 = r0[mf + 1], p2 = r0[mf + 2];
                    const float p3 = r1[mf], p4 = r1[mf + 1], p5 = r1[mf + 2];
                    const float p6 = r2[mf], p7 = r2[mf + 1], p8 = r2[mf + 2];
                    float *dst = c1_buf.data() + ((size_t)ti * f1 + fi) * ch;
                    #pragma GCC unroll 4
                    for (int oc = 0; oc < ch; oc++) {
                        const float *w = c1_w + oc * 9;
                        float v = c1_b[oc]
                            + p0 * w[0] + p1 * w[1] + p2 * w[2]
                            + p3 * w[3] + p4 * w[4] + p5 * w[5]
                            + p6 * w[6] + p7 * w[7] + p8 * w[8];
                        dst[oc] = glut(v);
                    }
                }
            }
        });

        // 2. Build quantized im2col for conv2: [ec * f2, 9 * 128 = 1152]
        const int rows_c2 = ec * f2;
        const int k_c2 = 9 * ch;  // 1152
        parallel_for_chunks(ec, balanced_chunk(ec, 4), [&](int a, int b) {
            alignas(16) float patch[1152];
            for (int ei = a; ei < b; ei++) {
                for (int fi = 0; fi < f2; fi++) {
                    float *p = patch;
                    for (int dy = 0; dy < 3; dy++) {
                        const float *c1_row = c1_buf.data() + ((size_t)(ei * 2 + dy) * f1 + fi * 2) * ch;
                        std::memcpy(p, c1_row, (size_t)(3 * ch) * sizeof(float));
                        p += 3 * ch;
                    }
                    int r_idx = ei * f2 + fi;
                    im2col_s[r_idx] = quantize_row_s8(patch, k_c2, k_c2, im2col_q.data() + (size_t)r_idx * k_c2);
                }
            }
        });

        // 3. Conv2 GEMM -> c2_buf[ec, f2, 128] + GELU
        matmul_packed(im2col_q.data(), im2col_s.data(), nullptr, rows_c2,
                      c2_w, c2_b, c2_buf.data(), ch, rec.staging(), rec.staging_bytes());
        const size_t n_c2 = (size_t)rows_c2 * ch;
        parallel_for_chunks(n_c2,balanced_chunk(n_c2,4096),[&](int a,int b){
            for(int i=a;i<b;i++)c2_buf[i]=glut(c2_buf[i]);
        });

        parallel_for_chunks(ec,balanced_chunk(ec,4),[&](int a,int b){
            for(int i=a;i<b;++i){
                int r=e0-first+i;
                scales[r]=quantize_row_s8(c2_buf.data()+i*kOut,kOut,out_w.cols_pad,
                                          proj.data()+r*out_w.cols_pad);
            }
        });
    }
    matmul_packed(proj.data(),scales.data(),nullptr,last-first+1,out_w,out_b,
                  out+first*d,d,rec.staging(),rec.staging_bytes());

    for(int i=0;i<first;++i)std::memcpy(out+i*d,out+first*d,d*sizeof(float));
    for(int i=last+1;i<T_enc;++i)std::memcpy(out+i*d,out+last*d,d*sizeof(float));
    return T_enc;
}

}  // namespace detail
}  // namespace chibi_asr
