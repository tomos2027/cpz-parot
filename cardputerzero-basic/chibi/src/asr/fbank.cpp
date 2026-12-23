// Modified by ailog for the ESP32-S3 offline ASR and speech synthesis demo.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "fbank.h"
#include "chibi_asr/fast_math.h"
#include "chibi_asr/kernels.h"
#include "matmul_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace chibi_asr {
namespace detail {

namespace {
constexpr double PI = 3.14159265358979323846;

// In-place radix-2 DIT FFT (N = 512, complex interleaved [re, im])
struct Fft512Plan {
    int bitrev[512];
    float tw_re[512];
    float tw_im[512];

    Fft512Plan() {
        for (int i = 0; i < 512; i++) {
            int r = 0, x = i;
            for (int b = 0; b < 9; b++) { r = (r << 1) | (x & 1); x >>= 1; }
            bitrev[i] = r;
        }
        int off = 0;
        for (int len = 1; len < 512; len <<= 1) {
            for (int k = 0; k < len; k++) {
                double ang = -PI * (double)k / (double)len;
                tw_re[off + k] = (float)std::cos(ang);
                tw_im[off + k] = (float)std::sin(ang);
            }
            off += len;
        }
    }
};

const Fft512Plan &fft512_plan() {
    static const Fft512Plan plan;
    return plan;
}

void rfft512_power(const float *in, int len, float *power_out) {
    const auto &p = fft512_plan();
    // One 256-point complex FFT contains the even and odd sequences
    // of the real 512-point input. Recombine with the final twiddles.
    alignas(16) float re[256];
    alignas(16) float im[256];
    for (int i = 0; i < 256; i++) {
        int j = p.bitrev[i];
        re[i] = (j < len) ? in[j] : 0.0f;
        im[i] = j+1 < len ? in[j+1] : 0.0f;
    }
    int tw_off = 0;
    for (int half = 1; half < 256; half <<= 1) {
        int step = half << 1;
        const float *wr = p.tw_re + tw_off;
        const float *wi = p.tw_im + tw_off;
        for (int i = 0; i < 256; i += step) {
            for (int k = 0; k < half; k++) {
                float br = re[i + half + k], bi = im[i + half + k];
                float tr = br * wr[k] - bi * wi[k];
                float ti = br * wi[k] + bi * wr[k];
                float ar = re[i + k], ai = im[i + k];
                re[i + k]        = ar + tr;
                im[i + k]        = ai + ti;
                re[i + half + k] = ar - tr;
                im[i + half + k] = ai - ti;
            }
        }
        tw_off += half;
    }
    const float dc=re[0]+im[0],ny=re[0]-im[0];
    power_out[0]=dc*dc;
    power_out[256]=ny*ny;
    for(int k=1;k<=128;k++){
        const float er=(re[k]+re[256-k])*0.5f;
        const float ei=(im[k]-im[256-k])*0.5f;
        const float orr=(im[k]+im[256-k])*0.5f;
        const float oi=(re[256-k]-re[k])*0.5f;
        const float wr=p.tw_re[255+k],wi=p.tw_im[255+k];
        const float tr=wr*orr-wi*oi,ti=wr*oi+wi*orr;
        const float a=er+tr,b=ei+ti,c=er-tr,d=ei-ti;
        power_out[k]=a*a+b*b;
        power_out[256-k]=c*c+d*d;
    }
}

}  // namespace

void build_hann_window(int window, std::vector<float> &out) {
    out.resize(window);
    // Matches torch.hann_window(window, periodic=True)
    for (int i = 0; i < window; i++) {
        out[i] = (float)(0.5 - 0.5 * std::cos(2.0 * PI * (double)i / (double)window));
    }
}

void build_mel_filters(const Config &cfg, std::vector<float> &out) {
    const int n_bins = cfg.n_fft / 2 + 1;
    const int n_mels = cfg.n_mels;
    out.assign((size_t)n_bins * n_mels, 0.0f);

    auto hz_to_mel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
    auto mel_to_hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };

    double m_min = hz_to_mel(cfg.f_min);
    double m_max = hz_to_mel(cfg.f_max);
    std::vector<double> pts(n_mels + 2);
    for (int i = 0; i < n_mels + 2; i++) {
        pts[i] = mel_to_hz(m_min + (m_max - m_min) * (double)i / (double)(n_mels + 1));
    }

    // Store as [n_mels, n_bins] for contiguous dot product per mel bin
    // Wait: let's store [n_mels, n_bins] + sparse [lo_bin, hi_bin] would be even faster,
    // here [n_mels, n_bins] is only 80*257*4 = 82 KB!
    for (int m = 0; m < n_mels; m++) {
        double lo = pts[m], mid = pts[m + 1], hi = pts[m + 2];
        float *row = out.data() + (size_t)m * n_bins;
        for (int k = 0; k < n_bins; k++) {
            double f = ((double)cfg.sample_rate * 0.5) * (double)k / (double)(n_bins - 1);
            double w = std::min((f - lo) / (mid - lo), (hi - f) / (hi - mid));
            row[k] = (float)std::max(0.0, w);
        }
    }
}

int compute_log_mel(const float *samples, int n_samples, const Config &cfg,
                    const float *hann_win, const float *mel_fb,
                    const float *mean, const float *std_dev,
                    float *out) {
    if (n_samples < cfg.window) return 0;
    const int T = (n_samples - cfg.window) / cfg.hop + 1;
    const int n_bins = cfg.n_fft / 2 + 1;
    const int n_mels = cfg.n_mels;
    const float log_floor = cfg.log_floor;

    // Precompute sparse non-zero range per mel filter (huge speedup: ~10 bins instead of 257!)
    int bin_lo[128], bin_hi[128];
    float inv_std[128];
    for (int m = 0; m < n_mels; m++) {
        const float *fb = mel_fb + (size_t)m * n_bins;
        int lo = 0, hi = n_bins - 1;
        while (lo < n_bins && fb[lo] == 0.0f) lo++;
        while (hi > lo && fb[hi] == 0.0f) hi--;
        bin_lo[m] = lo;
        bin_hi[m] = hi;
        inv_std[m] = 1.0f / std_dev[m];
    }

    int begin=0,end=n_samples;
    while(begin<end && samples[begin]==0.f)++begin;
    while(end>begin && samples[end-1]==0.f)--end;
    float silence[128];
    for(int m=0;m<n_mels;++m)silence[m]=(fast_logf(log_floor)-mean[m])*inv_std[m];
    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        alignas(16) float windowed[512];
        alignas(16) float power[260];
        for (int t = t0; t < t1; t++) {
            if(t*cfg.hop+cfg.window<=begin || t*cfg.hop>=end){
                std::memcpy(out+t*n_mels,silence,n_mels*sizeof(float));
                continue;
            }
            const float *src = samples + (size_t)t * cfg.hop;
            for (int i = 0; i < cfg.window; i++) windowed[i] = src[i] * hann_win[i];
            rfft512_power(windowed, cfg.window, power);
            float *dst = out + (size_t)t * n_mels;
            for (int m = 0; m < n_mels; m++) {
                const float *fb = mel_fb + (size_t)m * n_bins;
                float acc = 0.0f;
                int lo = bin_lo[m], hi = bin_hi[m];
                for (int k = lo; k <= hi; k++) acc += power[k] * fb[k];
                dst[m] = (fast_logf(acc + log_floor) - mean[m]) * inv_std[m];
            }
        }
    });

    return T;
}

}  // namespace detail
}  // namespace chibi_asr
