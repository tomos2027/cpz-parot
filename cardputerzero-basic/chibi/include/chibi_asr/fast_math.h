// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace chibi_asr {

inline int fast_round_i(float x) {
    return (int)(x >= 0.0f ? (x + 0.5f) : (x - 0.5f));
}

inline float fast_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2_HI = 0.693359375f;
    constexpr float LN2_LO = -2.12194440e-4f;

    float fx = x * LOG2E;
    int n = (int)(fx >= 0.0f ? (fx + 0.5f) : (fx - 0.5f));
    float fn = (float)n;
    float r = (x - fn * LN2_HI) - fn * LN2_LO;

    float p = 1.3888889e-3f;
    p = p * r + 8.3333333e-3f;
    p = p * r + 4.1666667e-2f;
    p = p * r + 1.6666667e-1f;
    p = p * r + 5.0000000e-1f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;

    uint32_t exp_bits = (uint32_t)(n + 127) << 23;
    float pow2n;
    std::memcpy(&pow2n, &exp_bits, sizeof(pow2n));
    return p * pow2n;
}

// The computation uses these instead of libm: glibc (host) and newlib (device) logf differ in the last bit, and that
// was enough to turn one streamed character of the 10 test sentences into another on the device (2026-12-22).
inline float fast_logf(float x) {
    if (x <= 0.0f) return -88.0f;
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    int e = (int)((bits >> 23) & 0xFF) - 127;
    bits = (bits & 0x007FFFFFu) | 0x3F800000u;
    float m;
    std::memcpy(&m, &bits, sizeof(m));

    if (m > 1.4142135623730951f) {
        m *= 0.5f;
        e += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float p = 0.14285714f;
    p = p * t2 + 0.18181818f;
    p = p * t2 + 0.22222222f;
    p = p * t2 + 0.28571429f;
    p = p * t2 + 0.40000000f;
    p = p * t2 + 0.66666667f;
    p = p * t2 + 2.0f;
    constexpr float LN2 = 0.6931471805599453f;
    return p * t + (float)e * LN2;
}

inline void fast_sincosf(float x, float *out_s, float *out_c) {
    constexpr float INV_HALF_PI = 0.6366197723675814f;
    constexpr float HALF_PI_HI = 1.5707963705062866f;
    constexpr float HALF_PI_LO = -4.3711390001862428e-8f;

    float fn = x * INV_HALF_PI;
    int q = (int)(fn >= 0.0f ? (fn + 0.5f) : (fn - 0.5f));
    float fq = (float)q;
    float r = (x - fq * HALF_PI_HI) - fq * HALF_PI_LO;
    float r2 = r * r;

    float s = ((-1.9515295891e-4f * r2 + 8.3321608736e-3f) * r2 - 1.6666654611e-1f) * r2 * r + r;
    float c = ((2.4433157118e-5f * r2 - 1.3887316255e-3f) * r2 + 4.1666645683e-2f) * r2 * r2 - 0.5f * r2 + 1.0f;

    int quad = q & 3;
    if (quad == 0) {
        *out_s = s; *out_c = c;
    } else if (quad == 1) {
        *out_s = c; *out_c = -s;
    } else if (quad == 2) {
        *out_s = -s; *out_c = -c;
    } else {
        *out_s = -c; *out_c = s;
    }
}

inline float fast_erff(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = x < 0.0f ? -x : x;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * fast_expf(-ax * ax);
    return sign * y;
}

inline float fast_sigmoidf(float x) {
    if (x >= 0.0f) {
        float e = fast_expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = fast_expf(x);
    return e / (1.0f + e);
}

inline float fast_siluf(float x) {
    return x * fast_sigmoidf(x);
}

struct ExpNegLut {
    static constexpr int N = 2048;
    static constexpr float XMIN = -16.0f;
    static constexpr float INV_STEP = (float)N / 16.0f;  // 128.0f
    float tab[N + 2];

    ExpNegLut() {
        tab[0] = 0.0f;
        for (int i = 1; i < N; i++) {
            tab[i] = fast_expf(XMIN + (float)i / INV_STEP);
        }
        tab[N] = 1.0f;
        tab[N + 1] = 1.0f;
    }

    inline float operator()(float x) const {
        if (x <= XMIN) return 0.0f;
        float p = (x - XMIN) * INV_STEP;
        int idx = (int)p;
        if (idx >= N) return 1.0f;
        float frac = p - (float)idx;
        return tab[idx] + frac * (tab[idx + 1] - tab[idx]);
    }
};

struct GeluLut {
    static constexpr int N = 2048;
    static constexpr float XMIN = -8.0f, XMAX = 8.0f;
    static constexpr float INV_STEP = (float)N / (XMAX - XMIN);  // 128.0
    float tab[N + 2];

    GeluLut() {
        for (int i = 0; i <= N; i++) {
            float x = XMIN + (float)i / INV_STEP;
            tab[i] = 0.5f * x * (1.0f + fast_erff(x * 0.7071067811865475244f));
        }
        tab[N + 1] = tab[N];
    }

    inline float operator()(float x) const {
        if (x <= XMIN) return 0.0f;
        if (x >= XMAX) return x;
        float p = (x - XMIN) * INV_STEP;
        int idx = (int)p;
        float frac = p - (float)idx;
        return tab[idx] + frac * (tab[idx + 1] - tab[idx]);
    }
};

struct SiluLut {
    static constexpr int N = 2048;
    static constexpr float XMIN = -12.0f, XMAX = 12.0f;
    static constexpr float INV_STEP = (float)N / (XMAX - XMIN);
    float tab[N + 2];

    SiluLut() {
        for (int i = 0; i <= N; i++) {
            float x = XMIN + (float)i / INV_STEP;
            tab[i] = fast_siluf(x);
        }
        tab[N + 1] = tab[N];
    }

    inline float operator()(float x) const {
        if (x <= XMIN) return 0.0f;
        if (x >= XMAX) return x;
        float p = (x - XMIN) * INV_STEP;
        int idx = (int)p;
        float frac = p - (float)idx;
        return tab[idx] + frac * (tab[idx + 1] - tab[idx]);
    }
};

struct SigmoidLut {
    static constexpr int N = 2048;
    static constexpr float XMIN = -12.0f, XMAX = 12.0f;
    static constexpr float INV_STEP = (float)N / (XMAX - XMIN);
    float tab[N + 2];

    SigmoidLut() {
        for (int i = 0; i <= N; i++) {
            float x = XMIN + (float)i / INV_STEP;
            tab[i] = fast_sigmoidf(x);
        }
        tab[N + 1] = 1.0f;
    }

    inline float operator()(float x) const {
        if (x <= XMIN) return 0.0f;
        if (x >= XMAX) return 1.0f;
        float p = (x - XMIN) * INV_STEP;
        int idx = (int)p;
        float frac = p - (float)idx;
        return tab[idx] + frac * (tab[idx + 1] - tab[idx]);
    }
};

const ExpNegLut &exp_neg_lut();
const GeluLut &gelu_lut();
const SiluLut &silu_lut();
const SigmoidLut &sigmoid_lut();

}  // namespace chibi_asr
