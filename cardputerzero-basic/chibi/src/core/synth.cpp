// SPDX-License-Identifier: Apache-2.0
// Source-filter synthesis ported from chibi-runtime signal.rs and model.rs.
// Copyright 2026 Sakasegawa. Adapted for あいろぐ.
#include "tts.h"
#include "compute.h"
#if defined(ESP_PLATFORM)
#include "esp_heap_caps.h"
#endif
namespace chibi {
namespace {
constexpr float Tau = 6.28318530718f;
constexpr int Slots = 2048;
float sine[Slots + 1];
#include "phase.inc"
float undo[80];
inline float sinTable(float pos) {
    int i = int(pos);
    float f = pos - i;
    i &= Slots - 1;
    return sine[i] + f * (sine[i + 1] - sine[i]);
}

inline Complex mul(Complex a, Complex b) { return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }

template <int N> struct Plan {
    Complex w[N / 2];
    float win[N], inv[N / 4], inv2[N / 2], sineWin[N];
    int rev[N];
    void init() {
        for (int i = 0; i < N; i++) {
            int j = 0;
            for (int bit = 1; bit < N; bit *= 2)
                j = j * 2 + !!(i & bit);
            rev[i] = j;
            win[i] = .5f - .5f * cosf(Tau * i / N);
            sineWin[i] = sqrtf(std::max(0.f,win[i]));
            if (i < N / 2)
                w[i] = {cosf(Tau * i / N), -sinf(Tau * i / N)};
        }
        for (int i = 0; i < N / 2; i++)
            inv2[i] = 1 / (win[i] * win[i] + win[i + N / 2] * win[i + N / 2]);
        for (int i = 0; i < N / 4; i++)
            inv[i] = 1 / (1.5f - win[i + 3 * N / 4] * win[i + 3 * N / 4]);
    }
    template <bool permute = true> void fft(Complex *a) const {
        if constexpr (permute) {
#pragma GCC unroll 4
            for (int i = 0; i < N; i++)
                if (rev[i] > i)
                    std::swap(a[i], a[rev[i]]);
        }
        // Fuse adjacent radix-2 stages. Avoid loading and storing the
        // intermediate butterfly values, including trivial first twiddles.
        for (int i = 0; i < N; i += 4) {
            auto u = a[i], v = a[i + 1], x = a[i + 2], y = a[i + 3];
            Complex l{u.r + v.r, u.i + v.i}, r{u.r - v.r, u.i - v.i};
            Complex p{x.r + y.r, x.i + y.i}, q{x.i - y.i, y.r - x.r};
            a[i] = {l.r + p.r, l.i + p.i};
            a[i + 1] = {r.r + q.r, r.i + q.i};
            a[i + 2] = {l.r - p.r, l.i - p.i};
            a[i + 3] = {r.r - q.r, r.i - q.i};
        }
        for (int h = 4; 4 * h <= N; h *= 4) {
            const int step = N / (4 * h);
            for (int i = 0; i < N; i += 4 * h) {
#pragma GCC unroll 2
                for (int k = 0; k < h; k++) {
                    auto t = a + i + k;
                    auto w1 = w[k * step], w2 = w[2 * k * step];
                    auto u = t[0], v = mul(t[h], w2), x = t[h * 2], y = mul(t[h * 3], w2);
                    Complex l{u.r + v.r, u.i + v.i}, r{u.r - v.r, u.i - v.i};
                    auto p = mul({x.r + y.r, x.i + y.i}, w1);
                    auto q = mul({x.i - y.i, y.r - x.r}, w1);
                    t[0] = {l.r + p.r, l.i + p.i};
                    t[h] = {r.r + q.r, r.i + q.i};
                    t[h * 2] = {l.r - p.r, l.i - p.i};
                    t[h * 3] = {r.r - q.r, r.i - q.i};
                }
            }
        }
        if constexpr (N == 512 || N == 128) {
            for (int k = 0; k < N / 2; k++) {
                auto x = a[k], y = mul(a[k + N / 2], w[k]);
                a[k] = {x.r + y.r, x.i + y.i};
                a[k + N / 2] = {x.r - y.r, x.i - y.i};
            }
        }
    }
};
Plan<512> voiced;
Plan<256> unvoiced;
Plan<128> shortNoise;
Plan<64> inverseNoise;

#if 1
// A table of partial cosine sums. Interpolate the folded cycle and
// fractional harmonic count at the original 24 kHz sample positions.
// Re-anchor pitch every eight samples to limit recurrence error.
constexpr int Grid = 1024, Harmonics = 64;
using Wave = float[Grid + 1];
Wave *waves;
// The noise generator restarts with the same seed on every utterance.
// Its unfiltered source is independent of phonemes and of the voice.
float *randomSource;
// Reduce log amplitude to an integer power of two and a residual
// bounded by ln(2)/512. The linear residual costs under 1 ppm.
uint32_t expBits[256];
inline float spectralExp(float logGain) {
    int k = nearest(logGain * (256.f / 0.69314718f));
    uint32_t bits = expBits[k & 255] + (uint32_t(k >> 8) << 23);
    float scale;
    memcpy(&scale, &bits, sizeof scale);
    return scale * (1.f + (logGain - k * (0.69314718f / 256)));
}
void pulseTable(const float *f0, int frames, float *dst) {
    float start = 0;
    for (int t = 0; t < frames; ++t) {
        const float a = logf(f0[t]);
        const float d = (logf(f0[std::min(t + 1, frames - 1)]) - a) / Hop;
        float sum = 0, carry = 0;
        float count = 11280.f / f0[t], gain = sqrtf(2 / count);
        const float ratio = expf(d), fall = 1 / ratio, rise = sqrtf(ratio);
        for (int j = 0; j < Hop; j += 8) {
            float f = fastExp(a + d * j);
            for (int k = 0; k < 8; k++) {
                float freq = f;
                f *= ratio;
                uint32_t inc = uint32_t(nearest(freq * (4294967296.f / Rate)));
                carry += float(inc & 65535);
                sum += float(inc >> 16);
                float phase = start + (sum + carry * (1.f / 65536)) * (1.f / 65536);
                float u = fabsf(phase - nearest(phase)) * (2 * Grid);
                int l = std::min(int(u), Grid - 1);
                float mix = u - l;
                int h = int(count);
                float z;
                if (h < Harmonics) {
                    auto row = waves[h] + l;
                    float x = row[0] + mix * (row[1] - row[0]);
                    auto other = waves[h + 1] + l;
                    float y = other[0] + mix * (other[1] - other[0]);
                    z = x + (count - h) * (y - x);
                } else {
                    float p = u * (Slots * .5f / Grid);
                    z = p < .01f ? float(h) : sinTable((h + .5f) * p) / (2 * sinTable(.5f * p)) - .5f;
                    z += (count - h) * sinTable((h + 1) * p + Slots * .25f);
                }
                *dst++ = z * gain;
                count *= fall;
                gain *= rise;
            }
        }
        start += (sum + carry * (1.f / 65536)) * (1.f / 65536);
        start -= int(start);
    }
}
#endif
void pulse(const float *f0, int frames, float *dst) {
    float start = 0;
    for (int t = 0; t < frames; t++) {
        float a = logf(f0[t]), d = (logf(f0[std::min(t + 1, frames - 1)]) - a) / (Hop);
        float sum = 0, carry = 0;
        for (int j = 0; j < Hop; j++) {
            float freq = fastExp(a + d * j);
            // Fixed-point cycle increments avoid drift and software doubles.
            uint32_t inc = uint32_t(nearest(freq * (4294967296.f / (Rate))));
            carry += float(inc & 65535);
            sum += float(inc >> 16);
            float phase = start + (sum + carry * (1.f / 65536)) * (1.f / 65536);
            phase -= int(phase);
            if (phase > .5f)
                phase -= 1;
            float count = (11280.f) / freq;
            int whole = int(count);
            float u = (phase + 1) * Slots;
            float denom = 2 * sinTable((1.f + phase * .5f) * Slots);
            float base =
                fabsf(phase) < 1e-5f ? float(whole) : sinTable((whole + .5f) * u + Slots * .5f) / denom - .5f;
            *dst++ = (base + (count - whole) * sinTable((whole + 1) * u + Slots * .25f)) * sqrtf(2 / count);
        }
        start += (sum + carry * (1.f / 65536)) * (1.f / 65536);
        start -= int(start);
    }
}
void white(int samples, float *out) {
    uint32_t state = 0x9E3779B9;
    auto uniform = [&]() {
        state += 0x6D2B79F5;
        uint32_t z = (state ^ (state >> 15)) * (state | 1);
        z ^= z + ((z ^ (z >> 7)) * (z | 61));
        return float(z ^ (z >> 14)) * (1.f / 4294967296.f);
    };
    for (int j = 0; j < samples; j += 2) {
        float r = sqrtf(-2 * logf(std::max(1e-9f, 1 - uniform())));
        float p = uniform() * Slots;
        out[j] = r * sinTable(p + Slots * .25f);
        out[j + 1] = r * sinTable(p);
    }
}

// Pack source and cepstrum into a single forward FFT. Extract the two
// spectra using conjugate symmetry and invert by conjugating the product.
template <int N, bool distilled = false>
void process(const Plan<N> &plan, int frames, const float *p, const float *source, float *out, bool fast,
#ifdef CHIBI_MAPPED
             int from = 0, int to = -1, int origin = 0, Complex *pair = nullptr) {
#else
             int from = 0, int to = -1, Complex *pair = nullptr) {
#endif
    constexpr int half = N / 2, hop = N / 4, steps = Hop / hop;
    int samples = frames * (Hop);
    // Each chunk owns [from,to) in the output. Re-evaluate the crossing
    // window to keep overlap-add in exactly the same order on both cores.
    if (to < 0)
        to = frames;
    memset(out + from * Hop, 0, (to - from) * (Hop) * sizeof(float));
    Complex a[N];
    const float *window=distilled ? plan.sineWin : plan.win;
    for (int f = from * steps; f < to * steps + 2; f += fast ? 2 : 1) {
        int first = f * hop - half;
        int sub = std::min(f, frames * steps - 1);
        int t = sub / steps;
        if constexpr (distilled) {
            // Skip windows with negligible predicted excitation.
            float logGain = N == 512 ? 2 * p[98 * t] + p[98 * t + 96 + sub % 2]
                                              : 2 * p[36 * t] + p[36 * t + 32 + sub % 4];
            if (logGain < -10.f)
                continue;
        }
        auto bin = [&](int j) -> Complex & { return a[distilled ? plan.rev[j] : j]; };
#pragma GCC unroll 4
        for (int j = 0; j < N; j++)
            bin(j) = {source[f * hop + j] * window[j], 0};
        if constexpr (N == 512) {
            auto h = p + 98 * t;
            auto next = p + 98 * std::min((sub + 1) / steps, frames - 1);
            bin(0).i = h[0] + next[0] + h[96 + sub % 2];
            // Restore the contribution of the omitted log-gain samples.
            if constexpr (distilled) {
                if (f < frames*steps) {
#ifdef CHIBI_MAPPED
                    auto prev = (t || origin) ? h-98 : h;
#else
                    auto prev = t ? h-98 : h;
#endif
                    float before=prev[0]+h[0]+prev[97];
                    float after=h[0]+h[98*int(t+1<frames)]+h[97];
                    bin(0).i=.6f*bin(0).i+.2f*(before+after);
                }
            }
            for (int j = 1; j < 80; j++)
                bin(j).i = (h[j] + next[j]) * undo[j];
            for (int j = 0; j < 16; j++)
                bin(N - 1 - j).i = (h[80 + j] + next[80 + j]) * undo[j + 1];
        } else {
            auto g = p + 36 * t;
            bin(0).i = 2 * g[0] + g[32 + sub % 4];
            if constexpr (distilled) {
                if (f < frames*steps) {
                    int u=sub%4;
#ifdef CHIBI_MAPPED
                    float before=u ? 2*g[0]+g[33] : (t || origin) ? 2*g[-36]+g[-1] : 2*g[0]+g[33];
#else
                    float before=u ? 2*g[0]+g[33] : t ? 2*g[-36]+g[-1] : 2*g[0]+g[33];
#endif
                    float after=2*g[0]+g[33+u];
                    bin(0).i=.6f*bin(0).i+.2f*(before+after);
                }
            }
            for (int j = 1; j < 32; j++)
                bin(j).i = g[j] * (2 * undo[j]);
        }
        plan.template fft<!distilled>(a);
#pragma GCC unroll 2
        for (int j = 0; j <= half; j++) {
            Complex l = a[j], r = a[(N - j) & (N - 1)];
            Complex x = {(l.r + r.r) * .5f, (l.i - r.i) * .5f};
            float bounded = std::clamp((l.i + r.i) * .5f, -14.f, 6.f);
#if 1
            float gain = (distilled ? spectralExp(bounded) : fastExp(bounded)) / N;
#else
            float gain = fastExp(bounded) / N;
#endif
            float phase = (r.r - l.r) * (.5f * Slots / Tau);
#if CHIBI_PHASE
            if constexpr (N == 512)
#ifdef CHIBI_MAPPED
                phase += (distilled ? smoothNoise : harmonicNoise)[(257*(f+origin*steps)+j)&16383] * phaseScale[j];
#else
                phase += (distilled ? smoothNoise : harmonicNoise)[(257*f+j)&16383] * phaseScale[j];
#endif
#endif
            phase += Slots * 32;
            Complex y;
            if constexpr (distilled) {
                int ix = int(phase);
                float frac = phase - ix;
                auto wave = [&](int offset) {
                    int i = (ix + offset) & (Slots - 1);
                    return sine[i] + frac * (sine[i + 1] - sine[i]);
                };
                y = mul(x, {gain * wave(Slots / 4), gain * wave(0)});
            } else
                y = mul(x, {gain * sinTable(phase + Slots * .25f), gain * sinTable(phase)});
            a[j] = {y.r, -y.i};
            if (j > 0 && j < half)
                a[N - j] = y;
        }
        int start = std::max(0, from * Hop - first), end = std::min(N, to * (Hop) - first);
        if constexpr (distilled) {
            // The inverse spectrum is conjugate symmetric. Pack its real
            // even and odd time samples into a single half-length FFT.
            // DC and Nyquist must be real in a packed real inverse FFT.
            if constexpr (distilled) a[0].i=a[half].i=0.f;
            Complex temp[distilled ? half : 1];
            auto packed = distilled ? temp : a;
            const auto &inverse = []() -> const auto & {
                if constexpr (N == 512)
                    return unvoiced;
                else if constexpr (N == 256)
                    return shortNoise;
                else
                    return inverseNoise;
            }();
#pragma GCC unroll 2
            for (int k = 0; k < half; k++) {
                Complex x = a[k], y = a[k + half];
                Complex odd = mul({x.r - y.r, x.i - y.i}, plan.w[k]);
                packed[distilled ? inverse.rev[k] : k] = {x.r + y.r - odd.i, x.i + y.i + odd.r};
            }
            inverse.template fft<!distilled>(packed);
            for (int j = start; j < end; j += 2) {
                out[first + j] += packed[j / 2].r * window[j];
                out[first + j + 1] += packed[j / 2].i * window[j + 1];
            }
        } else {
            // SPDX-License-Identifier: Apache-2.0
            // Forward FFT already combines source and cepstrum. In Full mode the
            // inverse transforms are real. Linearity lets one complex transform
            // produce the previous window in the real part and this one in the
            // imaginary part. Preserve the order of the two overlap-add passes.
            if (!fast && pair) {
                static_assert(steps % 2 == 0);
                // Imaginary endpoints would leak one frame into the other.
                a[0].i = a[half].i = 0.f;
                if (!(f & 1)) {
                    for (int k = 0; k < N; ++k)
                        pair[k] = a[k];
                    continue;
                }
                for (int k = 0; k < N; ++k)
                    pair[k] = {pair[k].r - a[k].i, pair[k].i + a[k].r};
                plan.fft(pair);
                const int prev = first - hop;
                for (int j = std::max(0, from * Hop - prev); j < std::min(N, to * Hop - prev); ++j)
                    out[prev + j] += pair[j].r * window[j];
                for (int j = start; j < end; ++j)
                    out[first + j] += pair[j].i * window[j];
                continue;
            }
            plan.fft(a);
            for (int j = start; j < end; j++)
                out[first + j] += a[j].r * window[j];
        }
    }
    if constexpr (distilled) return;
    if (fast) {
        for (int i = from * Hop; i < to * (Hop); i++)
            out[i] *= plan.inv2[i % half];
        return;
    }
    // Four overlapping squared Hann windows sum to 3/2 except at the start.
    for (int i = 0; i < hop; i++)
        out[i] *= plan.inv[i];
    for (int i = hop; i < samples; i++)
        out[i] *= 2.f / 3;
}
#ifdef CHIBI_MAPPED
template<int N>
void tiled(const Plan<N>& plan, int frames, const float *params, const float *src, float *dst,
           int from, int to, float *scratch) {
    constexpr int width = N==512 ? 98 : 36;
    static_assert((2*20*Hop+N+23*width)*sizeof(float) <= 54272);
    const int n=to-from;
    auto localSource=scratch;
    auto localOut=scratch+n*Hop+N;
    auto features=localOut+n*Hop;
    memcpy(localSource,src+from*Hop,(n*Hop+N)*sizeof(float));
    const int history=from>0;
    const int available=std::min(frames-from,n+2);
    memcpy(features,params+(from-history)*width,(available+history)*width*sizeof(float));
    process<N,true>(plan,available,features+history*width,localSource,localOut,true,0,n,from);
    memcpy(dst+from*Hop,localOut,n*Hop*sizeof(float));
}
#endif
} // namespace
void synthInit() {
    for (int i = 0; i <= Slots; i++)
        sine[i] = sinf(Tau * i / Slots);
    for (int i = 0; i < 80; i++)
        undo[i] = 2.f / (4 + i);
#if 1
    for (int j = 0; j < 256; ++j) {
        float val = exp2f(j / 256.f);
        memcpy(&expBits[j], &val, sizeof val);
    }
#ifdef ESP_PLATFORM
    waves = static_cast<Wave *>(heap_caps_calloc(Harmonics + 1, sizeof(Wave), MALLOC_CAP_SPIRAM));
#else
    waves = new Wave[Harmonics + 1]();
#endif
    if (waves)
        for (int h = 1; h <= Harmonics; ++h)
            for (int j = 0; j <= Grid; ++j)
                waves[h][j] = waves[h - 1][j] + cosf(Tau * .5f * h * j / Grid);
#ifdef ESP_PLATFORM
    randomSource = static_cast<float *>(heap_caps_malloc(MaxFrames * Hop * sizeof(float), MALLOC_CAP_SPIRAM));
    if (randomSource)
        white(MaxFrames * Hop, randomSource);
#endif
#endif
    voiced.init();
    unvoiced.init();
    shortNoise.init();
    inverseNoise.init();
}
#if 1
#ifdef CHIBI_MAPPED
void renderNoise(int frames, const float *params, float *source, float *out, float *scratch) {
#else
void renderNoise(int frames, const float *params, float *source, float *out) {
#endif
    const int samples = frames * Hop;
    memset(source, 0, 128 * sizeof(float));
    memset(source + 128 + samples, 0, 256 * sizeof(float));
    if (randomSource)
        memcpy(source + 128, randomSource, samples * sizeof(float));
    else
        white(samples, source + 128);
#ifdef CHIBI_MAPPED
    for (int a=0; a<frames; a+=20)
        tiled<256>(unvoiced, frames, params, source, out, a, std::min(a+20,frames), scratch);
#else
    process<256, true>(unvoiced, frames, params, source, out, true);
#endif
}
void excite(int frames, const float *f0, float *source) {
    memset(source, 0, 256 * sizeof(float));
    memset(source + 256 + frames * Hop, 0, 512 * sizeof(float));
    if (waves)
        pulseTable(f0, frames, source + 256);
    else
        pulse(f0, frames, source + 256);
}
#ifdef CHIBI_MAPPED
void renderVoiced(int frames, const float *params, const float *source, float *out, int from, int to, float *scratch) {
    tiled<512>(voiced, frames, params, source, out, from, to, scratch);
#else
void renderVoiced(int frames, const float *params, const float *source, float *out, int from, int to) {
    process<512, true>(voiced, frames, params, source, out, true, from, to);
#endif
}
#endif
void filter(int branch, int frames, const float *params, const float *f0, float *out, float *source,
            bool fast, Complex *pair) {
    int pad = branch ? 128 : 256, samples = frames * Hop;
    memset(source, 0, sizeof(float) * pad);
    memset(source + pad + samples, 0, sizeof(float) * pad * 2);
    if (branch) {
        white(samples, source + pad);
#ifdef CHIBI_MAPPED
        process(unvoiced, frames, params, source, out, fast, 0, -1, 0, pair);
#else
        process(unvoiced, frames, params, source, out, fast, 0, -1, pair);
#endif
    } else {
        pulse(f0, frames, source + pad);
#ifdef CHIBI_MAPPED
        process(voiced, frames, params, source, out, fast, 0, -1, 0, pair);
#else
        process(voiced, frames, params, source, out, fast, 0, -1, pair);
#endif
    }
}
} // namespace chibi
