// SPDX-License-Identifier: Apache-2.0
// Adapted from chibi-runtime crates/tts (Copyright 2026 Sakasegawa).
// Fixed graph, symmetric W8A8, bounded scratch, dual-core inference.
#include "tts.h"
#include "stream_weights.h"
#include "fast_s3.h"
#include "compute.h"
#include <cstddef>
#include <atomic>
#include <cstdio>
#ifdef ESP_PLATFORM
#include "esp_timer.h"
extern "C" const int8_t chibi_decoder[];
#ifndef CHIBI_MAPPED
#include "lzma/LzmaDec.h"
#include <cstdlib>
extern "C" const uint8_t chibi_weights_end[];
#endif
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#elif defined(CHIBI_CIRCLE)
// CPZ BASIC port (CardputerZero, Circle bare-metal AArch64):
// timer via chibi_time_i64(), plain heap allocations, single-core
// sequential both(). chibi_decoder stays a RAM buffer filled by
// bridge.cpp from the SD card.
extern "C" int8_t chibi_decoder[];
extern "C" bool chibi_decoder_loaded(void);
extern "C" int64_t chibi_time_i64(void);
#include <cstdlib>
#else
#include <chrono>
#endif

namespace chibi {
namespace {
#ifndef CHIBI_MAPPED
// Optional SRAM for the active layer. Long sequences use the PSRAM scratch.
float *hot;
constexpr int HotFloats = 16 * 1024;
#endif
struct Pair {
    int w, b;
};
struct Dense {
    int w, b, scale, in, out;
};
struct Block {
    Pair norm1;
    Dense qkv, att;
    Pair norm2, dw;
    Dense expand, project;
};
#include "layout.h"
constexpr int C = 192, F = MaxFrames;
const int8_t *model;
const uint8_t *packedVoice;
const float *fp(int off) { return reinterpret_cast<const float *>(model + off); }
template <int length> struct alignas(128) HeadRows {
    static constexpr int capacity = length;
    int8_t q[length][48], k[length][48];
#ifdef CHIBI_MAPPED
    int8_t v[48][length];
#else
    int8_t v[3][length * 16];
#endif
    float qs[length], ks[length], vs[48];
};
using Head = HeadRows<F>;
struct alignas(128) Scratch {
#ifdef CHIBI_MAPPED
    Head externalHeads[2];
#endif
    // Vocoding starts only after all acoustic features have been materialized.
    // Keep the expanded voice in the capture region until the last part.
    union {
        struct {
            float audio[2][F * Hop], source[2][F * Hop + 1024];
        };
        struct {
            float state[F * C], tmp[(F + 6) * C], y[F * C], wide[F * 640], enc[MaxTokens * C];
        };
    };

    float rot[F][48];
    alignas(128) int16_t pcm[F * Hop];

    float h[F * 98], g[F * 36], pitch[F];
#ifdef CHIBI_MAPPED
    union alignas(128) {
        uint8_t reused[2047104];
        uint16_t indices[F][640];
        int16_t capture[960000];
    };
#endif
    float orig[F][48];
    // Indices on the original time axis and the nearest retained row in
    // the zero-padded convolution input. Only used by FAST acoustics.
    uint16_t center[F], neighbor[F + 6];
};
Scratch *s;
Result stats;
// Shared scratch in internal SRAM. Reused between the attention and projection passes.
union alignas(128) Tile {
    Complex pair[512];
#ifndef CHIBI_MAPPED
    Head attention;
#else
    // The S3 reuses its matrix tile for one attention head per core.
    struct {
        enum { capacity = 128 };
        int8_t x[capacity / 2][C], weights[48][C];
        union {
            float values[capacity][48];
            struct {
                int8_t q[capacity][48], k[capacity][48];
            } rotated;
        } stage;
        int8_t v[48][capacity];
        float scales[capacity], qs[capacity], ks[capacity], vs[48];
    } compact;
    // Two 24-channel passes fit the 256-frame value projection in
    // the same bytes as the two 8-bit query/key matrices.
    struct {
        enum { capacity = 256 };
        int8_t weights[48][C];
        union {
            float values[capacity][24];
            struct {
                int8_t q[capacity][48], k[capacity][48];
            } rotated;
        } stage;
        int8_t v[48][capacity];
        float scales[capacity], qs[capacity], ks[capacity], vs[48];
    } extended;
    HeadRows<320> medium;
    struct {
        float input[32][256], weights[20][256];
    } classifier;
    struct {
        int8_t weights[10240], x[40960];
        float scales[64];
    } projection;
#endif
    struct {
#ifdef CHIBI_MAPPED
        union {
            int8_t weights[20480];
            struct {
                int8_t q[8][1024];
                int sum[8][256];
                alignas(16) int8_t row[256];
            } sharedDown;
        };
#else
        int8_t weights[20480];
#endif
#ifdef CHIBI_MAPPED
        union {
            int8_t x[32 * 1024]; // Two tiles together cover 102 rows of 640 channels.
            float relu[8][1024];
        };
#else
        int8_t x[48 * 1024];
#endif
        float scales[256];
    } fc;
};
Tile *local[2];
#ifdef CHIBI_MAPPED
// Auxiliary buffers are scratch for the current invocation only.
constexpr int ExtraBytes = 128 * C;
int8_t *extra[2];
static_assert(sizeof(Tile) == 54272);
#endif
float gelus[1025];

#ifdef ESP_PLATFORM
TaskHandle_t worker;
SemaphoreHandle_t finished;
void (*execute)(void *);
void *job;
void otherCore(void *) {
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        execute(job);
        xSemaphoreGive(finished);
    }
}
int64_t now() { return esp_timer_get_time(); }
#elif defined(CHIBI_CIRCLE)
int64_t now() { return chibi_time_i64(); }
#else
int64_t now() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
#endif
#if defined(ESP_PLATFORM) && defined(CHIBI_MAPPED)
// Only the producer dispatches jobs. A per-lambda timestamp would make
// each type of layer sleep independently, repeatedly in the same tick.
int64_t lastYield;
#endif
template <class Fn> void both(Fn fn) {
#ifdef ESP_PLATFORM
#ifdef CHIBI_MAPPED
    // Let the idle task and the Arduino event loop run on long sentences.
#ifdef CHIBI_MAPPED
    if (now() - lastYield >= 100000) {
#else
    if (now() - lastYield >= 40000) {
#endif
        vTaskDelay(1);
        lastYield = now();
    }
#endif
    job = &fn;
    execute = [](void *p) { (*static_cast<Fn *>(p))(1); };
    xTaskNotifyGive(worker);
    fn(0);
    xSemaphoreTake(finished, portMAX_DELAY);
#else
    fn(0);
    fn(1);
#endif
}
template <class Fn> void rows(int n, Fn fn) {
    both([&](int core) {
        for (int t = core * n / 2; t < (core + 1) * n / 2; ++t)
            fn(t);
    });
}

inline float gelu(float x) {
    if (x >= 5)
        return x;
    if (x <= -5)
        return 0;
    int i = nearest(x * 100) + 512;
    return gelus[i];
}
inline float quantize(const float *x, int8_t *q, int n) {
    float p0 = 1e-8f, p1 = p0, p2 = p0, p3 = p0;
    for (int i = 0; i < n; i += 4) {
        p0 = std::max(p0, fabsf(x[i]));
        p1 = std::max(p1, fabsf(x[i + 1]));
        p2 = std::max(p2, fabsf(x[i + 2]));
        p3 = std::max(p3, fabsf(x[i + 3]));
    }
    float peak = std::max(std::max(p0, p1), std::max(p2, p3));
    float mult = 127 / peak;
#pragma GCC unroll 4
    for (int i = 0; i < n; i++)
        q[i] = nearest(x[i] * mult);
    return peak * (1.0f / 127);
}
enum Mode { Set, Add, Gelu, Relu, PackedGelu };
#ifdef CHIBI_MAPPED
#include "s3/matrix.inc"
#else
#include "p4_mac.inc"
#endif
template <int K, Mode mode> void dense(const float *x, float *y, int n, Dense d) {
    auto start = now();
#ifdef CHIBI_MAPPED
    mappedDense<K, mode>([&](int t, int8_t *row) { return quantize(x + t * K, row, K); }, y, n, d);
#else
    // Stream each matrix stripe once, sharing activation tiles between
    // cores. Quantize only once even when the sequence is short.
    constexpr int cols = (sizeof(local[0]->fc.weights) / K) & ~15;
    constexpr int rowsPerCore = std::min(256, int(sizeof(local[0]->fc.x) / K));
    const float *b = fp(d.b), *scale = fp(d.scale);
    for (int base = 0; base < n; base += 2 * rowsPerCore) {
        const int count = std::min(2 * rowsPerCore, n - base);
        both([&](int core) {
            auto &tile = local[core]->fc;
            const int first = count * core / 2, last = count * (core + 1) / 2;
            for (int t = first; t < last; t++)
                tile.scales[t - first] = quantize(x + (base + t) * K, tile.x + (t - first) * K, K);
        });
        both([&](int core) {
            const int mid = (d.out / 2 + 7) & ~15;
            const int end = core ? d.out : mid;
            auto *weights = local[core]->fc.weights;
            for (int j0 = core ? mid : 0; j0 < end; j0 += cols) {
                const int width = std::min(cols, end - j0);
                float bias[cols], gain[cols];
                memcpy(bias, b + j0, width * sizeof(float));
                memcpy(gain, scale + j0, width * sizeof(float));
                copyAligned(weights, model + d.w + j0 * K, width * K);
                for (int half = 0; half < 2; ++half) {
                    const auto &in = local[half]->fc;
                    const int first = count * half / 2, last = count * (half + 1) / 2;
                    for (int t = first; t < last; t++) {
                        auto *dst = y + (base + t) * d.out + j0;
                        const float a = in.scales[t - first];
                        const auto *input = in.x + (t - first) * K;
                        auto store = [&](int j, int v) {
#ifdef ESP_PLATFORM
                            // Preserve the P4 reference kernel's rounding order:
                            // scale the integer sum first, then fuse the bias.
                            float base = bias[j];
                            if constexpr (mode == Add)
                                base += dst[j];
                            float z = __builtin_fmaf(a * float(v), gain[j], base);
#else
                            float z = bias[j] + float(v) * (a * gain[j]);
#endif
                            if constexpr (mode == Gelu)
                                z = gelu(z);
                            if constexpr (mode == Relu)
                                z = std::max(z, 0.f);
#ifndef ESP_PLATFORM
                            if constexpr (mode == Add)
                                z += dst[j];
#endif
                            dst[j] = z;
                        };
                        int j = 0;
                        for (; j + 16 <= width; j += 16) {
                            alignas(16) int v[16];
                            mac16(input, weights + j * K, K, v);
#pragma GCC unroll 4
                            for (int k = 0; k < 16; ++k)
                                store(j + k, v[k]);
                        }
                        for (; j < width; ++j)
                            store(j, dot<K>(input, weights + j * K));
                    }
                }
            }
        });
    }
#endif
    stats.matrix += now() - start;
}

template <int N> void norm(const float *x, float *out, Pair p) {
    float sum = 0, square = 0;
#pragma GCC unroll 4
    for (int i = 0; i < N; i++) {
        sum += x[i];
        square += x[i] * x[i];
    }
    float m = sum / N;
    float k = 1 / sqrtf(std::max(0.f, square / N - m * m) + 1e-5f);
#pragma GCC unroll 4
    for (int i = 0; i < N; i++)
        out[i] = (x[i] - m) * k * fp(p.w)[i] + fp(p.b)[i];
}
void small(const float *x, float *out, Pair p, int inputs, int outputs) {
    for (int i = 0; i < outputs; i++) {
        float sum = fp(p.b)[i];
        for (int j = 0; j < inputs; j++)
            sum += x[j] * fp(p.w)[i * inputs + j];
        out[i] = sum;
    }
}
template <class Data, class Rotated> void mixHead(int h, int n, Data &a, const Rotated &qk) {
    const int padded = (n + 31) & ~31;
    float scores[F];
    alignas(16) int8_t probs[F] = {};
    for (int t = 0; t < n; t++) {
        float peak = -1e30f;
#pragma GCC unroll 2
        for (int j = 0; j < n; j++) {
            float score = dot<48>(qk.q[t], qk.k[j]) * a.ks[j] * a.qs[t];
            scores[j] = score;
            peak = std::max(peak, score);
        }
        int sum = 0;
        for (int j = 0; j < n; j++) {
            float diff = scores[j] - peak;
            int p = diff < -5.54f ? 0 : nearest(127 * fastExp(diff));
            probs[j] = p;
            sum += p;
        }
        float inv = 1.f / sum;
#ifndef CHIBI_MAPPED
        for (int i = 0; i < 48; i += 16) {
            alignas(16) int total[16];
            mac16(probs, a.v[i / 16], padded, total);
#pragma GCC unroll 4
            for (int j = 0; j < 16; ++j)
                s->y[t * C + h * 48 + i + j] = total[j] * inv * a.vs[i + j];
        }
#else
        for (int i = 0; i < 48; i++) {
            int total = 0;
            int j = 0;
            for (; j + 128 <= padded; j += 128)
                total += dot<128>(probs + j, a.v[i] + j);
            if (j + 64 <= padded) {
                total += dot<64>(probs + j, a.v[i] + j);
                j += 64;
            }
            if (j < padded)
                total += dot<32>(probs + j, a.v[i] + j);
            s->y[t * C + h * 48 + i] = total * inv * a.vs[i];
        }
#endif
    }
}
template <class Storage> void head(int h, int n, Storage &a) {
    // The last dimension of Q/K is 48. Pad the time dimension of V to 32.
    int padded = (n + 31) & ~31;
    float vpeak[48] = {};
    for (int t = 0; t < n; t++) {
        float *q = s->wide + t * 576 + h * 48;
        float *k = q + C;
        for (int i = 0; i < 48; i += 2) {
            float c = s->rot[t][i], sn = s->rot[t][i + 1];
            for (float *z : {q, k}) {
                float r = z[i] * c - z[i + 1] * sn;
                z[i + 1] = z[i] * sn + z[i + 1] * c;
                z[i] = r;
            }
        }
        a.qs[t] = quantize(q, a.q[t], 48) * (1.f / sqrtf(48.f));
        a.ks[t] = quantize(k, a.k[t], 48);
        for (int i = 0; i < 48; i++)
            vpeak[i] = std::max(vpeak[i], fabsf(k[C + i]));
    }
#ifdef CHIBI_MAPPED
    // Keep the stride across the external QKV matrix out of the inner loop.
    // Each 48-float V row is fetched in a single sequential pass.
    float factors[48];
    for (int i = 0; i < 48; ++i) {
        factors[i] = 127 / std::max(vpeak[i], 1e-8f);
        a.vs[i] = 1 / factors[i];
        memset(a.v[i] + n, 0, padded - n);
    }
    for (int t = 0; t < n; ++t) {
        const float *v = s->wide + t * 576 + h * 48 + 2 * C;
        for (int i = 0; i < 48; ++i)
            a.v[i][t] = nearest(v[i] * factors[i]);
    }
#else
    for (int i = 0; i < 48; i += 16) {
        float factors[16];
        for (int k = 0; k < 16; ++k) {
            factors[k] = 127 / std::max(vpeak[i + k], 1e-8f);
            a.vs[i + k] = 1 / factors[k];
        }
        auto dst = a.v[i / 16];
        for (int t = 0; t < n; ++t) {
            auto src = s->wide + t * 576 + h * 48 + 2 * C + i;
#pragma GCC unroll 4
            for (int k = 0; k < 16; ++k)
                dst[t * 16 + k] = nearest(src[k] * factors[k]);
        }
        memset(dst + n * 16, 0, (padded - n) * 16);
    }
#endif
    mixHead(h, n, a, a);
}
#ifdef CHIBI_MAPPED
#include "s3/attention.inc"
#endif
template <size_t Count>
void stack(int n, const Block (&blocks)[Count], Pair finalNorm, bool sparse = false) {
    auto x = s->state;
    auto y = s->y;
#ifndef CHIBI_MAPPED
    bool resident = hot && n * 2 * C <= HotFloats;
    if (resident) {
        x = hot;
        y = hot + n * C;
        memcpy(x, s->state, n * C * sizeof(float));
    }
#endif
    auto z = s->tmp + 3 * C;
    memset(s->tmp, 0, 3 * C * sizeof(float));
    memset(z + n * C, 0, 3 * C * sizeof(float));
    for (const auto &b : blocks) {
#ifdef CHIBI_MAPPED
        if (n <= local[0]->compact.capacity || (n <= local[0]->extended.capacity && extra[0] && extra[1])) {
            auto begin = now();
            if (n <= local[0]->compact.capacity)
                compactAttention<false>(x, n, b.norm1, b.qkv);
            else
                compactAttention<true>(x, n, b.norm1, b.qkv);
            stats.attention += now() - begin;
        } else
#endif
        {
            rows(n, [&](int t) { norm<C>(x + t * C, y + t * C, b.norm1); });
            dense<C, Set>(y, s->wide, n, b.qkv);
            auto start = now();
            both([&](int core) {
                for (int h = core; h < 4; h += 2)
#ifdef CHIBI_MAPPED
                    if (n <= local[core]->medium.capacity)
                        head(h, n, local[core]->medium);
                    else
                        head(h, n, s->externalHeads[core]);
#else
                    head(h, n, local[core]->attention);
#endif
            });
#ifndef CHIBI_MAPPED
            if (resident)
                memcpy(y, s->y, n * C * sizeof(float));
#endif
            stats.attention += now() - start;
        }
        dense<C, Add>(y, x, n, b.att);
        rows(n, [&](int t) { norm<C>(x + t * C, z + t * C, b.norm2); });
        auto convolve = [&](int t, float *out) {
            const float *a[7];
            for (int j = 0; j < 7; j++)
                a[j] = s->tmp + (sparse ? s->neighbor[s->center[t] + j] : t + j) * C;
            const float *w = fp(b.dw.w);
            for (int i = 0; i < C; i++) {
                float f = fp(b.dw.b)[i];
                for (int j = 0; j < 7; j++)
                    f += w[j * C + i] * a[j][i];
                out[i] = f;
            }
        };
#ifdef CHIBI_MAPPED
        // Quantize each convolution output before evicting it from SRAM.
        auto expansion = now();
        mappedDense<C, PackedGelu>(
            [&](int t, int8_t *q) {
                float row[C];
                convolve(t, row);
                return quantize(row, q, C);
            },
            s->wide, n, b.expand);
        stats.matrix += now() - expansion;
#else
        rows(n, [&](int t) { convolve(t, y + t * C); });
        dense<C, Gelu>(y, s->wide, n, b.expand);
#endif
#ifdef CHIBI_MAPPED
        const auto projection = now();
        mappedDense<640, Add>(
            [&](int t, int8_t *q) {
                const uint16_t *codes = geluRow(t);
                const float mult = 127 / std::max(geluPeak[0][t], geluPeak[1][t]);
                for (int i = 0; i < 640; ++i) {
                    const unsigned k = codes[i];
                    const float value = k <= 1024 ? gelus[k] : k == 1025 ? 0.f : s->wide[t * 640 + i];
                    q[i] = nearest(value * mult);
                }
                return std::max(geluPeak[0][t], geluPeak[1][t]) * (1.f / 127);
            },
            x, n, b.project);
        stats.matrix += now() - projection;
#else
        dense<640, Add>(s->wide, x, n, b.project);
#endif
    }
    rows(n, [&](int t) { norm<C>(x + t * C, s->state + t * C, finalNorm); });
}
int durations(int n, const int *id, int *counts) {
    memcpy(s->enc, s->state, n * C * sizeof(float));
    // Use 3 consecutive rows as the input of each duration convolution.
    // Overlapping windows need their own per-window activation scale.
    for (int layer = 0; layer < 2; layer++) {
        const int width = layer ? 128 : C;
        auto a = s->tmp;
        memset(a, 0, width * sizeof(float));
        memcpy(a + width, layer ? s->y : s->enc, n * width * sizeof(float));
        memset(a + (n + 1) * width, 0, width * sizeof(float));
#ifdef CHIBI_MAPPED
        auto window = [&](int t, int8_t *q) { return quantize(a + t * width, q, 3 * width); };
        if (!layer)
            mappedDense<576, Gelu>(window, s->y, n, conv1);
        else
            mappedDense<384, Gelu>(window, s->y, n, conv2);
#else
        for (int i = 0; i < n; i++)
            memcpy(s->wide + i * 3 * width, a + i * width, 3 * width * sizeof(float));
        if (!layer)
            dense<576, Gelu>(s->wide, s->y, n, conv1);
        else
            dense<384, Gelu>(s->wide, s->y, n, conv2);
#endif
        for (int i = 0; i < n; i++)
            norm<128>(s->y + i * 128, s->y + i * 128, layer ? duration_norm2 : duration_norm1);
    }
    int frames = 0;
    for (int i = 0; i < n; i++) {
        float d[2];
        small(s->y + i * 128, d, duration_out, 128, 2);
        bool keep = id[i] == 1 || id[i] == 2 || id[i] == 4 || id[i] >= 8 || d[1] > 0;
        counts[i] = keep ? std::max(1, nearest(expm1f(std::clamp(d[0], 0.f, 5.993961f)))) : 0;
        frames += counts[i];
    }
    return frames;
}
#if !defined(CHIBI_TEACHER) && CHIBI_DISTILL
#include "decoder.inc"
#endif
int hex(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    return -1;
}
} // namespace

int8_t *borrowTile(int i){return reinterpret_cast<int8_t*>(local[i]);}
uint8_t *layerMemory(){
    static_assert(offsetof(Scratch,capture)-offsetof(Scratch,state)>=2097152+840000);
    return reinterpret_cast<uint8_t*>(s)+offsetof(Scratch,state)+2097152;
}
int16_t *captureBuffer(){return s->capture;}
void *recognitionMemory(){
    static_assert(sizeof(s->state)+sizeof(s->tmp)+sizeof(s->y)+sizeof(s->wide)>=2097152);
    return s->state;
}
bool init(const void *weights) {
#ifdef ESP_PLATFORM
#ifdef CHIBI_MAPPED
    const auto p = weights;
#else
    auto p = heap_caps_aligned_alloc(128, modelBytes, MALLOC_CAP_SPIRAM);
#endif
    s = (Scratch *)heap_caps_aligned_alloc(128, sizeof(Scratch), MALLOC_CAP_SPIRAM);
    if (!s || !p)
        return false;

    finished = xSemaphoreCreateBinary();
    if (!finished ||
        xTaskCreatePinnedToCore(otherCore, "tts_worker", 20480, nullptr, 5, &worker, 1) != pdPASS)
        return false;
#elif defined(CHIBI_CIRCLE)
#if !defined(CHIBI_TEACHER) && CHIBI_DISTILL
    // bridge.cpp loads decoder.bin from the SD card into the static
    // chibi_decoder[] buffer (decoder.inc) before calling init().
    if (!chibi_decoder_loaded())
        return false;
#endif
#ifndef CHIBI_MAPPED
    auto p = new int8_t[modelBytes];
#endif
    s = new Scratch;
    if (!s)
        return false;
#else
#if !defined(CHIBI_TEACHER) && CHIBI_DISTILL
    FILE *f = fopen("work/decoder.bin", "rb");
    if (!f)
        return false;
    bool loaded = fread(chibi_decoder, 1, sizeof chibi_decoder, f) == sizeof chibi_decoder;
    fclose(f);
    if (!loaded)
        return false;
#endif
#ifndef CHIBI_MAPPED
    auto p = new int8_t[modelBytes];
#endif
    s = new Scratch;
#endif
    for (auto &tile : local) {
#ifdef ESP_PLATFORM
        tile = static_cast<Tile *>(
            heap_caps_aligned_alloc(128, sizeof(Tile), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
#ifdef CHIBI_MAPPED
        if (!tile)
            tile = static_cast<Tile *>(heap_caps_aligned_alloc(128, sizeof(Tile), MALLOC_CAP_SPIRAM));
#endif
        if (!tile)
            return false;
#else
        tile = new Tile;
#endif
    }
#ifdef CHIBI_MAPPED
    // Leave internal SRAM for the second inference worker and I2S.
    extra[0]=extra[1]=nullptr;
    packedVoice = static_cast<const uint8_t*>(weights);
    model = static_cast<const int8_t *>(weights);
    if (!model)
        return false;
#else
    auto src = static_cast<const uint8_t *>(weights);
    auto dst = static_cast<int8_t *>(p);
#ifdef ESP_PLATFORM
    // Independent 256 KiB blocks decode straight into the final PSRAM buffer.
    const ISzAlloc alloc{[](ISzAllocPtr, size_t n) { return std::malloc(n); },
                         [](ISzAllocPtr, void *ptr) { std::free(ptr); }};
    for (int pos = 0; pos < modelBytes; pos += 262144) {
        if (src + 4 > chibi_weights_end)
            return false;
        uint32_t bytes;
        memcpy(&bytes, src, sizeof(bytes));
        src += sizeof(bytes);
        if (bytes < 13 || bytes > size_t(chibi_weights_end - src))
            return false;
        const SizeT expected = std::min(262144, modelBytes - pos);
        SizeT size = expected, packed = bytes - 13;
        ELzmaStatus status;
        int code = LzmaDecode(reinterpret_cast<Byte *>(dst + pos), &size, src + 13, &packed, src, 5,
                              LZMA_FINISH_END, &status, &alloc);
        if (code != SZ_OK || status != LZMA_STATUS_FINISHED_WITH_MARK || size != expected)
            return false;
        src += bytes;
        vTaskDelay(1);
    }
    if (src != chibi_weights_end)
        return false;
#else
    int pos = 0;
    for (auto &range : compressed) {
        int off = range[0], size = range[1];
        memcpy(dst + pos, src, off - pos);
        src += off - pos;
        for (int j = 0; j < size; j += 8) {
            unsigned a = src[0] | src[1] << 8 | src[2] << 16;
            unsigned b = (src[2] >> 4) | (src[3] << 4) | (src[4] << 12);
            for (int i = 0; i < 4; i++) {
                dst[off + j + i] = int((a >> (5 * i)) & 31) - 15;
                dst[off + j + 4 + i] = int((b >> (5 * i)) & 31) - 15;
            }
            src += 5;
        }
        pos = off + size;
    }
    memcpy(dst + pos, src, modelBytes - pos);
#endif
#if !defined(CHIBI_TEACHER) && CHIBI_DISTILL
#ifdef ESP_PLATFORM
    hot = static_cast<float *>(
        heap_caps_aligned_alloc(128, HotFloats * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    packedDecoder = static_cast<int8_t *>(heap_caps_aligned_alloc(128, after(f0Out), MALLOC_CAP_SPIRAM));
#else
    hot = new float[HotFloats];
    packedDecoder = new int8_t[after(f0Out)];
#endif
    if (!packedDecoder)
        return false;
    memcpy(packedDecoder, chibi_decoder, after(f0Out));
    for (auto d : {hqProject, hqA, hqB, hqC, hqPredict, f0Project, f0A, f0B, f0Out})
        stripe(packedDecoder, d);
#endif
    for (auto d : {conv1, conv2, harmonic, noise})
        stripe(dst, d);
    auto packStack = [&](const auto &layers) {
        for (const auto &l : layers)
            for (auto d : {l.qkv, l.att, l.expand, l.project})
                stripe(dst, d);
    };
    packStack(encoder);
    packStack(prosody_stack);
    packStack(acoustic_stack);
    model = dst;
#endif
    for (int i = 0; i < 1025; i++) {
        float x = (i - 512) * .01f;
        gelus[i] = .5f * x * (1 + erff(x * .70710678f));
    }
    for (int t = 0; t < F; t++)
        for (int i = 0; i < 48; i += 2) {
            float theta = t * powf(10000.f, -i / 48.f);
            s->rot[t][i] = cosf(theta);
            s->rot[t][i + 1] = sinf(theta);
        }
    memcpy(s->orig, s->rot, sizeof s->rot);
    synthInit();
#ifndef CHIBI_CIRCLE
    printf("model=%d scratch=%u\n", modelBytes, unsigned(sizeof(Scratch)));
#endif
    return true;
}

Result speak(const char *line, bool fast, bool distilled, bool reuseWeights) {
    if (!distilled || !CHIBI_DISTILL) return {};
    if (distilled) fast = true;
    auto start = now();
    // Capture, Yomi weights, encoder weights and vocoder buffers have
    // disjoint lifetimes. The decoder uses its own read-only mapping.
    if(!reuseWeights){timing::Scope time(timing::tts);
    auto page=streamed::decode(packedVoice,s->reused,212352);
    streamed::decode(page,s->reused+212352,1660928);}
    model=reinterpret_cast<int8_t*>(s->reused);
    stats = {};
    if (!line || strncmp(line, "S ", 2))
        return {};
    line += 2;
    size_t len = strlen(line);
    if (len < 6 || len % 2 || len > 2 * MaxTokens)
        return {};
    int n = len / 2;
    int id[MaxTokens], counts[MaxTokens];
    int owner[F];
    bool phone = false;
    for (int t = 0; t < n; t++) {
        int hi = hex(line[2 * t]), lo = hex(line[2 * t + 1]);
        if (hi < 0 || lo < 0)
            return {};
        int v = hi * 16 + lo;
        id[t] = v >> 2;
        if (id[t] >= 53 || !id[t] || (id[t] == 1) != (t == 0) || (id[t] == 2) != (t == n - 1))
            return {};
        phone |= id[t] >= 8;
        for (int i = 0; i < C; i++)
            s->state[t * C + i] = fp(tokens)[id[t] * C + i] + fp(stress)[(v & 3) * C + i] + fp(voices)[C + i];
    }
    if (!phone)
        return {};
    memcpy(s->rot, s->orig, n * sizeof s->rot[0]);
    stack(n, encoder, encoder_norm);
    int frames = durations(n, id, counts);
    if (frames < 1 || frames > F)
        return {};
#ifdef CHIBI_TEACHER
    memcpy(teacherCounts, counts, n * sizeof(int));
#endif
    auto encoded = now();
    const int outputFrames = frames;
    int reduced[MaxTokens];
    int64_t predicted;
#if !defined(CHIBI_TEACHER) && CHIBI_DISTILL
    if (distilled)
        decode(n, id, counts, reduced, frames, predicted);
    else
#endif
    {
        int at = 0, src = 0;
        for (int t = 0; t < n; t++) {
            int k = counts[t];
            for (int j = 0; j < k; j++, at++) {
                int pos = src + j;
                float r = (j + .5f) / k;
                float in[] = {r, 1 - r, log1pf(float(k)) * .25f};
                auto x = s->state + at * C;
                small(in, x, frame_position, 3, C);
                for (int i = 0; i < C; i++)
                    x[i] += s->enc[t * C + i] + fp(frame_voices)[C + i];
                owner[at] = id[t];
                s->center[at] = pos;
                memcpy(s->rot[at], s->orig[pos], sizeof s->rot[0]);
            }
            src += k;
        }
        for (int i = 0; i < 3; i++)
            s->neighbor[i] = s->neighbor[outputFrames + 3 + i] = 0;
        frames = at;
        stack(frames, prosody_stack, prosody_stack_norm);
        rows(frames, [&](int t) {
            float p[3], out[C];
            float *x = s->state + t * C;
            small(x, p, prosody_head, C, 3);
            s->pitch[t] = std::clamp(200 * expf(p[0]), 50.f, 1100.f);
            p[0] = std::clamp(p[0], -2.f, 1.8f);
            p[1] = (p[1] > 0 || (owner[t] >= 8 && owner[t] <= 12)) ? 1.f : 0.f;
            p[2] = std::clamp(p[2], -4.5f, 3.f);
            small(p, out, prosody_projection, 3, C);
            for (int i = 0; i < C; i++)
                x[i] += out[i];
        });
        predicted = now();
        // FAST retains the original FULL pitch contour.
        // Retain both boundaries of every phone and never decimate across them.
        if (fast) {
            int dst = 0, src = 0;
            for (int t = 0; t < n; ++t) {
                int k = counts[t];
                int m = id[t] < 8 ? std::min(k, 5) : std::min(k, std::max(4, (k + 1) / 2));
                reduced[t] = m;
                for (int j = 0; j < m; ++j, ++dst) {
                    int pos = src + (m == 1 ? 0 : (j * (k - 1) + (m - 1) / 2) / (m - 1));
                    s->center[dst] = pos;
                    if (dst != pos) {
                        memcpy(s->state + dst * C, s->state + pos * C, C * sizeof(float));
                        memcpy(s->rot[dst], s->orig[pos], sizeof s->rot[0]);
                    }
                }
                // Seven taps always cover +/-3 original frames, even in a pause.
                for (int j = 0; j < k; j++)
                    s->neighbor[src + j + 3] =
                        dst - m + (k < 2 ? 0 : (j * (m - 1) + (k - 1) / 2) / (k - 1)) + 3;
                src += k;
            }
            for (int i = 0; i < 3; i++)
                s->neighbor[i] = s->neighbor[outputFrames + 3 + i] = 0;
            frames = dst;
        }
        stack(frames, acoustic_stack, acoustic_stack_norm, fast);
        dense<C, Set>(s->state, s->h, frames, harmonic);
        dense<C, Set>(s->state, s->g, frames, noise);
    }
    if (fast) {
        // Expand in reverse so each frame can be interpolated in place.
        int src = frames, dst = outputFrames;
        for (int t = n - 1; t >= 0; t--) {
            int k = counts[t], m = reduced[t];
            src -= m;
            dst -= k;
            for (int j = k - 1; j >= 0; j--) {
                float r = k < 2 ? 0.f : float(j * (m - 1)) / (k - 1);
                int lo = src + int(r), hi = std::min(lo + 1, src + m - 1);
                float f = r - int(r);
                auto interp = [&](float *a, int width) {
                    for (int i = 0; i < width; i++)
                        a[(dst + j) * width + i] = a[lo * width + i] * (1 - f) + a[hi * width + i] * f;
                };
                interp(s->h, 98);
                interp(s->g, 36);
                if (distilled)
                    interp(s->pitch, 1);
            }
        }
        frames = outputFrames;
    }
#if defined(CHIBI_TEACHER) && defined(FULL_TEACHER)
    // Training targets are the FULL network's outputs before the vocoder.
    stats.samples = frames * Hop;
    return stats;
#endif
    auto features = now();
#if 1
    if (fast) {
        // The worker starts on noise, then helps with the harmonic signal.
        // Until the pulse train is ready no chunk can be claimed. If the
        // worker finishes early, the producer can still render all chunks.
        std::atomic<int> next{F};
        both([&](int core) {
            if (core)
#ifdef CHIBI_MAPPED
                renderNoise(frames, s->g, s->source[1], s->audio[1], reinterpret_cast<float*>(local[core]));
#else
                renderNoise(frames, s->g, s->source[1], s->audio[1]);
#endif
            else {
                excite(frames, s->pitch, s->source[0]);
                next.store(0, std::memory_order_release);
            }
#ifdef CHIBI_MAPPED
            constexpr int chunk = 20;
#else
            constexpr int chunk = 24;
#endif
            for (;;) {
                int start = next.fetch_add(chunk, std::memory_order_acq_rel);
                if (start >= frames)
                    break;
#ifdef CHIBI_MAPPED
                renderVoiced(frames, s->h, s->source[0], s->audio[0], start, std::min(frames, start + chunk), reinterpret_cast<float*>(local[core]));
#else
                renderVoiced(frames, s->h, s->source[0], s->audio[0], start, std::min(frames, start + chunk));
#endif
            }
        });
    } else
#endif
        both([&](int core) {
            filter(core, frames, core ? s->g : s->h, s->pitch, s->audio[core], s->source[core], fast, local[core]->pair);
        });
    const int samples = frames * Hop;
    float *wave = s->audio[0];
    float peaks[2];
    both([&](int core) {
        float peak = .99f;
        for (int i = core * samples / 2; i < (core + 1) * samples / 2; i++) {
            float v = s->audio[0][i] + s->audio[1][i];
            int edge = i < counts[0] * 128 ? counts[0] * 64 : counts[n - 1] * 64;
            int pos = i < counts[0] * 128 ? i : samples - i;
            if (pos < 2 * edge)
                v *= pos <= edge ? 0.f : .5f - .5f * cosf(3.14159265f * (pos - edge) / edge);
            wave[i] = v;
            peak = std::max(peak, fabsf(v));
        }
        peaks[core] = peak;
    });
    float gain = 32438.f / std::max(peaks[0], peaks[1]);
    both([&](int core) {
        for (int i = core * samples / 2; i < (core + 1) * samples / 2; i++)
            s->pcm[i] = nearest(wave[i] * gain);
    });
    // Align the mouth to the original token durations, even in FAST mode.
    int frame = 0;
    for (int t = 0; t < n; ++t) {
        const int vowel = id[t] >= 8 && id[t] < 18 ? (id[t] - 8) % 5 : -1;
        for (int j = 0; j < counts[t]; ++j, ++frame) {
            int amplitude = 0;
            for (int i = 0; i < Hop; i += 4)
                amplitude += std::abs(int(s->pcm[frame * Hop + i]));
            amplitude /= Hop / 4;
            if (amplitude < 260 || id[t] < 8 || id[t] == 35 || id[t] == 36 || id[t] == 28)
                stats.mouth[frame] = 0;
            else if (vowel >= 0)
                stats.mouth[frame] = 6 + 2 * vowel + (amplitude > 3500);
            else
                stats.mouth[frame] = std::min(3, 1 + amplitude / 1500);
        }
    }
    stats.pcm = s->pcm;
    stats.samples = samples;
    auto end = now();
    stats.elapsed = end - start;
    stats.encoder = encoded - start;
    stats.prosody = predicted - encoded;
    stats.acoustic = features - predicted;
    stats.vocoder = end - features;
    return stats;
}
} // namespace chibi

#ifdef CHIBI_YOMI
#include "yomi.inc"
#endif
