// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdint>
#if defined(FULL_TEACHER) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif
namespace chibi {
// Dense matrix rows and activation tiles are 16-byte aligned.
inline void copyAligned(int8_t *dst, const int8_t *src, int bytes) {
#if defined(CONFIG_IDF_TARGET_ESP32S3)
    if (bytes > 0 && !(bytes % 64)) {
        const auto end = src + bytes;
        asm volatile("1: ee.vld.128.ip q0,%[src],16\n"
                     "ee.vld.128.ip q1,%[src],16\n"
                     "ee.vld.128.ip q2,%[src],16\n"
                     "ee.vld.128.ip q3,%[src],16\n"
                     "ee.vst.128.ip q0,%[dst],16\n"
                     "ee.vst.128.ip q1,%[dst],16\n"
                     "ee.vst.128.ip q2,%[dst],16\n"
                     "ee.vst.128.ip q3,%[dst],16\n"
                     "bne %[src],%[end],1b\n"
                     : [src] "+&a"(src), [dst] "+&a"(dst)
                     : [end] "a"(end) : "memory");
        return;
    }
#elif defined(ESP_PLATFORM)
    if (!(bytes % 64)) {
        const auto end = src + bytes;
        asm volatile("mv x30,%[src]\n"
                     "mv x31,%[dst]\n"
                     ".balign 4\n"
                     "1: esp.vld.128.ip q0,x30,16\n"
                     "esp.vld.128.ip q1,x30,16\n"
                     "esp.vld.128.ip q2,x30,16\n"
                     "esp.vld.128.ip q3,x30,16\n"
                     "esp.vst.128.ip q0,x31,16\n"
                     "esp.vst.128.ip q1,x31,16\n"
                     "esp.vst.128.ip q2,x31,16\n"
                     "esp.vst.128.ip q3,x31,16\n"
                     "bne x30,%[end],1b\n" ::[src] "r"(src),
                     [dst] "r"(dst), [end] "r"(end)
                     : "x30", "x31", "memory");
        return;
    }
#endif
    memcpy(dst, src, bytes);
}
inline int nearest(float x) {
#if defined(CONFIG_IDF_TARGET_ESP32S3)
    int a;
    asm("round.s %0,%1,0" : "=a"(a) : "f"(x));
    return a;
#elif defined(ESP_PLATFORM)
    int a;
    asm("fcvt.w.s %0,%1,rne" : "=r"(a) : "f"(x));
    return a;
#else
    return (int)nearbyintf(x);
#endif
}
// Small bounded inputs (log gain, softmax, log pitch).
inline float fastExp(float x) {
    int n = nearest(x * 1.44269504f);
    float r = x - n * 0.69314718f;
    uint32_t u = uint32_t(n + 127) << 23;
    float scale;
    memcpy(&scale, &u, sizeof(u));
    return scale * (1 + r * (1 + r * (.5f + r * (.16666667f + r * (.04166667f + .00833333f * r)))));
}
template <int N> inline __attribute__((always_inline)) int dot(const int8_t *a, const int8_t *b) {
    static_assert(N % 16 == 0 && N >= 32);
    int sum = 0;
#if defined(CONFIG_IDF_TARGET_ESP32S3)
    // Rotate register pairs so the next load is independent of the
    // previous multiply. Keep the tail in bounds even for the 48-wide head.
    asm volatile("ee.zero.accx\n"
                 "ee.vld.128.ip q0,%[a],16\n"
                 "ee.vld.128.ip q1,%[b],16\n"
                 "ee.vld.128.ip q2,%[a],16\n"
                 "ee.vld.128.ip q3,%[b],16\n"
                 ".rept %c[n]\n"
                 "ee.vmulas.s8.accx.ld.ip q0,%[a],16,q0,q1\n"
                 "ee.vld.128.ip q1,%[b],16\n"
                 "ee.vmulas.s8.accx.ld.ip q2,%[a],16,q2,q3\n"
                 "ee.vld.128.ip q3,%[b],16\n"
                 ".endr\n"
                 ".if %c[odd]\n"
                 "ee.vmulas.s8.accx.ld.ip q0,%[a],16,q0,q1\n"
                 "ee.vld.128.ip q1,%[b],16\n"
                 ".endif\n"
                 "ee.vmulas.s8.accx q2,q3\n"
                 "ee.vmulas.s8.accx q0,q1\n"
                 "nop\n nop\n rur.accx_0 %[sum]\n"
                 : [sum] "=a"(sum), [a] "+&a"(a), [b] "+&a"(b)
                 : [n] "i"(N / 32 - 1), [odd] "i"(N % 32)
                 : "memory");
#elif defined(ESP_PLATFORM)
    // Both pointers are 16-byte aligned. Two interleaved register pairs;
    // the load fused to each MAC replaces the just consumed input.
    asm volatile("mv x30,%[a]\n"
                 "mv x31,%[b]\n"
                 ".balign 4\n"
                 "esp.zero.xacc\n"
                 "esp.vld.128.ip q0,x30,16\n"
                 "esp.vld.128.ip q1,x31,16\n"
                 "esp.vld.128.ip q2,x30,16\n"
                 "esp.vld.128.ip q3,x31,16\n"
                 ".rept %c[count]\n"
                 "esp.vmulas.s8.xacc.ld.ip q0,x30,16,q0,q1\n"
                 "esp.vld.128.ip q1,x31,16\n"
                 "esp.vmulas.s8.xacc.ld.ip q2,x30,16,q2,q3\n"
                 "esp.vld.128.ip q3,x31,16\n"
                 ".endr\n"
                 "esp.vmulas.s8.xacc q0,q1\n"
                 "esp.vmulas.s8.xacc q2,q3\n"
                 ".if %c[odd]\n"
                 "esp.vld.128.ip q0,x30,16\n"
                 "esp.vld.128.ip q1,x31,16\n"
                 "esp.vmulas.s8.xacc q0,q1\n"
                 ".endif\n"
                 "esp.movx.r.xacc.l x30\n"
                 "mv %[sum],x30\n"
                 : [sum] "=r"(sum)
                 : [a] "r"(a), [b] "r"(b), [count] "i"(N / 32 - 1), [odd] "i"(N % 32)
                 : "x30", "x31", "memory");
#elif defined(FULL_TEACHER) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    for (int i = 0; i < N; i += 16)
        acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
    sum = vaddvq_s32(acc);
#else
    for (int i = 0; i < N; ++i)
        sum += a[i] * b[i];
#endif
    return sum;
}
} // namespace chibi
