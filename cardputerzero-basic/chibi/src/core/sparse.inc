// SPDX-License-Identifier: Apache-2.0
// The chibi-yomi FFN uses ReLU. Most of the 1024 inputs to its second
// projection are zero. Store one contiguous vector per input so that
// the zero rows need neither a memory fetch nor an accumulation.
void transposeDown(int8_t *data, Dense d) {
    auto tmp = reinterpret_cast<int8_t *>(s->wide);
    auto matrix = data + d.w;
    for (int i = 0; i < 1024; i += 32)
        for (int j = 0; j < D; j++)
            for (int k = 0; k < 32; k++)
                tmp[(i + k) * D + j] = matrix[j * 1024 + i + k];
    memcpy(matrix, tmp, 1024 * D);
}

void sparseBlock(const int8_t *a, const int8_t *b, int count, int *acc) {
    // Each QACC lane corresponds to one output. Input covers only
    // active rows, copied to a core-private internal SRAM tile.
    for (int j = 0; j < D; j += 16) {
#ifdef ESP_PLATFORM
        alignas(16) int v[16];
        asm volatile("mv x30,%[a]\n"
                     "mv x31,%[b]\n"
                     "mv x29,%[n]\n"
                     "li x28,256\n"
                     "li x27,1\n"
                     ".balign 4\n"
                     "esp.zero.qacc\n"
                     "1: esp.vld.128.xp q0,x31,x28\n"
                     "esp.vldbc.8.xp q1,x30,x27\n"
                     "addi x29,x29,-1\n"
                     "esp.vmulas.s8.qacc q0,q1\n"
                     "bnez x29,1b\n"
                     "mv x30,%[dst]\n"
                     "esp.st.qacc.l.l.128.ip x30,16\n"
                     "esp.st.qacc.l.h.128.ip x30,16\n"
                     "esp.st.qacc.h.l.128.ip x30,16\n"
                     "esp.st.qacc.h.h.128.ip x30,16\n" ::[a] "r"(a),
                     [b] "r"(b + j), [n] "r"(count), [dst] "r"(v)
                     : "x27", "x28", "x29", "x30", "x31", "memory");
        for (int k = 0; k < 16; k++)
            acc[j + k] += v[k];
#else
        for (int k = 0; k < 16; k++)
            for (int i = 0; i < count; i++)
                acc[j + k] += a[i] * b[i * D + j + k];
#endif
    }
}

void sparseDown(int n, Dense d, const float *wide) {
    both([&](int core) {
        auto &tile = local[core]->fc;
        for (int t = core * n / 2; t < (core + 1) * n / 2; t++) {
            auto input = wide + t * 1024;
            float peak = 1e-8f;
#pragma GCC unroll 8
            for (int i = 0; i < 1024; ++i)
                peak = std::max(peak, input[i]);
            float scale = peak * (1.f / 127), mult = 127 / peak;
            int acc[D] = {}, used = 0;
            for (int i = 0; i < 1024; i++) {
                if (input[i] <= 0)
                    continue;
                const auto value = nearest(input[i] * mult);
                if (!value)
                    continue;
                tile.weights[used] = value;
                copyAligned(tile.x + used * D, model + d.w + i * D, D);
                if (++used == sizeof(tile.x) / D) {
                    sparseBlock(tile.weights, tile.x, used, acc);
                    used = 0;
                }
            }
            if (used)
                sparseBlock(tile.weights, tile.x, used, acc);
            for (int j = 0; j < D; j++)
                s->state[t * D + j] += fp(d.b)[j] + float(acc[j]) * (scale * fp(d.scale)[j]);
        }
    });
}
