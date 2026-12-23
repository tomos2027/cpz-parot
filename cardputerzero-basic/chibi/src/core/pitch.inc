// ailog pitch refinement. Seven corrections in semitones per phone.
// Run after the acoustic heads so the two filter streams stay unchanged.
constexpr Dense f0Project = decoderLayer(after(hqPredict), C, 48);
constexpr Dense f0A = decoderLayer(after(f0Project), 320, 64);
constexpr Dense f0B = decoderLayer(after(f0A), 192, 64);
constexpr Dense f0Out = decoderLayer(after(f0B), 192, 16);
void refinePitch(int n, const int *id, const int *counts, const int *reduced) {
    float *seq = s->state + 128;
    float *window = s->wide;
    float *tmp = s->tmp;
    static_assert((MaxTokens + 4) * 64 <= F * C);
    static_assert(MaxTokens * 320 <= F * 640);
    dense<C, Set>(s->enc, tmp, n, f0Project);
    memset(seq - 128, 0, sizeof(float) * 128);
    memset(seq + n * 64, 0, sizeof(float) * 128);
    int at = 0;
    for (int i = 0; i < n; i++) {
        int m = reduced[i];
        float *x = seq + i * 64 + 48;
        memcpy(x - 48, tmp + i * 48, 48 * sizeof(float));
        for (int j = 0; j < 7; ++j)
            x[j] = m ? (s->pitch[at + std::min(j,m-1)] - 320) * .0125f : 0;
        x[7] = log1pf(counts[i]) - 2;
        x[8] = m * .25f;
        x[9] = id[i] < 8;
        x[10] = id[i] >= 8 && id[i] <= 12;
        x[11] = id[i] == 35;
        x[12] = id[i] == 1;
        x[13] = id[i] == 2;
        x[14] = std::min(i,12) * .125f;
        x[15] = std::min(n-i-1,12) * .125f;
        at += m;
    }
    for (int i = 0; i < n; ++i)
        memcpy(window + 320*i, seq + (i-2)*64, 320*sizeof(float));
    dense<320, Gelu>(window, seq, n, f0A);
    for (int i = 0; i < n; ++i)
        memcpy(window + 192*i, seq + (i-1)*64, 192*sizeof(float));
    dense<192, Gelu>(window, seq, n, f0B);
    for (int i = 0; i < n; ++i)
        memcpy(window + 192*i, seq + (i-1)*64, 192*sizeof(float));
    dense<192, Set>(window, tmp, n, f0Out);
    at = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < reduced[i]; ++j, ++at) {
            float correction = std::clamp(tmp[16*i+j], -4.f, 4.f);
            s->pitch[at] = std::clamp(s->pitch[at] * exp2f(correction / 12.f), 50.f, 1100.f);
        }
}
