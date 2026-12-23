// SPDX-License-Identifier: Apache-2.0
// Port of chibi-runtime crates/yomi and js/frontend.js (Copyright 2026 Sakasegawa).
// Modified by ailog for ESP32 memory limits and two-core inference.
// Included in tts.cpp to reuse both cores, the PIE kernels, and TTS scratch.
// read() and speak() are exclusively owned by the same producer task.
#include "yomi.h"
#ifndef CHIBI_MAPPED
#ifdef ESP_PLATFORM
#include "esp_rom_crc.h"
#else
#include <zlib.h>
#endif
#endif
#ifdef CHIBI_CIRCLE
// CPZ BASIC port: vTaskDelay replaced by chibi_yield() (bridge.cpp).
extern "C" void chibi_yield(void);
#define vTaskDelay(x) chibi_yield()
#endif
namespace chibi::yomi {
namespace {
struct Attention {
    Dense qkv, out;
};
struct Layer {
    Pair pre;
    Attention self;
    Pair post;
    Attention cross;
    Pair ff;
    Dense up, down;
};
namespace w {
#include "expanded_layout.h"
#include "echo_layout.h"
}
constexpr int D = 256, Limit = 32, Slots = 6, MaxMora = 96, MaxRows = Limit * Slots;
static_assert(MaxRows * D <= F * C && MaxRows * 1024 <= F * 640 && Limit * D <= MaxTokens * C);
const int8_t *weights;
template <int N> void lookup(int row, int off, int scale, float *dst, bool add) {
    float a = fp(scale)[row];
    auto p = model + off + row * N;
    for (int i = 0; i < N; i++)
        dst[i] = (add ? dst[i] : 0) + p[i] * a;
}
int argmax(const float *x, int n) { return int(std::max_element(x, x + n) - x); }
void attend(float *state, float *temp, int n, Pair normData, Attention a, int memory = 0, int encRow = 0) {
    rows(n, [&](int i) { norm<D>(state + i * D, temp + i * D, normData); });
    int m = memory ? memory : n;
    auto q = s->wide;
#ifndef CHIBI_MAPPED
    if (hot && (memory ? n + 2 * m : n * 3) * D <= HotFloats)
        q = hot;
#endif
    auto kv = q + D;
    int qStep = 3 * D, kvStep = qStep;
    if (memory) {
        Dense d = a.qkv;
        d.out = D;
        dense<D, Set>(temp, q, n, d);
        qStep = D;
        kvStep = 2 * D;
        kv = q + n * D;
        d.w += D * D;
        d.b += D * 4;
        d.scale += D * 4;
        d.out = 2 * D;
        dense<D, Set>(s->enc + encRow * D, kv, m, d);
    } else
        dense<D, Set>(temp, q, n, a.qkv);
    // 64 channels per head. Keep each head's scores and values in SRAM.
    both([&](int core) {
        auto &tile = local[core]->fc;
        auto keys = tile.weights;
        auto values = tile.x;
        const int padded = (m + 31) & ~31;
        alignas(16) int8_t query[64], prob[MaxRows] = {};
        float scores[MaxRows], ks[MaxRows], vs[64];
        for (int h = core * 64; h < D; h += 128) {
            for (int j = 0; j < m; j++)
                ks[j] = quantize(kv + j * kvStep + h, keys + j * 64, 64);
#ifdef CHIBI_MAPPED
            float multiplier[64];
            std::fill_n(vs, 64, 1e-8f);
            for (int j = 0; j < m; ++j) {
                const auto *v = kv + j * kvStep + h + D;
                for (int i = 0; i < 64; ++i)
                    vs[i] = std::max(vs[i], fabsf(v[i]));
            }
            for (int i = 0; i < 64; ++i) {
                multiplier[i] = 127 / vs[i];
                vs[i] /= 127;
                memset(values + i * padded + m, 0, padded - m);
            }
            for (int j = 0; j < m; ++j) {
                const auto *v = kv + j * kvStep + h + D;
                for (int i = 0; i < 64; ++i)
                    values[i * padded + j] = nearest(v[i] * multiplier[i]);
            }
#else
            for (int i = 0; i < 64; i += 16) {
                float factors[16] = {};
                for (int j = 0; j < m; ++j) {
                    auto src = kv + j * kvStep + h + D + i;
#pragma GCC unroll 4
                    for (int k = 0; k < 16; ++k)
                        factors[k] = std::max(factors[k], fabsf(src[k]));
                }
                for (int k = 0; k < 16; ++k) {
                    float peak = std::max(factors[k], 1e-8f);
                    vs[i + k] = peak / 127;
                    factors[k] = 127 / peak;
                }
                auto dst = values + i * padded;
                for (int j = 0; j < m; ++j) {
                    auto src = kv + j * kvStep + h + D + i;
#pragma GCC unroll 4
                    for (int k = 0; k < 16; ++k)
                        dst[j * 16 + k] = nearest(src[k] * factors[k]);
                }
                memset(dst + m * 16, 0, (padded - m) * 16);
            }
#endif
            for (int r = 0; r < n; r++) {
                float scale = quantize(q + r * qStep + h, query, 64) * .125f;
                float best = -1e30f;
                for (int j = 0; j < m; j++) {
                    scores[j] = dot<64>(query, keys + j * 64) * scale * ks[j];
                    best = std::max(best, scores[j]);
                }
                int sum = 0;
                for (int j = 0; j < m; j++) {
                    float v = scores[j] - best;
                    prob[j] = v < -5.54f ? 0 : nearest(127 * fastExp(v));
                    sum += prob[j];
                }
                float inv = 1.f / sum;
#ifndef CHIBI_MAPPED
                for (int i = 0; i < 64; i += 16) {
                    alignas(16) int total[16];
                    mac16(prob, values + i * padded, padded, total);
#pragma GCC unroll 4
                    for (int k = 0; k < 16; ++k)
                        temp[r * D + h + i + k] = total[k] * inv * vs[i + k];
                }
#else
                for (int i = 0; i < 64; i++) {
                    int total = 0;
                    for (int j = 0; j < padded; j += 32)
                        total += dot<32>(prob + j, values + i * padded + j);
                    temp[r * D + h + i] = total * inv * vs[i];
                }
#endif
            }
        }
    });
    dense<D, Add>(temp, state, n, a.out);
}
#ifdef CHIBI_MAPPED
#include "s3/reading.inc"
#else
#include "sparse.inc"
#endif
// Each projection group is expanded to row-major W8A8 just before
// use. Meta and embeddings stay valid until all readings are complete.
void loadGroup(int page,int bytes){
    timing::Scope time(timing::yomi);
    vTaskDelay(1);
    const int n=bytes/32;
    auto src=streamed::base+yomiPages[page];
    auto *mul=reinterpret_cast<uint8_t*>(s->wide), *mid=mul+n,*q=mid+n;
    src=streamed::decode(src,mul,n);
    src=streamed::decode(src,mid,n);
    streamed::decode(src,q,16*n);
    int8_t *out=const_cast<int8_t*>(weights)+w::widen.w;
    both([&](int core){
    int start=core*n/2, end=(core+1)*n/2;
    auto *input=q+16*start;
    auto *dst=out+32*start;
    for(int i=start;i<end;i++){
        int slope=mul[i]*8,center=(int(mid[i])-128)*64;
        for(int j=0;j<16;j++){
            int v=*input++;
            dst[j]=std::clamp((((v&15)-8)*slope+center+64)>>7,-127,127);
            dst[j+16]=std::clamp((((v>>4)-8)*slope+center+64)>>7,-127,127);
        }
        dst+=32;
    }
    });
}
void layer(int n, Layer l, int page, int memory = 0,int row=0,int encRow=0) {
    if(page>=0)loadGroup(page,memory?1048576:786432);
    int delta=l.self.qkv.w-w::widen.w;
    for(auto d:{&l.self.qkv,&l.self.out,&l.up,&l.down})d->w-=delta;
    if(memory){l.cross.qkv.w-=delta;l.cross.out.w-=delta;}
    float *state=s->state+row*D,*temp=s->y;
    attend(state,temp,n,l.pre,l.self);
    if(memory)attend(state,temp,n,l.post,l.cross,memory,encRow);
    rows(n,[&](int i){norm<D>(state+i*D,temp+i*D,memory?l.ff:l.post);});
    dense<D,Relu>(temp,s->wide,n,l.up);
    dense<1024,Add>(s->wide,state,n,l.down);
}
bool letter(unsigned c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
int dictionary(const char *) {return -1;}
int normalize(const char *text, uint32_t *out, int &ending) {
    uint32_t raw[Limit + 1] = {};
    int size = 0;
    auto p = (const uint8_t *)text;
    while (*p) {
        uint32_t c = *p++;
        if (c >= 128) {
            int n = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : 1;
            if (c < 0xc2 || c > 0xf4)
                return 0;
            c &= (1u << (6 - n)) - 1;
            for (int j = 0; j < n; j++) {
                if ((*p & 192) != 128)
                    return 0;
                c = (c << 6) | (*p++ & 63);
            }
            if ((n == 2 && c < 2048) || (n == 3 && c < 65536) || (c >= 0xd800 && c <= 0xdfff) || c > 0x10ffff)
                return 0;
        }
        if (c >= 0xff01 && c <= 0xff5e)
            c -= 0xfee0;
        if (c == 0x3000 || c == 9)
            c = 32;
        if (c == 32 && (!size || raw[size - 1] == 32))
            continue;
        if (size == Limit || c < 32)
            return 0;
        raw[size++] = c;
    }
    if (size && raw[size - 1] == 32)
        size--;
    if (!size)
        return 0;
    uint32_t last = raw[size - 1];
    if (last != '!' && last != '?' && last != U'。' && last != U'、' && last != ',' && last != U'…' &&
        last != '.') {
        if (size == Limit)
            return 0;
        raw[size++] = U'。';
    }
    ending = 5;
    for (int i = size - 1; i >= 0; i--) {
        auto c = raw[i];
        if (c == '?') {
            ending = 6;
            break;
        }
        if (c == '!')
            ending = 7;
        else if (c != U'。' && c != U'、' && c != ' ' && c != ',' && c != U'」')
            break;
    }
    int n = 0;
    for (int i = 0; i < size;) {
        if (letter(raw[i])) {
            char key[Limit + 1] = {};
            int chosen = -1, stop = i;
            for (int j = i; j < size && (letter(raw[j]) || raw[j] == ' '); j++) {
                key[j - i] = char(raw[j] | 32);
                if (letter(raw[j]) && (j + 1 == size || !letter(raw[j + 1]))) {
                    int off = dictionary(key);
                    if (off >= 0) {
                        chosen = off;
                        stop = j + 1;
                    }
                }
            }
            if (chosen >= 0) {
                for (auto a = model + chosen; *a; a++) {
                    if (n == Limit)
                        return 0;
                    out[n++] = w::kana[int(*a)];
                }
                i = stop;
                continue;
            }
            while (i < size && letter(raw[i])) {
                if (n == Limit)
                    return 0;
                out[n++] = raw[i++];
            }
        } else {
            if (n == Limit)
                return 0;
            out[n++] = raw[i++];
        }
    }
    return n;
}
struct Syllable {
    int id, onset, end, pitch, sep;
    bool fall, longer, quiet;
};
bool phones(Syllable *m, int count, int ending, Reading &out) {
    int start = 0;
    while (start < count) {
        int end = start, drop = -1, vowel = 0;
        do {
            auto &a = m[end];
            if (a.fall && drop < 0)
                drop = end;
            if (!a.end)
                a.end = end > start && m[end - 1].end == 35 ? 35 : vowel;
            if (!a.end)
                return false;
            if (a.longer && end && !a.onset) {
                int prev = m[end - 1].end;
                if ((prev == 12 && a.end == 10) || (prev == 11 && a.end == 9))
                    a.end = prev;
            }
            if (a.end >= 8 && a.end <= 12)
                vowel = a.end;
        } while (!m[end++].sep && end < count);
        if (drop == end - 1)
            drop = -1;
        for (int j = start; j < end; j++) {
            bool high = drop == start ? j == start : j > start && (drop < 0 || j <= drop);
            m[j].pitch = (j == drop || (j == end - 1 && m[j].fall)) ? 3 : high ? 2 : 1;
        }
        start = end;
    }
    auto voiceless = [](int c) {
        return c == 18 || c == 20 || c == 22 || c == 25 || c == 27 || c == 32 || c == 37 || c == 38 ||
               c == 39 || c == 40 || c == 42 || c == 44 || c == 48 || c == 49 || c == 51;
    };
    auto candidate = [&](int k) { return (m[k].end == 9 || m[k].end == 10) && voiceless(m[k].onset); };
    auto final = [&](int k) { return k + 1 == count || m[k].sep == 5; };
    auto can = [&](int k) {
        return final(k) ? m[k].onset == 20 && m[k].end == 10
                        : m[k].pitch != 3 && m[k + 1].end != 36 && voiceless(m[k + 1].onset);
    };
    for (int i = 0; i < count; i++) {
        if (!candidate(i) || (i && m[i - 1].quiet) || !can(i))
            continue;
        if (!final(i)) {
            int c = m[i + 1].onset;
            if ((c == 20 || c == 37 || c == 25 || c == 32 || c == 42 || c == 48) && candidate(i + 1) &&
                can(i + 1))
                ++i;
        }
        m[i].quiet = true;
    }
    char *p = out.phones;
    *p++ = 'S';
    *p++ = ' ';
    auto emit = [&](int id, int pitch) {
        if (p - out.phones >= 2 + MaxTokens * 2)
            return false;
        constexpr char hex[] = "0123456789abcdef";
        *p++ = hex[id >> 2];
        *p++ = hex[(id % 4) * 4 + pitch];
        return true;
    };
    emit(1, 0);
    for (int i = 0; i < count; i++) {
        auto &a = m[i];
        if (a.onset && !emit(a.onset, a.pitch))
            return false;
        if (!emit(a.end + (a.quiet ? 5 : 0), a.pitch))
            return false;
        if (a.sep && !emit(a.sep, 0))
            return false;
    }
    return emit(ending, 0) && emit(2, 0);
}
int8_t (*readWeights)[D];
float *readScales;
void embed(const uint32_t *ids,int n,float *dst){
    auto alphabet = reinterpret_cast<const uint32_t *>(model + w::alphabet);
    for (int i = 0; i < n; i++) {
        // SPDX-License-Identifier: Apache-2.0
        // Only expand the 96 values that correspond to the character being read.
        // Use precisely the same Q7 affine transform as the original startup path.
        const auto end = alphabet + w::echoChars;
        const auto entry = std::lower_bound(alphabet + 2, end, ids[i]);
        const int j = entry != end && *entry == ids[i] ? int(entry - alphabet) : 1;
        const float scale = fp(w::charsScale)[j];
        for (int t = 0; t < 3; ++t) {
            struct Block { int16_t mul, offset; uint8_t q[16]; } block;
            static_assert(sizeof(Block) == 20);
            memcpy(&block, model + w::chars + j * 60 + t * 20, sizeof(block));
            auto decode = [&](int v) {
                return std::clamp((v * block.mul + block.offset + 64) >> 7, -127, 127) * scale;
            };
            auto out = s->y + i * 96 + t * 32;
            for (int h = 0; h < 16; ++h) {
                out[h] = decode(block.q[h] & 15);
                out[h + 16] = decode(block.q[h] >> 4);
            }
        }
    }
    dense<96, Set>(s->y, dst, n, w::widen);
    for (int i = 0; i < n; i++)
        lookup<D>(i, w::pos, w::posScale, dst + i * D, true);
}
bool makeMora(const uint8_t *symbols,int size,const bool *pause,Syllable *m,bool *spokenBreak,int &count,float *dst){

    for (int i = 0; i < size; i++) {
        int id = 1;
        for (int j = 2; j < 180; j++) {
            auto v = w::morae[j];
            if (v.first != symbols[i])
                continue;
            if (!v.second)
                id = j;
            else if (i + 1 < size && !pause[i+1] && symbols[i + 1] == v.second) {
                id = j;
                i++;
                break;
            }
        }
        if (id == 1 || count >= MaxMora)
            return false;
        lookup<D>(id, w::mora, w::moraScale, dst + count * D, false);
        lookup<D>(count, w::mpos, w::mposScale, dst + count * D, true);
        spokenBreak[count]=pause[i+1];
        m[count++] = {id, w::morae[id].onset, w::morae[id].end, 0, 0, false, false, false};
    }
    if (!count)
        return false;
    return true;
}
bool finish(const float *src,Syllable *m,const bool *spokenBreak,int count,int ending,Reading &out){
    char *p = out.tokens;
    for (int i = 0; i < count; i++) {
        float x[D], scores[3];
        norm<D>(src + i * D, x, w::normAccent);
        auto classify = [&](Pair head, int k) {
            small(x, scores, head, D, k);
            return argmax(scores, k);
        };
        auto &a = m[i];
        a.fall = classify(w::fall, 2);
        a.longer = classify(w::longVowel, 2);
        int b = i + 1 == count ? 0 : spokenBreak[i] ? 2 : classify(w::boundary, 3);
        a.sep = b == 1 ? 3 : b == 2 ? 5 : 0;
        auto v = w::morae[a.id];
        if (p - out.tokens + 8 >= int(sizeof out.tokens))
            return false;
        for (int t : {v.first, v.second})
            if (t) {
                auto c = w::kana[t];
                *p++ = 0xe0 | (c >> 12);
                *p++ = 0x80 | ((c >> 6) & 63);
                *p++ = 0x80 | (c & 63);
            }
        if (a.fall)
            *p++ = 39;
        if (b)
            *p++ = b == 1 ? '/' : '_';
    }
    return phones(m, count, ending, out);
}
bool infer(const char *text, Reading &out, bool compactReading, const char *kana=nullptr, bool reuseContext=false) {
    uint32_t ids[Limit];
    int ending = 0, n = normalize(text, ids, ending);
    if (!n)
        return false;
#ifdef CHIBI_MAPPED
    if (compactReading) {
        for (int i=0; i<n; ++i) {
            auto c=ids[i];
            // Preserve context for counters and ambiguous verb readings.
            if ((c>='0' && c<='9') ||
                (c>=0x3400 && c<=0x9fff && i+1<n && ids[i+1]==U'れ')) {
                compactReading=false;
                break;
            }
            if (c<0x3400 || c>0x9fff) continue;
            if (!i) continue;
            auto prev=ids[i-1];
            bool compound=i>=2 && ids[i-2]>=0x3400 && ids[i-2]<=0x9fff &&
                prev>=U'ぁ' && prev<=U'ゖ' && prev!=U'と' && prev!=U'の' &&
                prev!=U'に' && prev!=U'で' && prev!=U'は' && prev!=U'を' && prev!=U'も';
            if (compound || prev==U'お' || prev==U'ご' || prev==U'が') {
                compactReading=false;
                break;
            }
        }
    }
#endif
    if(!reuseContext){
    loadGroup(0,24576);
    embed(ids,n,s->state);
    for (auto &l : w::encoder)
        layer(n, l,2+(&l-w::encoder));
    memcpy(s->enc, s->state, n * D * sizeof(float));
    }
    int size=0;
    bool pause[MaxRows+1]={};
    uint8_t symbols[MaxRows+1]={};
    if(kana){
    while(*kana) {
        auto p=reinterpret_cast<const uint8_t*>(kana);
        if(*p=='_') {pause[size]=true; ++kana; continue;}
        if((*p>>4)!=14 || (p[1]&192)!=128 || (p[2]&192)!=128)return false;
        uint32_t c=((*p&15)<<12)|((p[1]&63)<<6)|(p[2]&63);
        kana+=3;
        if(c==U'？'){ending=6;continue;}
        if(c==U'、'){pause[size]=true;continue;}
        if(c==U'。')continue;
        int token=0;
        for(int k=1;k<92;k++)if(w::kana[k]==c){token=k;break;}
        if(!token || size==MaxMora)return false;
        symbols[size++]=token;
    }
    }else{
    uint8_t which[Limit];
    // Ambiguous particles are usually resolved by the contextual
    // embedding. A small margin needs the full slot decoder and context.
    int unknown = 0;
    for (int i = 0; i < n; i++) {
        auto c = ids[i];
#ifdef CHIBI_MAPPED
        // The slot decoder may align some kanji sounds with adjacent kana.
        // Keep these kana in the neural decoder, including voiced okurigana.
        auto kanji = [&](int j) { return j >= 0 && j < n && ids[j] >= 0x3400 && ids[j] <= 0x9fff; };
        bool particle = c == U'の' || c == U'を' || c == U'に' || c == U'と' ||
                        c == U'で' || c == U'も' || c == U'は' || c == U'へ';
        bool adjacent = (kanji(i-1) || kanji(i+1)) && !particle && c>=U'ぁ' && c<=U'ー';
        if (kanji(i-2) && ids[i-1] >= U'ぁ' && ids[i-1] <= U'ゖ' && c>=U'ぁ' && c<=U'ゖ') {
            uint32_t v=ids[i-1];
            if ((v>=U'が' && v<=U'ぢ' && (v-U'が')%2==0) || v==U'づ' || v==U'で' || v==U'ど' ||
                v==U'ば' || v==U'び' || v==U'ぶ' || v==U'べ' || v==U'ぼ') adjacent=true;
        }
        if (compactReading && !adjacent) {
#else
        if (compactReading) {
#endif
            if (c == U'、' || c == U'。' || c == '!' || c == '?' || c == ',' || c == ' ')
                continue;
            if (c >= U'ぁ' && c <= U'ゖ' && c != U'は' && c != U'へ')
                c += 0x60;
            if (c >= U'ァ' && c <= U'ー') {
                for (int j = 1; j < 92; j++)
                    if (w::kana[j] == c) {
                        symbols[i * Slots + 3] = j;
                        break;
                    }
                if (symbols[i * Slots + 3])
                    continue;
            }
        }
        which[unknown] = i;
        memcpy(s->tmp + unknown * D, s->enc + i * D, D * sizeof(float));
        ++unknown;
    }
    if (unknown) {
        loadGroup(1,393216);
        auto expand=w::expand;expand.w=w::widen.w;
        dense<D, Set>(s->tmp, s->state, unknown, expand);
        int rowsN = unknown * Slots;
        for (int i = 0; i < rowsN; i++)
            lookup<D>(i % Slots, w::slots, w::slotsScale, s->state + i * D, true);
        if (compactReading) {
            int keep = 0;
            for (int j = 0; j < unknown; j++) {
                int ix = which[j];
                auto c = ids[ix];
                if (c == U'は' || c == U'へ') {
                    int one = 0, two = 0;
                    for (int t = 1; t < 92; t++) {
                        if (w::kana[t] == c + 0x60)
                            one = t;
                        if (w::kana[t] == (c == U'は' ? U'ワ' : U'エ'))
                            two = t;
                    }
                    float confidence[2] = {-1e30f, -1e30f};
                    bool uncertain = false;
                    for (int slot = 0; slot < Slots; slot++) {
                        float x[D];
                        norm<D>(s->state + (j * Slots + slot) * D, x, w::normRead);
                        for (int token : {one, two}) {
                            float score = fp(w::logits.b)[token];
                            auto a = fp(w::logits.w) + D * token;
                            for (int k = 0; k < D; k++)
                                score += x[k] * a[k];
                            confidence[token == two] = std::max(confidence[token == two], score);
                        }
                    }
                    uncertain = fabsf(confidence[0] - confidence[1]) < 2.f;
                    if (uncertain) {
                        memset(symbols, 0, sizeof symbols);
                        dense<D, Set>(s->enc, s->state, n, expand);
                        for (int i = 0; i < n * Slots; i++)
                            lookup<D>(i % Slots, w::slots, w::slotsScale, s->state + i * D, true);
                        for (int i = 0; i < n; i++)
                            which[i] = i;
                        keep = n;
                        break;
                    }
                    symbols[ix * Slots + 3] = confidence[1] > confidence[0] ? two : one;
                } else {
                    if (keep != j)
                        memcpy(s->state + keep * Slots * D, s->state + j * Slots * D,
                               D * Slots * sizeof(float));
                    which[keep++] = ix;
                }
            }
            rowsN = keep * Slots;
        }
        if (rowsN) {
            for (auto &l : w::slot)
                layer(rowsN, l,8+(&l-w::slot));

#ifdef CHIBI_MAPPED
            classifySlots(rowsN, which, symbols);
#else
            rows(rowsN, [&](int i) {
                float x[D], scores[92];
                norm<D>(s->state + i * D, x, w::normRead);
                // Both slot layers ran. Use the quantized readout only for
                // well-separated winners. Recheck close scores in float.
                if (compactReading) {
                    alignas(16) int8_t q[D];
                    float scale = quantize(x, q, D);
                    float best = -1e30f, second = -1e30f;
                    int label = 0;
                    for (int j = 0; j < 92; ++j) {
                        float score = fp(w::logits.b)[j] + dot<D>(q, readWeights[j]) * scale * readScales[j];
                        if (score > best) {
                            second = best;
                            best = score;
                            label = j;
                        } else
                            second = std::max(score, second);
                    }
                    if (best - second > 0.5f) {
                        symbols[which[i / Slots] * Slots + i % Slots] = label;
                        return;
                    }
                }
                small(x, scores, w::logits, D, 92);
                symbols[which[i / Slots] * Slots + i % Slots] = argmax(scores, 92);
            });
#endif
        }
    }
    int last = 0;
    for (int i = 0; i < n * Slots; ++i) {
        int best = symbols[i];
        if (best && best != last)
            symbols[size++] = best;
        last = best;
    }
    }
    bool spokenBreak[MaxMora]={};
    int count=0;
    Syllable m[MaxMora]={};
    if(!makeMora(symbols,size,pause,m,spokenBreak,count,s->state))return false;
    for (auto &l : w::accent)
        layer(count, l,10+(&l-w::accent),n);
    return finish(s->state,m,spokenBreak,count,ending,out);
}
} // namespace
// Group only independent texts that fit in the existing activation buffers.
// Position indices, attention windows, CTC state and accent context restart
// at every boundary. No text or answer is retained between requests.
int readBatch(const char *const *texts,int count,Reading *out){
    struct Item{
        uint32_t ids[Limit];
        int n,ending,row,count;
    } item[4]{};
    constexpr int maxChars=F*C/(D*Slots);
    static_assert(maxChars*D<=MaxTokens*C);
    int used=0,chars=0;
    while(used<std::min(count,4)){
        auto &u=item[used];
        u.n=normalize(texts[used],u.ids,u.ending);
        if(!u.n || chars+u.n>maxChars)break;
        u.row=chars;chars+=u.n;++used;
    }
    if(used<2)return 0;
    auto saved=model;
    model=weights;
    loadGroup(0,24576);
    for(int i=0;i<used;i++)embed(item[i].ids,item[i].n,s->state+item[i].row*D);
    for(int l=0;l<6;l++){
        loadGroup(2+l,786432);
        for(int i=0;i<used;i++)layer(item[i].n,w::encoder[l],-1,0,item[i].row);
    }
    memcpy(s->enc,s->state,chars*D*sizeof(float));
    loadGroup(1,393216);
    Dense expand=w::expand;expand.w=w::widen.w;
    dense<D,Set>(s->enc,s->state,chars,expand);
    for(int i=0;i<chars*Slots;i++)lookup<D>(i%Slots,w::slots,w::slotsScale,s->state+i*D,true);
    for(int l=0;l<2;l++){
        loadGroup(8+l,786432);
        for(int i=0;i<used;i++)layer(item[i].n*Slots,w::slot[l],-1,0,item[i].row*Slots);
    }
    uint8_t which[Limit];for(int i=0;i<Limit;i++)which[i]=i;
    bool noPause[MaxRows+1]={};
    // These two buffers are only used during synthesis, after reading.
    static_assert(sizeof(s->pcm)>=4*MaxMora*sizeof(Syllable));
    auto all=reinterpret_cast<Syllable*>(s->pcm);
    for(int i=0;i<used;i++){
        auto &u=item[i];
        uint8_t labels[MaxRows+1]={};
        classifySlots(u.n*Slots,which,labels,u.row*Slots);
        int size=0,last=0;
        for(int j=0;j<u.n*Slots;j++){
            int best=labels[j];
            if(best && best!=last)labels[size++]=best;
            last=best;
        }
        bool pause[MaxMora]={};
        if(!makeMora(labels,size,noPause,all+MaxMora*i,pause,u.count,s->state+u.row*Slots*D))
            u.count=0;
    }
    for(int l=0;l<2;l++){
        loadGroup(10+l,1048576);
        for(int i=0;i<used;i++){
            auto &u=item[i];
            if(u.count)layer(u.count,w::accent[l],-1,u.n,u.row*Slots,u.row);
        }
    }
    for(int i=0;i<used;i++){
        auto &u=item[i];
        out[i]={};
        if(!u.count||!finish(s->state+u.row*Slots*D,all+MaxMora*i,noPause,u.count,u.ending,out[i]))out[i]={};
    }
    model=saved;
    return used;
}
bool prepare(){
    auto *data=reinterpret_cast<int8_t*>(s->reused)+80;
    static_assert((w::widen.w+80)%128==0 && w::widen.w+80+1048576<=sizeof(s->reused));
    auto src=reinterpret_cast<uint8_t*>(s->wide);
    auto page=streamed::base+yomiMeta;
    streamed::decode(page,src,sizeof(s->wide));
    auto end=src+streamed::length(page);
    while(true){
        uint32_t off,len;
        if(end-src<8){return false;}
        memcpy(&off,src,4);memcpy(&len,src+4,4);src+=8;
        if(!len)break;
        if(off & 0x80000000u){
            off &= 0x7fffffffu;
            if((off&3) || (len&1) || off>w::widen.w || len>(w::widen.w-off)/2 || len>size_t(end-src)){return false;}
            auto dst=reinterpret_cast<float*>(data+off);
            for(unsigned j=0;j<len/2;j++){
                uint32_t h=src[j]+(uint32_t(src[len/2+j])<<8);
                uint32_t sign=(h&32768)<<16, mag=h&32767;
                if(mag<1024) dst[j]=(sign?-1.f:1.f)*float(mag)*0x1p-24f;
                else {
                    uint32_t bits=sign|((mag+(112u<<10))<<13);
                    memcpy(dst+j,&bits,4);
                }
            }
            src+=len;continue;
        }
        if(off>w::widen.w || len>w::widen.w-off || len>size_t(end-src)){return false;}
        memcpy(data+off,src,len);src+=len;
    }
    weights=data;
    return src==end;
}
bool read(const char *text, Reading &out, bool compactReading) {
    if (!weights || !s || !text)
        return false;
    auto start = now();
    auto saved = model;
    model = weights;
    out = {};
    bool ok = infer(text, out, compactReading);
    model = saved;
    out.us = now() - start;
    return ok;
}
bool readEcho(const char *text,const char *kana,Reading &out,bool reuseContext) {
    if(!weights || !s || !text || !kana)return false;
    auto start=now();
    auto saved=model;
    model=weights;out={};
    bool ok=infer(text,out,false,kana,reuseContext);
    model=saved;out.us=now()-start;
    return ok;
}
} // namespace chibi::yomi
