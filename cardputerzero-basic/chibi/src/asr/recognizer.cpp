// Modified by ailog for the ESP32-S3 offline ASR and speech synthesis demo.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"
#include "ctc.h"
#include "stream_weights.h"
#ifdef CHIBI_CIRCLE
// CPZ BASIC port: vTaskDelay replaced by chibi_yield() (bridge.cpp).
extern "C" void chibi_yield(void);
#define vTaskDelay(x) chibi_yield()
#else
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#endif
#include "decoder.h"
#include "encoder.h"
#include "fbank.h"
#include "nn_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace chibi_asr {
// The CHAS blob resides in a read-only MMU mapping owned by the board.
ModelBuffer::~ModelBuffer() = default;

using namespace detail;

namespace {

std::vector<std::string> split_tab(const std::string &line) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        size_t pos = line.find('\t', start);
        if (pos == std::string::npos) {
            out.push_back(line.substr(start));
            break;
        }
        out.push_back(line.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

}  // namespace

Recognizer::Recognizer(ModelBuffer &&model_buf, size_t staging_bytes, bool low_memory)
    : buf_(std::move(model_buf)), full_staging_bytes_(staging_bytes), low_mem_(low_memory) {
    chibi_asr::set_low_memory(low_memory);
    parse_model();
    init_fbank_tables();
    if (!low_mem_ && full_staging_bytes_ > 0) {
        staging_ = static_cast<int8_t *>(alloc_internal_only(full_staging_bytes_));
        staging_bytes_ = staging_ ? full_staging_bytes_ : 0;
    }
}

Recognizer::~Recognizer() {
    if (staging_) free_aligned(staging_);
}

void Recognizer::set_low_memory(bool en) {
    low_mem_ = en;
    chibi_asr::set_low_memory(en);
    if (en) {
        if (staging_) { free_aligned(staging_); staging_ = nullptr; }
        staging_bytes_ = 0;
    } else if (!staging_ && full_staging_bytes_ > 0) {
        staging_ = static_cast<int8_t *>(alloc_internal_only(full_staging_bytes_));
        staging_bytes_ = staging_ ? full_staging_bytes_ : 0;
    }
}

void Recognizer::parse_config(const char *data, size_t len) {
#ifdef CHIBI_CIRCLE
    // Circle build: no <sstream> (its locale / wide-char support
    // pulls newlib symbols the bare link does not provide). Plain
    // line scan; the config is a flat key\tvalue table.
    size_t cpos = 0;
    while (cpos < len) {
        size_t eol = cpos;
        while (eol < len && data[eol] != '\n') eol++;
        std::string line(data + cpos, eol - cpos);
        cpos = eol + 1;
#else
    std::istringstream iss(std::string(data, len));
    std::string line;
    while (std::getline(iss, line)) {
#endif
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto cols = split_tab(line);
        if (cols.size() < 2) continue;
        const std::string &k = cols[0];
        if (k == "name") cfg_.name = cols[1];
        else if (k == "version") cfg_.version = cols[1];
        else if (k == "sample_rate") cfg_.sample_rate = std::stoi(cols[1]);
        else if (k == "n_fft") cfg_.n_fft = std::stoi(cols[1]);
        else if (k == "hop") cfg_.hop = std::stoi(cols[1]);
        else if (k == "window") cfg_.window = std::stoi(cols[1]);
        else if (k == "n_mels") cfg_.n_mels = std::stoi(cols[1]);
        else if (k == "f_min") cfg_.f_min = std::stof(cols[1]);
        else if (k == "f_max") cfg_.f_max = std::stof(cols[1]);
        else if (k == "log_floor") cfg_.log_floor = std::stof(cols[1]);
        else if (k == "d") cfg_.d = std::stoi(cols[1]);
        else if (k == "heads") cfg_.heads = std::stoi(cols[1]);
        else if (k == "ff") cfg_.ff = std::stoi(cols[1]);
        else if (k == "kernel") cfg_.kernel = std::stoi(cols[1]);
        else if (k == "subsample_channels") cfg_.subsample_channels = std::stoi(cols[1]);
        else if (k == "encoder_layers") cfg_.encoder_layers = std::stoi(cols[1]);
        else if (k == "decoder_layers") cfg_.decoder_layers = std::stoi(cols[1]);
        else if (k == "rope_base") cfg_.rope_base = std::stof(cols[1]);
        else if (k == "norm_eps") cfg_.norm_eps = std::stof(cols[1]);
        else if (k == "stream_chunk") cfg_.stream_chunk = std::stoi(cols[1]);
        else if (k == "stream_left") cfg_.stream_left = std::stoi(cols[1]);
        else if (k == "pad") cfg_.pad = std::stof(cols[1]);
        else if (k == "beam") cfg_.beam = std::stoi(cols[1]);
        else if (k == "length_ratio") cfg_.length_ratio = std::stof(cols[1]);
        else if (k == "min_length") cfg_.min_length = std::stoi(cols[1]);
        else if (k == "ctc_beam") cfg_.ctc_beam = std::stoi(cols[1]);
        else if (k == "ctc_top") cfg_.ctc_top = std::stoi(cols[1]);
        else if (k == "blank_skip") cfg_.blank_skip = std::stof(cols[1]);
        else if (k == "w_ctc") cfg_.w_ctc = std::stof(cols[1]);
        else if (k == "b_len") cfg_.b_len = std::stof(cols[1]);
        else if (k == "unaligned_ctc") cfg_.unaligned_ctc = std::stof(cols[1]);
        else if (k == "unknown") cfg_.unknown = cols[1];
        else if (k == "kana_tokens") cfg_.kana_tokens.assign(cols.begin() + 1, cols.end());
        else if (k == "text_tokens") cfg_.text_tokens.assign(cols.begin() + 1, cols.end());
    }
    cfg_.text_shown=std::move(cfg_.text_tokens);
    cfg_.text_shown.at(0)="";cfg_.text_shown.at(1)=cfg_.unknown;

}

void Recognizer::parse_model() {
#ifdef CHIBI_CIRCLE
    // Circle build: no exceptions. The models are CRC-checked at
    // load time, so a bad header only leaves empty tensors (calls
    // fail later); ESP32 throws instead.
    if (!buf_.data || buf_.size < sizeof(InnerHeader))
        return;
    const auto *hdr = reinterpret_cast<const InnerHeader *>(buf_.data);
    if (hdr->magic != INNER_MAGIC || hdr->version != FORMAT_VERSION)
        return;
    if (hdr->total_size > buf_.size)
        return;
#else
    if (!buf_.data || buf_.size < sizeof(InnerHeader))
        throw std::runtime_error("model buffer too small");
    const auto *hdr = reinterpret_cast<const InnerHeader *>(buf_.data);
    if (hdr->magic != INNER_MAGIC || hdr->version != FORMAT_VERSION)
        throw std::runtime_error("invalid CHAS inner header");
    if (hdr->total_size > buf_.size)
        throw std::runtime_error("CHAS total_size exceeds buffer");
#endif

    parse_config(reinterpret_cast<const char *>(buf_.data + hdr->config_offset), hdr->config_size);

    const auto *toc = reinterpret_cast<const TensorRecord *>(buf_.data + hdr->toc_offset);
    size_t total_row_sums = 0;
    for (uint32_t i = 0; i < hdr->num_tensors; i++) {
        if (toc[i].dtype == DTYPE_Q8_PACKED || toc[i].dtype == DTYPE_Q4_PACKED) {
            if(strstr(toc[i].name,".down.weight"))total_row_sums += toc[i].rows_pad;
        }
    }
    row_sums_storage_.assign(total_row_sums, 0.0f);
    size_t rs_off = 0;
    std::vector<float> tmp_row;

    for (uint32_t i = 0; i < hdr->num_tensors; i++) {
        const auto &r = toc[i];
        TensorView tv;
        tv.dtype = r.dtype;
        tv.rows = (int)r.rows;
        tv.cols = (int)r.cols;
        tv.rows_pad = (int)r.rows_pad;
        tv.cols_pad = (int)r.cols_pad;
        tv.group_size = (int)r.reserved;
        const int page=!strncmp(r.name,"blocks.",7)?atoi(r.name+7):
                      (strstr(r.name,"head.") || !strncmp(r.name,"norm.",5))?13:12;
        auto *scratch=chibi::layerMemory();
        auto *floats=scratch+streamed::length(buf_.data+asrPages[page]);
        tv.data=(r.dtype==DTYPE_Q4_PACKED?scratch:floats)+r.data_offset;
        tv.scale=r.dtype==DTYPE_Q4_PACKED?reinterpret_cast<float*>(floats+r.scale_offset):nullptr;
        if(r.dtype==DTYPE_Q4_PACKED && strstr(r.name,".down.weight")){
            tv.row_sum=row_sums_storage_.data()+rs_off;
            rs_off+=r.rows_pad;
        }
        tensors_.emplace(std::string(r.name), tv);
    }
}

// All fourteen pages share the same addresses. A page switch is made
// only after both workers from the preceding inference have finished.
void Recognizer::loadPage(int layer) const {
    auto *mem=chibi::layerMemory();
    auto p=buf_.data+asrPages[layer];
    const int bytes=streamed::length(p);
    auto *halves=reinterpret_cast<uint16_t*>(mem+bytes);
    const auto *f=streamed::decode(p,mem,840000);
    streamed::decode(f,halves,(840000-bytes)/2);
    for(int i=int(streamed::length(f)/2)-1;i>=0;--i){
        float v=fp16_to_f32(halves[i]);
        memcpy(mem+bytes+i*4,&v,4);
    }
    if(layer<12 && !sumsReady_[layer]){

        const auto prefix="blocks."+std::to_string(layer)+".";
        for(auto suffix:{"conv.down.weight","ff1.down.weight","ff2.down.weight"}){
            auto &tv=tensor(prefix+suffix);
            // Exactly the same dequantization and summation order as the
            // scalar path. Decode eight weights from one aligned load.
            parallel_for_chunks(tv.rows,64,[&](int start,int end){
                for(int r=start;r<end;++r){
                    float sum=0;
                    if(tv.dtype==DTYPE_Q4_PACKED && tv.cols==tv.group_size && tv.cols%8==0){
                        float lut[16];
                        for(int i=0;i<16;++i)lut[i]=i*tv.scale[r]+tv.scale[tv.rows_pad+r];
                        auto src=tv.u8()+r*tv.cols_pad/2;
                        for(int i=0;i<tv.cols/2;i+=4){
                            uint32_t v;
                            memcpy(&v,src+i,4);
                            #pragma GCC unroll 8
                            for(int j=0;j<8;j++)sum+=lut[(v>>(8*(j%4)+4*(j/4)))&15];
                        }
                    }else{
                        alignas(16) float row[1024];
                        dequant_row_packed(tv,r,row);
                        for(int k=0;k<tv.cols;k++)sum+=row[k];
                    }
                    const_cast<float*>(tv.row_sum)[r]=sum;
                }
            });
        }
        sumsReady_[layer]=true;
    }
}

void Recognizer::init_fbank_tables() {
    build_hann_window(cfg_.window, hann_win_);
    build_mel_filters(cfg_, mel_fb_);
}

const TensorView &Recognizer::tensor(const std::string &name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
#ifdef CHIBI_CIRCLE
        static TensorView empty;
        return empty;	// CRC-checked models never hit this path
#else
        throw std::runtime_error("missing tensor: " + name);
#endif
    }
    return it->second;
}

bool Recognizer::has_tensor(const std::string &name) const {
    return tensors_.find(name) != tensors_.end();
}

int Recognizer::encoder_frames(int n_samples) const {
    if (n_samples < cfg_.window) return 0;
    int m = (n_samples - cfg_.window) / cfg_.hop + 1;
    int t1 = (m >= 3) ? ((m - 3) / 2 + 1) : 0;
    return (t1 >= 3) ? ((t1 - 3) / 2 + 1) : 0;
}

std::string Recognizer::decode_kana(const std::vector<int> &tokens) const {
    std::string out;
    for (int c : tokens) {
        if (c >= 0 && c < (int)cfg_.kana_tokens.size()) out += cfg_.kana_tokens[c];
    }
    return out;
}

std::string Recognizer::decode_text(const std::vector<int> &tokens) const {
    std::string out;
    for (int c : tokens) {
        if (c >= 0 && c < (int)cfg_.text_shown.size()) out += cfg_.text_shown[c];
    }
    return out;
}

std::vector<float> Recognizer::debug_log_mel(const float *samples, int n_samples, int *out_T) const {
    int T_mel = (n_samples >= cfg_.window) ? ((n_samples - cfg_.window) / cfg_.hop + 1) : 0;
    if (out_T) *out_T = T_mel;
    if (T_mel <= 0) return {};
    std::vector<float> mel((size_t)T_mel * cfg_.n_mels);
    compute_log_mel(samples, n_samples, cfg_, hann_win_.data(), mel_fb_.data(),
                    tensor("fbank.mean").f32(), tensor("fbank.std").f32(), mel.data());
    return mel;
}

std::vector<float> Recognizer::debug_encode(const float *samples, int n_samples, int *out_T, int chunk, int left) {
    int T_enc = encoder_frames(n_samples);
    if (out_T) *out_T = T_enc;
    if (T_enc <= 0) return {};
    int T_mel = (n_samples - cfg_.window) / cfg_.hop + 1;
    AlignedBuf<float> mel((size_t)T_mel * cfg_.n_mels);
    compute_log_mel(samples, n_samples, cfg_, hann_win_.data(), mel_fb_.data(),
                    tensor("fbank.mean").f32(), tensor("fbank.std").f32(), mel.data());
    std::vector<float> x((size_t)T_enc * cfg_.d);
    run_subsample_tiled(*this, mel.data(), T_mel, x.data());
    run_conformer_encoder(*this, x.data(), T_enc, chunk, left);
    return x;
}

Result Recognizer::recognize_i16(const int16_t *pcm, int n_samples, Timings *timings, const RecognizeOptions &opt) {
    AlignedBuf<float> f((size_t)std::max(1, n_samples));
    constexpr float INV_32768 = 1.0f / 32768.0f;
    for (int i = 0; i < n_samples; i++) f[i] = (float)pcm[i] * INV_32768;
    return recognize(f.data(), n_samples, timings, opt);
}

Result Recognizer::recognize(const float *samples, int n_samples, Timings *timings, const RecognizeOptions &opt) {
    struct CancelScope {
        const std::atomic<bool> *&slot;
        ~CancelScope() { slot = nullptr; }
    } cancel_scope{keep_going_};
    keep_going_ = opt.keep_going;
    Result res;
    Timings local_t;
    Timings &tm = timings ? *timings : local_t;
    tm = Timings{};

    // Silence on both sides, as infer.py:recognize adds it; streaming adds it too (see stream_create)
    const int pad_n = (int)std::lround(cfg_.pad * cfg_.sample_rate);
    const int lead = opt.pad_lead < 0 ? pad_n : std::min(opt.pad_lead, pad_n);
    const int tail = opt.pad_tail < 0 ? pad_n : std::min(opt.pad_tail, pad_n);
    const int total_n = n_samples + lead + tail;
    const int T_enc = encoder_frames(total_n);
    if (T_enc <= 0) return res;
    res.frames = T_enc;

    // 1. Log-Mel
    int64_t t0 = now_us();
    loadPage(12);
    const int T_mel = (total_n - cfg_.window) / cfg_.hop + 1;
    AlignedBuf<float> mel((size_t)T_mel * cfg_.n_mels);
    {
        AlignedBuf<float> padded((size_t)total_n);
        if (lead > 0) std::memset(padded.data(), 0, (size_t)lead * sizeof(float));
        if (n_samples > 0) std::memcpy(padded.data() + lead, samples, (size_t)n_samples * sizeof(float));
        if (tail > 0) std::memset(padded.data() + lead + n_samples, 0, (size_t)tail * sizeof(float));
        compute_log_mel(padded.data(), total_n, cfg_, hann_win_.data(), mel_fb_.data(),
                        tensor("fbank.mean").f32(), tensor("fbank.std").f32(), mel.data());
    }
    int64_t t1 = now_us();
    tm.fbank_ms = (t1 - t0) / 1000.0;

    // 2. Subsample (tiled)
    AlignedBuf<float> enc_out((size_t)T_enc * cfg_.d);
    run_subsample_tiled(*this, mel.data(), T_mel, enc_out.data());
    mel.reset(0);  // free mel immediately
    int64_t t2 = now_us();
    tm.subsample_ms = (t2 - t1) / 1000.0;

    // 3. Conformer Encoder (12 blocks)
    int chunk = opt.streaming_enc ? cfg_.stream_chunk : 0;
    int left = opt.streaming_enc ? cfg_.stream_left : 0;
    run_conformer_encoder(*this, enc_out.data(), T_enc, chunk, left);
    int64_t t3 = now_us();
    tm.encoder_ms = (t3 - t2) / 1000.0;

    // 4. Kana CTC + Display CTC (chunked)
    decodeBoth(samples,n_samples,lead,enc_out.data(),T_enc,res);
    tm.ctc_ms = (now_us() - t3) / 1000.0;
    return res;
}


void Recognizer::decodeBoth(const float* samples,int n_samples,int lead,const float* features,int T_enc,Result &res){
    auto kana_toks = run_kana_ctc_greedy(*this, features, T_enc);
    res.kana = decode_kana(kana_toks);

    // Decode the independent written-text CTC head for text-to-reading inference.
    // The independent kana head is kept as a cross-check.
    const auto &tw=tensor("text_head.weight");
    const auto *tb=tensor("text_head.bias").f32();
    const int V=tw.rows, block=std::min(24,T_enc);
    AlignedBuf<float> written(size_t(block)*V);
    CtcGreedyState greedy;
    float peak=0;
    for(int i=0;i<n_samples;i++)peak=std::max(peak,std::fabs(samples[i]));
    auto paused=[&](int prev,int next){
        // A CTC blank alone can be a long syllable. Only restore a comma
        // when there is a sustained quiet interval in the input as well.
        if(next-prev<10)return false;
        int start=std::max(0,prev*640-lead);
        int stop=std::min(n_samples,next*640-lead+400);
        int quiet=0;
        for(int i=start;i+160<=stop;i+=160){
            float energy=0;
            for(int k=i;k<i+160;k++)energy+=samples[k]*samples[k];
            if(energy < peak*peak*160*0.0001f){
                if(++quiet>=30)return true;
            }else quiet=0;
        }
        return false;
    };
    int prev=-1;
    bool sep=false;
    for(int first=0;first<T_enc;first+=block){
        const int count=std::min(block,T_enc-first);
        linear_quant(features+first*cfg_.d,count,tw,tb,written.data(),staging(),staging_bytes());
        for(int t=0;t<count;t++){
            auto before=greedy.tokens.size();
            greedy.push_frame(written.data()+t*V,V);
            if(before==greedy.tokens.size())continue;
            const auto &token=cfg_.text_shown.at(greedy.tokens.back());
            bool punctuation=token=="。"||token=="、"||token==" "||token=="？"||token=="！"||token=="?"||token=="!";
            if(!punctuation && !sep && prev>=0 && paused(prev,first+t))res.ctc+="、";
            res.ctc+=token;
            sep=punctuation;
            prev=first+t;
        }
    }
    res.text=res.ctc;

}

// Keep boundaries independent (padding, RoPE, attention, convolution
// history and CTC). Only the expanded weights cross segment boundaries.
int Recognizer::batch(const Clip *clips,int count,Result *out,Timings &tm){
    constexpr int maxFrames=384;
    int frames[4],total=0,used=0;
    const int maxPad=std::lround(cfg_.pad*cfg_.sample_rate);
    while(used<std::min(4,count)){
        const auto &c=clips[used];
        int rows=encoder_frames(c.size+std::min(c.lead,maxPad)+std::min(c.tail,maxPad));
#ifdef CHIBI_CIRCLE
        if(rows<=0 || rows>160)break;	// skip the oversized clip
#else
        if(rows<=0 || rows>160)throw std::runtime_error("Frames");
#endif
        if(total+rows>maxFrames)break;
        total+=rows;
        frames[used++]=rows;
    }
    AlignedBuf<float> buf(size_t(total)*cfg_.d);
    auto *x=buf.data();
    auto then=now_us();
    loadPage(12);
    for(int i=0;i<used;++i){
        vTaskDelay(1);
        auto &c=clips[i];
        int lead=std::min(c.lead,maxPad),len=c.size+lead+std::min(c.tail,maxPad);
        int steps=(len-cfg_.window)/cfg_.hop+1;
        AlignedBuf<float> mel(size_t(steps)*cfg_.n_mels);
        {
            AlignedBuf<float> src(len);
            memset(src.data(),0,len*sizeof(float));
            for(int j=0;j<c.size;j++)src[lead+j]=float(c.pcm[j])*(1.f/32768);
            compute_log_mel(src.data(),len,cfg_,hann_win_.data(),mel_fb_.data(),
                tensor("fbank.mean").f32(),tensor("fbank.std").f32(),mel.data());
        }
        auto end=now_us();
        tm.fbank_ms+=(end-then)/1000.f;
#ifdef CHIBI_CIRCLE
        if(run_subsample_tiled(*this,mel.data(),steps,x)!=frames[i])break;
#else
        if(run_subsample_tiled(*this,mel.data(),steps,x)!=frames[i])throw std::runtime_error("Subsample frames");
#endif
        x+=frames[i]*cfg_.d;
        then=now_us();
        tm.subsample_ms+=(then-end)/1000.f;
    }
    run_batch(*this,buf.data(),frames,used);
    auto end=now_us();
    tm.encoder_ms=(end-then)/1000.f;
    x=buf.data();
    for(int i=0;i<used;++i){
        vTaskDelay(1);
        auto &c=clips[i];
        AlignedBuf<float> src(c.size);
        for(int j=0;j<c.size;j++)src[j]=float(c.pcm[j])*(1.f/32768);
        decodeBoth(src.data(),c.size,std::min(c.lead,maxPad),x,frames[i],out[i]);
        x+=frames[i]*cfg_.d;
    }
    tm.ctc_ms=(now_us()-end)/1000.f;
    return used;
}
}  // namespace chibi_asr
