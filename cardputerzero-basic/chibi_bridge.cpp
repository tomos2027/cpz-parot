// chibi_bridge.cpp - bridge between the chibi-asr-tts engine and
// CPZ BASIC (CardputerZero). Separate translation unit: the BASIC
// core TU (ijb.cpp) conflicts with the C++ standard library, and the
// chibi engine needs <string>/<vector>/libstdc++ (talk.cpp pattern).
//
// Engine: chibi-asr-tts-esp32 (boards/s3) by Corvelis, based on the
// chibi series by Sakasegawa and the ESP32-S3 ASR port by nnn112358
// (Apache-2.0). This port (CHIBI_CIRCLE) replaces the FreeRTOS /
// ESP-IDF glue with Circle equivalents and loads the models from
// files on the microSD instead of a flash-mmap layout:
//
//   CPZB/CHIBI_TRIO.BIN     12,937,152 B  ASR + Yomi weights (rANS
//                           pages, one contiguous RAM copy)
//   CPZB/CHIBI_TTS.BIN       1,214,581 B  TTS weights (rANS, expanded
//                           into the shared Scratch at speak time)
//   CPZB/CHIBI_DECODER.BIN     375,104 B  distilled vocoder decoder
//                           (copied into chibi_decoder[] from
//                           decoder.inc before chibi::init)
//
// RAM budget (Pi CM0, 512 MiB): models ~14.5 MiB + engine Scratch
// (~4.3 MiB, covers the 60 s capture ring, the 2 MiB ASR layer
// workspace shared with Yomi, and the TTS audio/graph buffers) -
// far below what the ESP32-S3 target needs PSRAM for.
//
// Threads: Circle has no std::thread, so inference runs single-core
// sequential (set_num_threads(1)); the ESP32-S3 build uses two cores
// but the graph is identical.
//
// License: engine Apache-2.0; this bridge follows the CPZ BASIC
// platform layer (GPLv3).
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>

extern "C" {
// kernel.cpp (plat_bridge.h equivalents; this TU cannot include the
// Circle headers, so plain C linkage only).
unsigned long plat_time_us(void);
int plat_sd_prepare(void);
int plat_sd_read_file(const char *path, void *data, unsigned maxsize);

// ijb.cpp (same contract talk.cpp uses).
int talk_stop_execute(void);
void talk_screen_puts(const char* s);

// tts.o (decoder.inc static buffer, filled from the SD card in
// chibi_start(); size after(f0Out) == 375104 for this model set).
extern const int8_t chibi_decoder[];
}

#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"
#include "segment.hpp"
#include "stream_weights.h"
#include "tts.h"
#include "yomi.h"

// ----------------------------------------------------------------
// Platform glue required by the chibi runtime (CHIBI_CIRCLE).
// ----------------------------------------------------------------
extern "C" {

uint32_t chibi_time_us(void) {
	return (uint32_t) plat_time_us();
}

int64_t chibi_time_i64(void) {
	return (int64_t) plat_time_us();
}

// Yield point inside long inference runs (replaces vTaskDelay(1)):
// pump the BASIC service (ESC abort, key handling). Cheap enough to
// call per encoder layer / per clip.
static void (*g_chibi_yield_hook)(void);
void chibi_set_yield_hook(void (*fn)(void)) { g_chibi_yield_hook = fn; }
void chibi_yield(void) {
	if (g_chibi_yield_hook) {
		g_chibi_yield_hook();
	} else {
		// At least keep the abort contract: ESC stops ASR/TTS
		// processing early.
		(void) talk_stop_execute();
	}
}

// decoder.bin state (loaded in chibi_start() into chibi_decoder[],
// which decoder.inc defines as a static buffer when ESP_PLATFORM is
// not set - exactly this port's case).
static bool g_decoder_ready = false;
bool chibi_decoder_loaded(void) { return g_decoder_ready; }

} // extern "C"

namespace {

// zlib-compatible CRC32 (same bit order as esp_rom_crc32_le, which
// asr_data.h's asrCRC was computed with).
uint32_t crc32_le(uint32_t crc, const uint8_t *data, size_t len) {
	crc = ~crc;
	for (size_t i = 0; i < len; i++) {
		crc ^= data[i];
		for (int k = 0; k < 8; k++)
			crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
	}
	return ~crc;
}

constexpr unsigned TTS_PACK_MAX = 4u << 20;	// sanity bound for tts file size

std::unique_ptr<chibi_asr::Recognizer> g_rec;
uint8_t *g_trio = nullptr;
uint8_t *g_tts = nullptr;
unsigned g_tts_size = 0;
bool g_chibi_ready = false;
bool g_yomi_prepared = false;

} // namespace

extern "C" {

int chibi_ready(void) { return g_chibi_ready ? 1 : 0; }

// Load models from the SD card and bring the engine up.
// 0 = ok, -1 = card, -2 = file missing/truncated, -3 = CRC,
// -4 = engine init failed.
int chibi_start(void) {
	if (g_chibi_ready)
		return 0;
	if (!plat_sd_prepare())
		return -1;

	// ASR + Yomi weights (single contiguous block; the recognizer
	// keeps a pointer into it for the whole run).
	g_trio = (uint8_t *) malloc(asrSize);
	if (!g_trio)
		return -4;
	int n = plat_sd_read_file("/CPZB/CHIBI_TRIO.BIN", g_trio, asrSize);
	if (n != (int) asrSize) {
		return -2;
	}
	if (crc32_le(0, g_trio, asrSize) != asrCRC) {
		return -3;
	}

	// TTS weights (rANS pages, expanded lazily into the Scratch).
	g_tts = (uint8_t *) malloc(TTS_PACK_MAX);
	if (!g_tts)
		return -4;
	n = plat_sd_read_file("/CPZB/CHIBI_TTS.BIN", g_tts, TTS_PACK_MAX - 1);
	if (n <= 0)
		return -2;
	g_tts_size = (unsigned) n;

	// Distilled decoder into chibi_decoder[] (defined in tts.o via
	// decoder.inc).
	{
		const int kDecoderBytes = 375104;
		auto *dst = (int8_t *) chibi_decoder;
		n = plat_sd_read_file("/CPZB/CHIBI_DECODER.BIN", dst, kDecoderBytes + 1);
		if (n != kDecoderBytes)
			return -2;
	}
	g_decoder_ready = true;

	// Engine bring-up (same order as the ESP32-S3 main: TTS first,
	// then the recognizer over the shared scratch). Circle builds
	// without exceptions: allocation failures abort, so a returned
	// pointer is enough.
	if (!chibi::init(g_tts))
		return -4;

	chibi_asr::set_num_threads(1);
	chibi_asr::ModelBuffer buf;
	buf.data = g_trio;
	buf.size = asrSize;
	g_rec = std::make_unique<chibi_asr::Recognizer>(std::move(buf), 0, true);
	if (!g_rec)
		return -4;

	g_chibi_ready = true;
	return 0;
}

// ----------------------------------------------------------------
// ASR: 16 kHz mono int16 PCM -> recognized text / kana.
// Port of the boards/s3 main.cpp process() segmentation and batch
// loop. Returns the number of recognized utterances (0 = nothing).
// ----------------------------------------------------------------
struct ChibiUtterance {
	std::string text;
	std::string kana;
};

static std::vector<ChibiUtterance> s_last_utterances;

static void process_pcm(int16_t *pcm, int n) {
	s_last_utterances.clear();
	if (n < 4000)
		return;	// too short, same minimum as the ESP32-S3 demo

	std::vector<chibi_asr::Recognizer::Clip> clips;
	for (int at = 0; at < n;) {
		int count = n - at > segment::window ? segment::cut(pcm + at) : n - at;
		int16_t *x = pcm + at;
		at += count;
		int peak = 0;
		for (int i = 0; i < count; i++)
			peak = std::max(peak, std::abs(int(x[i])));
		if (peak < 80)
			continue;	// silence
		int a = 0, b = count, q = std::clamp(peak / 512, 2, 60);
		while (a < b && std::abs(int(x[a])) <= q) ++a;
		while (b > a && std::abs(int(x[b - 1])) <= q) --b;
		int left = b - a > 40000 ? 6400 : 5120;
		a = -8000 + ((a + 8000 - left) / 640) * 640;
		b += 2560;
		float gain = std::clamp(22937.f / peak, 1.f, 32.f);
		for (int i = 0; i < count; i++)
			x[i] = int16_t(int(x[i] * gain));
		clips.push_back({x + std::max(a, 0), std::min(count, b) - std::max(a, 0),
				 std::max(0, -a), std::max(0, b - count)});
	}

	for (size_t at = 0; at < clips.size();) {
		chibi_asr::Timings tm{};
		chibi_asr::Result batch[4];
		int used = g_rec->batch(clips.data() + at, clips.size() - at, batch, tm);
		if (used <= 0)
			break;
		for (int i = 0; i < used; i++) {
			auto &r = batch[i];
			if (!r.kana.empty() || !r.ctc.empty())
				s_last_utterances.push_back({r.ctc, r.kana});
		}
		at += used;
	}
}

// Recognize a recording held in a caller buffer (16 kHz mono).
// out_text/out_kana receive the concatenation over all utterances
// (NUL-terminated). Returns the number of utterances, or -1 on
// engine/abort errors.
int chibi_recognize(int16_t *pcm, int n,
		    char *out_text, int text_max,
		    char *out_kana, int kana_max) {
	s_last_utterances.clear();
	if (!g_chibi_ready || !g_rec)
		return -1;
	// Circle build: no exceptions. The rANS layer expander sets
	// streamed::failed on a corrupt page - a model that passed the
	// load CRC never hits it, but keep the contract visible.
	streamed::reset_failed();
	process_pcm(pcm, n);
	if (streamed::has_failed()) {
		talk_screen_puts("CHIBI ERR: stream page\n");
		return -1;
	}
	if (out_text && text_max > 0)
		out_text[0] = 0;
	if (out_kana && kana_max > 0)
		out_kana[0] = 0;
	for (auto &u : s_last_utterances) {
		// Display text: the ASR text (kanji-kana mix) or, when
		// empty, the CTC kana with word pauses spelled out
		// (same rule as the ESP32-S3 demo's transcript()).
		if (out_text) {
			std::string t = !u.text.empty()
				? u.text
				: [] (const std::string &k) {
					std::string out;
					for (char c : k)
						out += (c == '_') ? std::string("、")
								  : std::string(1, c);
					return out;
				} (u.kana);
			int cur = strlen(out_text);
			if (cur + 1 < text_max)
				strncpy(out_text + cur, t.c_str(), text_max - 1 - cur);
		}
		if (out_kana) {
			int cur = strlen(out_kana);
			if (cur + 1 < kana_max)
				strncpy(out_kana + cur, u.kana.c_str(), kana_max - 1 - cur);
		}
	}
	return (int) s_last_utterances.size();
}

// ----------------------------------------------------------------
// Yomi: recognized text -> speech phones (for chibi_speak).
// ----------------------------------------------------------------

// Load the Yomi meta/weights into the shared scratch. Call once
// before a batch of chibi_yomi_read() calls.
int chibi_yomi_prepare(void) {
	if (!g_chibi_ready)
		return 0;
	g_yomi_prepared = chibi::yomi::prepare() ? 1 : 0;
	return g_yomi_prepared;
}

// One sentence (UTF-8 text) -> phones string ("S ..."), ready for
// chibi_speak(). Returns the phone string length, 0 on failure.
int chibi_yomi_read(const char *text, char *phones_out, int phones_max,
		    char *tokens_out, int tokens_max) {
	if (!g_chibi_ready || !text || !phones_out || phones_max < 2)
		return 0;
	phones_out[0] = 0;
	if (tokens_out && tokens_max > 0)
		tokens_out[0] = 0;
	chibi::yomi::Reading r;
	if (!chibi::yomi::read(text, r))
		return 0;
	int len = (int) strlen(r.phones);
	if (len >= phones_max)
		len = phones_max - 1;
	memcpy(phones_out, r.phones, len);
	phones_out[len] = 0;
	if (tokens_out && tokens_max > 0) {
		int tl = (int) strlen(r.tokens);
		if (tl >= tokens_max)
			tl = tokens_max - 1;
		memcpy(tokens_out, r.tokens, tl);
		tokens_out[tl] = 0;
	}
	return len;
}

// ----------------------------------------------------------------
// TTS: phones string -> 24 kHz mono int16 PCM via sink().
// ----------------------------------------------------------------

// reuse: 0 for the first utterance of a batch (expands the packed
// TTS weights), 1 to reuse them (call sequence as in the ESP32-S3
// demo: all Yomi readings finish before any speak()).
int chibi_speak(const char *phones, int reuse, int (*sink)(const int16_t *, int)) {
	if (!g_chibi_ready || !phones || !sink)
		return 0;
	streamed::reset_failed();
	auto result = chibi::speak(phones, true, true, reuse ? true : false);
	if (streamed::has_failed()) {
		talk_screen_puts("CHIBI ERR: stream page\n");
		return 0;
	}
	if (!result.samples)
		return 0;
	if (!sink(result.pcm, result.samples))
		return -1;	// sink aborted (ESC)
	return result.samples;
}

} // extern "C"

// ----------------------------------------------------------------
// libc stubs the engine pulls in that newlib does not provide in
// this bare-metal link (the same approach talk.cpp uses). The
// parser only sees simple decimal values from the model config.
// ----------------------------------------------------------------
extern "C" {

long strtol(const char *s, char **endp, int base) {
	(void) base;	// decimal only; config keys are simple numbers
	while (*s == ' ' || *s == '\t')
		s++;
	int neg = 0;
	if (*s == '-') {
		neg = 1;
		s++;
	} else if (*s == '+') {
		s++;
	}
	long v = 0;
	while (*s >= '0' && *s <= '9') {
		v = v * 10 + (*s - '0');
		s++;
	}
	if (endp)
		*endp = (char *) s;
	return neg ? -v : v;
}

float strtof(const char *s, char **endp) {
	while (*s == ' ' || *s == '\t')
		s++;
	int neg = 0;
	if (*s == '-') {
		neg = 1;
		s++;
	} else if (*s == '+') {
		s++;
	}
	float v = 0;
	while (*s >= '0' && *s <= '9') {
		v = v * 10 + (*s - '0');
		s++;
	}
	if (*s == '.') {
		s++;
		float div = 10;
		while (*s >= '0' && *s <= '9') {
			v += (*s - '0') / div;
			div *= 10;
			s++;
		}
	}
	if (*s == 'e' || *s == 'E') {
		s++;
		int eneg = 0;
		if (*s == '-') {
			eneg = 1;
			s++;
		} else if (*s == '+') {
			s++;
		}
		int e = 0;
		while (*s >= '0' && *s <= '9') {
			e = e * 10 + (*s - '0');
			s++;
		}
		float mul = 1;
		while (e--) {
			mul *= eneg ? 0.1f : 10.f;
		}
		v *= mul;
	}
	if (endp)
		*endp = (char *) s;
	return neg ? -v : v;
}

int printf(const char *, ...) { return 0; }
int puts(const char *) { return 0; }

} // extern "C"
