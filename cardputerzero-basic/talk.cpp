// talk.cpp - Stage 32: TALK command (speech synthesis), chibi engine.
//
// Engine: chibi-tts + chibi-yomi from chibi-asr-tts-esp32 (Corvelis,
// based on the chibi series by Sakasegawa and the ESP32-S3 ASR port by
// nnn112358, Apache-2.0), ported to Circle AArch64 in chibi_bridge.cpp.
// Voice: "あいろぐ" (AILogDev/chibi-tts-ailog, Apache-2.0 family).
//
// The command surface follows TalkJam (tomos2027, MIT) and the stage
// 31 Koyori build exactly: TALK "KONNICHIWA" (romaji), half-width
// kana, bare TALK repeats the last utterance, TALK 1-7 plays a
// built-in example, TALK 0 shows the engine/voice terms (on screen).
// Speech blocks BASIC until finished; ESC aborts (and, as with any
// ESC during a program, also stops the program).
//
// Pipeline per sentence: talkjam::convert() maps romaji/half-width
// kana to a kana sentence (same converter as the stage 31 build),
// a splitter cuts the text at Japanese sentence marks (and at 30
// characters, the chibi-yomi per-sentence limit is 32), chibi-yomi
// turns the sentence into speech phones, chibi-tts renders 24 kHz
// mono PCM, and the PCM ring in sound.h upsamples to 48 kHz and
// mixes over the synth voice at the MML V master volume - the same
// path Koyori used, so the volume and ESC behaviour are unchanged.
//
// Yomi note: chibi-yomi processes one sentence at a time here (the
// ESP32-S3 demo batches four); the readings are kept one-shot, no
// cross-sentence context, which matches TALK's short phrases.
// The packed TTS weights are expanded once for the first sentence
// of an utterance and reused for the rest (reuseWeights flag, same
// as the reference main.cpp).

// Separate translation unit: the BASIC core TU (ijb.cpp)
// silences printf with a macro and pulls in headers that
// conflict with the C++ standard library, so the engine
// lives here and talks to ijb.cpp through the small bridge
// below (PCM ring in sound.h, ESC poll, screen output).
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>
extern "C" {
unsigned talk_ring_free(void);
unsigned talk_ring_level(void);
void talk_ring_push(short s);
void talk_ring_clear(void);
int talk_stop_execute(void);	// pumps service, 1 = ESC
void talk_screen_puts(const char* s);
void talk_silence_tone(void);	// stop PLAY/BEEP tone

// chibi engine bridge (chibi_bridge.cpp).
int chibi_start(void);
int chibi_ready(void);
int chibi_yomi_prepare(void);
int chibi_yomi_read(const char *text, char *phones_out, int phones_max,
		    char *tokens_out, int tokens_max);
int chibi_speak(const char *phones, int reuse, int (*sink)(const int16_t *, int));
void chibi_set_yield_hook(void (*fn)(void));
}
#include "koyori/talk_text.h"

namespace {

// Built-in examples for TALK 1-7 (text form; the chibi engine
// phones them through chibi-yomi on first use).
const char* const talk_examples[] = {
	"KONNICHIWA",		// 1
	"ICHIJAM",		// 2
	"OHAAYOO GOZAIMASU",	// 3
	"GENKI DESUKA",		// 4
	"ARIGATOO GOZAIMASU",	// 5
	"SAYOONARA",		// 6
	"OTSUKARESAMA DESITA",	// 7
};
constexpr int talk_example_count = 7;

bool talk_abort;
int talk_last_kind;	// 0 none, 1 text, 2 example
int talk_last_example;
char talk_last_raw[talkjam::kMaxTextBytes + 1];

// Sink: push engine PCM into the sound ring, waiting for
// room (and watching ESC) while the I2S queue drains.
int talk_sink(const int16_t* samples, int count) {
	for (int i = 0; i < count; i++) {
		while (talk_ring_free() == 0) {
			if (talk_stop_execute()) {
				talk_abort = true;
				return 0;
			}
		}
		talk_ring_push(samples[i]);
		if ((i & 255) == 255 && talk_stop_execute()) {
			talk_abort = true;
			return 0;
		}
	}
	return 1;
}

bool talk_silence(int samples) {
	for (int i = 0; i < samples; i++) {
		while (talk_ring_free() == 0) {
			if (talk_stop_execute()) {
				talk_abort = true;
				return false;
			}
		}
		talk_ring_push(0);
	}
	return !talk_abort;
}

// Wait until the ring has fully played out.
bool talk_drain() {
	while (talk_ring_level() > 0) {
		if (talk_stop_execute()) {
			talk_abort = true;
			talk_ring_clear();
			return false;
		}
	}
	return !talk_abort;
}

void talk_begin() {
	talk_abort = false;
	talk_silence_tone();
	talk_ring_clear();
}

// Split a kana sentence at Japanese sentence marks and, failing
// that, every 30 characters (UTF-8 katakana are 3 bytes each; the
// ASCII fallback words from romaji stay under the limit too).
// chibi-yomi caps one sentence at 32 characters.
void talk_split(const std::string& s, std::vector<std::string>& out) {
	size_t start = 0;
	size_t pos = 0;
	int chars = 0;
	auto flush = [&](size_t end) {
		if (end > start) {
			out.push_back(s.substr(start, end - start));
			// Trim leading sentence marks from the next piece.
			start = end;
			while (start < s.size()) {
				std::string c = s.substr(start, 3);
				if (c == "\xE3\x80\x82" || c == "\xE3\x80\x81" ||
				    c == "\xEF\xBC\x81" || c == "\xEF\xBC\x9F") {
					start += 3;
				} else {
					break;
				}
			}
		}
		chars = 0;
	};
	while (pos < s.size()) {
		if (uint8_t(s[pos]) < 128) {
			pos++;
			chars++;
		} else {
			std::string c = s.substr(pos, 3);
			pos += 3;
			chars++;
			if (c == "\xE3\x80\x82" || c == "\xE3\x80\x81" ||
			    c == "\xEF\xBC\x81" || c == "\xEF\xBC\x9F") {
				flush(pos);
				continue;
			}
		}
		if (chars >= 30)
			flush(pos);
	}
	flush(s.size());
}

// Render one kana sentence through yomi + speak. false on error.
bool talk_render(const std::string& sentence, bool reuse) {
	char phones[256];
	char tokens[256];
	if (chibi_yomi_read(sentence.c_str(), phones, sizeof phones,
			    tokens, sizeof tokens) <= 0) {
		talk_screen_puts("TALK ERR: yomi failed\n");
		return false;
	}
	int pushed = chibi_speak(phones, reuse ? 1 : 0, talk_sink);
	if (pushed < 0)
		return false;	// aborted (talk_abort set)
	if (pushed == 0) {
		talk_screen_puts("TALK ERR: synth failed\n");
		return false;
	}
	return true;
}

bool talk_speak_text(const char* raw, bool remember) {
	if (strlen(raw) > (size_t)talkjam::kMaxTextBytes) {
		talk_screen_puts("TALK ERR: text exceeds 1024 bytes\n");
		return false;
	}
	std::string kat, err;
	if (!talkjam::convert(std::string(raw), kat, err)) {
		talk_screen_puts("TALK ERR: ");
		talk_screen_puts(err.c_str());
		talk_screen_puts("\n");
		return false;
	}
	std::vector<std::string> sentences;
	talk_split(kat, sentences);
	if (sentences.empty()) {
		talk_screen_puts("TALK ERR: empty text\n");
		return false;
	}

	talk_begin();
	bool ok = false;
	for (size_t ci = 0; ci < sentences.size() && !talk_abort; ci++) {
		if (!talk_render(sentences[ci], ci > 0))
			break;
		ok = true;
		// Small pause between sentences (as in the stage 31
		// build: 1/10 s at the 24 kHz engine rate).
		if (ci + 1 < sentences.size() && !talk_silence(24000 / 10)) {
			ok = false;
			break;
		}
	}
	if (ok && !talk_drain())
		ok = false;
	if (talk_abort) {
		talk_ring_clear();
		ok = false;
	}
	if (ok && remember) {
		strncpy(talk_last_raw, raw, talkjam::kMaxTextBytes);
		talk_last_raw[talkjam::kMaxTextBytes] = 0;
		talk_last_kind = 1;
	}
	return ok;
}

bool talk_speak_example(int example, bool remember) {
	if (example < 1 || example > talk_example_count)
		return false;
	return talk_speak_text(talk_examples[example - 1], remember);
}

void talk_print_terms() {
	// ASCII summary for the 32-column screen; the full terms are
	// in README.md and NOTICE.
	talk_screen_puts(
		"Voice: chibi-tts (ailog voice)\n"
		"Engine: chibi-asr-tts-esp32\n"
		"(chibi by Sakasegawa, S3 port\n"
		"by nnn112358, Corvelis; Apache-2.0)\n"
		"Models run offline from the SD\n"
		"card files CPZB/CHIBI_*.BIN.\n"
		"See README.md for the full\n"
		"license and credit list.\n");
}

} // namespace

// Stage 32: register a LISTEN recognition result as the last
// utterance (called from listen.cpp after a successful
// recognition). A following bare TALK then repeats it, which is
// what makes "LISTEN 5:TALK" a parrot line. The kana text handed
// over is the same half-width kana that was pushed into the key
// buffer.
extern "C" void IJB_listen_result(const char* kana) {
	if (!kana || !*kana)
		return;
	strncpy(talk_last_raw, kana, talkjam::kMaxTextBytes);
	talk_last_raw[talkjam::kMaxTextBytes] = 0;
	talk_last_kind = 1;
}

// BASIC side entry (declared in basic.h). text != NULL:
// speak it. text == NULL: example 0 = terms, -1 = repeat
// last, 1-7 = built-in example.
extern "C" void IJB_talk(const char* text, int example) {
	// Lazy engine bring-up: the model files (~14.5 MB) are read
	// from the SD card on the first TALK/LISTEN of a session.
	if (!chibi_ready()) {
		chibi_set_yield_hook(talk_stop_execute);
		talk_screen_puts("CHIBI: loading models...\n");
		int rc = chibi_start();
		if (rc == 0) {
			talk_screen_puts("CHIBI: ready\n");
		} else {
			const char* msg =
				rc == -1 ? "microSD not ready\n" :
				rc == -2 ? "model file missing\n(put CHIBI_TRIO/TTS/DECODER.BIN in CPZB/)\n" :
				rc == -3 ? "model CRC mismatch\n(re-copy CHIBI_TRIO.BIN)\n" :
					   "engine init failed\n";
			talk_screen_puts("CHIBI ERR: ");
			talk_screen_puts(msg);
			return;
		}
	}
	if (text) {
		talk_speak_text(text, true);
	} else if (example == 0) {
		talk_print_terms();
	} else if (example == -1) {
		if (talk_last_kind == 1)
			talk_speak_text(talk_last_raw, false);
		else if (talk_last_kind == 2)
			talk_speak_example(talk_last_example, false);
		else
			talk_screen_puts("TALK ERR: no previous speech\n");
	} else if (example >= 1 && example <= talk_example_count) {
		talk_speak_example(example, true);
	} else {
		talk_screen_puts("TALK ERR: example 1-7\n");
	}
}


// ----------------------------------------------------------------
// Minimal libc stubs for libstdc++/engine references that
// Circle does not provide. Only what the link actually
// needs; ctype helpers are real (reading.cpp uses them),
// the rest serve libstdc++ error paths that should never
// run (allocation failure / terminate) - abort() halts.
extern "C" {
int isalpha(int c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
int tolower(int c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }
int toupper(int c) { return (c >= 'a' && c <= 'z') ? c - 32 : c; }
void* memchr(const void* s, int c, size_t n) {
	const unsigned char* p = (const unsigned char*)s;
	for (size_t i = 0; i < n; i++)
		if (p[i] == (unsigned char)c)
			return (void*)(p + i);
	return 0;
}
void abort(void) { for (;;) { } }
char* getenv(const char*) { return 0; }
int sprintf(char* buf, const char*, ...) { buf[0] = 0; return 0; }
size_t fwrite(const void*, size_t, size_t n, FILE*) { return n; }
int fputs(const char*, FILE*) { return 0; }
int fputc(int c, FILE*) { return c; }
// newlib reentrancy pointer referenced by libstdc++
// terminate paths; never dereferenced in practice.
struct _reent* _impure_ptr;
}
