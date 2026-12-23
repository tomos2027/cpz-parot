// listen.cpp - Stage 32: LISTEN command (speech recognition).
//
// Engine: chibi-asr from chibi-asr-tts-esp32 (boards/s3; the ASR
// port by nnn112358, Corvelis packaging; Apache-2.0), ported to
// Circle AArch64 in chibi_bridge.cpp. Models come from the SD card
// (loaded lazily through the same chibi_start() path as TALK).
//
// Command surface (declared in basic.h, implemented here):
//
//   LISTEN [sec]   record from the built-in microphone (default
//                  5 s, range 1-60), recognize, print the text on
//                  screen and push the half-width kana into the
//                  key buffer, so the text arrives at the next
//                  INPUT / command as if typed. The result is also
//                  registered as the last utterance via
//                  IJB_listen_result(), so a bare TALK right after
//                  a LISTEN repeats it ("LISTEN 5:TALK" parrots).
//   LISTEN 0       show the engine terms.
//
// Blocks BASIC until done; ESC aborts recording and recognition.
// If nothing recognizable was captured (too short / all silence /
// no match), nothing is pushed and an error is shown.
//
// Audio path: kernel.cpp runs the PCM controller in TXRX mode and
// decimates the 48 kHz stereo DMA RX stream 3:1 into a 16 kHz mono
// ring (plat_mic_*); this TU drains that ring into a recording
// buffer and hands it to chibi_recognize(). The ASR expects at
// least 0.25 s of audio; the engine minimum used by the reference
// demo is 4000 samples.
//
// Kana handling: the recognizer returns kanji-kana text and, for
// pronunciation, a katakana string. The display shows the kanji-
// kana text when present (the core font renders the kana subset;
// hanzi falls back to kana here), and the key-buffer text is the
// full-width katakana converted to half-width kana (JIS X 0201,
// with voiced marks split off) so TALK can re-speak it verbatim.
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <string>
extern "C" {
unsigned talk_ring_free(void);
unsigned talk_ring_level(void);
void talk_ring_push(short s);
void talk_ring_clear(void);
int talk_stop_execute(void);	// pumps service, 1 = ESC
void talk_screen_puts(const char* s);
void talk_silence_tone(void);	// stop PLAY/BEEP tone

// chibi engine bridge (chibi_bridge.cpp; shared with talk.cpp).
int chibi_start(void);
int chibi_ready(void);
int chibi_recognize(const int16_t *pcm, int n,
		    char *out_text, int text_max,
		    char *out_kana, int kana_max);

// kernel.cpp (plat_bridge.h equivalents).
int plat_mic_start(void);
void plat_mic_stop(void);
int plat_mic_read(short *data, int maxsamples);
int plat_mic_level(void);
int plat_mic_active(void);

// ijb.cpp (stage 32 bridge).
void listen_key_puts(const char* s);	// push into the key buffer

// talk.cpp: register the result as the last utterance so a
// following bare TALK repeats it (LISTEN 5:TALK parrot).
void IJB_listen_result(const char* kana);
}

#include "koyori/talk_text.h"		// talkjam::kMaxTextBytes

namespace {

constexpr int kSampleRate = 16000;
constexpr int kMinSamples = 4000;	// engine minimum (0.25 s)
constexpr int kMaxSamples = 60 * kSampleRate;
constexpr int kDefaultSeconds = 5;

// 60 s recording buffer, static BSS (1.92 MB; the Pi CM0 has RAM
// to spare, and the chibi engine's own capture ring stays unused
// so LISTEN and TALK never collide on engine memory).
int16_t listen_rec[kMaxSamples];

bool listen_abort;

// Full-width katakana -> half-width kana (JIS X 0201 0xA1-0xDF),
// with voiced / semi-voiced marks split into trailing 0xDE / 0xDF.
// Returns the converted text in out; ASCII passes through.
const char* const kKanaMarks = "\xE3\x80\x82\xE3\x80\x81\xEF\xBC\x81\xEF\xBC\x9F\xE3\x83\xBB\xE3\x83\xBC";

bool is_kana_mark(const char* c) {
	return !strncmp(c, "\xE3\x80\x82", 3)	// 。
	    || !strncmp(c, "\xE3\x80\x81", 3)	// 、
	    || !strncmp(c, "\xEF\xBC\x81", 3)	// ！
	    || !strncmp(c, "\xEF\xBC\x9F", 3);	// ？
}

// half-width kana code for one katakana character, plus voiced mark
struct KanaOut {
	char c1;
	char c2;	// 0 = none, 0xDE voiced, 0xDF semi-voiced
};

KanaOut kata_to_half(const char* c) {
	// (UTF-8 katakana, half-width code, voiced mark)
	struct Pair { const char* w; char c1; char c2; };
	static const Pair table[] = {
		{"ァ", 0xA7, 0}, {"ア", 0xB1, 0}, {"ィ", 0xA8, 0}, {"イ", 0xB2, 0},
		{"ゥ", 0xA9, 0}, {"ウ", 0xB3, 0}, {"ェ", 0xAA, 0}, {"エ", 0xB4, 0},
		{"ォ", 0xAB, 0}, {"オ", 0xB5, 0}, {"カ", 0xB6, 0}, {"ガ", 0xB6, 0xDE},
		{"キ", 0xB7, 0}, {"ギ", 0xB7, 0xDE}, {"ク", 0xB8, 0}, {"グ", 0xB8, 0xDE},
		{"ケ", 0xB9, 0}, {"ゲ", 0xB9, 0xDE}, {"コ", 0xBA, 0}, {"ゴ", 0xBA, 0xDE},
		{"サ", 0xBB, 0}, {"ザ", 0xBB, 0xDE}, {"シ", 0xBC, 0}, {"ジ", 0xBC, 0xDE},
		{"ス", 0xBD, 0}, {"ズ", 0xBD, 0xDE}, {"セ", 0xBE, 0}, {"ゼ", 0xBE, 0xDE},
		{"ソ", 0xBF, 0}, {"ゾ", 0xBF, 0xDE}, {"タ", 0xC0, 0}, {"ダ", 0xC0, 0xDE},
		{"チ", 0xC1, 0}, {"ヂ", 0xC1, 0xDE}, {"ッ", 0xAF, 0}, {"ツ", 0xC2, 0},
		{"ヅ", 0xC2, 0xDE}, {"テ", 0xC3, 0}, {"デ", 0xC3, 0xDE}, {"ト", 0xC4, 0},
		{"ド", 0xC4, 0xDE}, {"ナ", 0xC5, 0}, {"ニ", 0xC6, 0}, {"ヌ", 0xC7, 0},
		{"ネ", 0xC8, 0}, {"ノ", 0xC9, 0}, {"ハ", 0xCA, 0}, {"バ", 0xCA, 0xDE},
		{"パ", 0xCA, 0xDF}, {"ヒ", 0xCB, 0}, {"ビ", 0xCB, 0xDE}, {"ピ", 0xCB, 0xDF},
		{"フ", 0xCC, 0}, {"ブ", 0xCC, 0xDE}, {"プ", 0xCC, 0xDF}, {"ヘ", 0xCD, 0},
		{"ベ", 0xCD, 0xDE}, {"ペ", 0xCD, 0xDF}, {"ホ", 0xCE, 0}, {"ボ", 0xCE, 0xDE},
		{"ポ", 0xCE, 0xDF}, {"マ", 0xCF, 0}, {"ミ", 0xD0, 0}, {"ム", 0xD1, 0},
		{"メ", 0xD2, 0}, {"モ", 0xD3, 0}, {"ャ", 0xAC, 0}, {"ヤ", 0xD4, 0},
		{"ュ", 0xAD, 0}, {"ユ", 0xD5, 0}, {"ョ", 0xAE, 0}, {"ヨ", 0xD6, 0},
		{"ラ", 0xD7, 0}, {"リ", 0xD8, 0}, {"ル", 0xD9, 0}, {"レ", 0xDA, 0},
		{"ロ", 0xDB, 0}, {"ワ", 0xD3, 0}, {"ヰ", 0xD3, 0}, {"ヱ", 0xD3, 0},
		{"ヲ", 0xA6, 0}, {"ン", 0xDD, 0}, {"ヴ", 0xB3, 0xDE}, {"ー", 0xB0, 0},
	};
	for (auto &p : table) {
		if (!strncmp(c, p.w, 3))
			return {p.c1, p.c2};
	}
	return {0, 0};
}

// Convert recognized text to half-width kana. Non-kana characters
// (kanji, latin) are dropped - the kana string is what TALK re-
// speaks and what fits the BASIC key buffer.
std::string to_half_kana(const std::string& s) {
	std::string out;
	for (size_t i = 0; i < s.size();) {
		if (uint8_t(s[i]) < 128) {
			out += s[i++];
			continue;
		}
		if (i + 3 > s.size())
			break;
		const char* c = s.c_str() + i;
		i += 3;
		if (is_kana_mark(c)) {
			out += 0xA1;	// punctuation -> the half-width space row
			continue;
		}
		KanaOut k = kata_to_half(c);
		if (k.c1) {
			out += k.c1;
			if (k.c2)
				out += k.c2;
		}
		// unknown kanji/latin triplets: skip
	}
	return out;
}

void listen_terms() {
	talk_screen_puts(
		"ASR: chibi-asr (chibi series by\n"
		"Sakasegawa, S3 port by nnn112358,\n"
		"Corvelis; Apache-2.0)\n"
		"LISTEN [sec] records and shows the\n"
		"recognized text; the kana goes to\n"
		"the key buffer and a following\n"
		"bare TALK repeats it.\n");
}

// Record up to seconds (1-60). Returns the sample count collected
// (>= kMinSamples when a recognition attempt makes sense), 0 on
// immediate abort, -1 on mic error.
int listen_record(int seconds) {
	if (seconds < 1)
		seconds = 1;
	if (seconds > 60)
		seconds = 60;
	if (!plat_mic_start()) {
		talk_screen_puts("LISTEN ERR: mic not ready\n");
		return -1;
	}
	int target = seconds * kSampleRate;
	if (target > kMaxSamples)
		target = kMaxSamples;
	int collected = 0;
	unsigned last_report = 0;
	bool stopped_early = false;
	while (collected < target) {
		// Drain the capture ring while it has data.
		int n = plat_mic_read(listen_rec + collected, target - collected);
		if (n > 0) {
			collected += n;
		}
		if (talk_stop_execute()) {
			listen_abort = true;
			stopped_early = true;
			break;
		}
		// One progress dot per second, so the recording state
		// is visible on the text screen.
		unsigned level = (unsigned) collected / kSampleRate;
		if (level != last_report) {
			last_report = level;
			talk_screen_puts(".");
		}
		if (n == 0) {
			// Ring empty: brief pause keeps the pump running
			// (talk_stop_execute already pumps ijb_service).
		}
	}
	plat_mic_stop();
	if (listen_abort) {
		talk_screen_puts(" ABORT\n");
		// still try to use what was captured
	}
	if (stopped_early && collected == 0)
		return 0;
	return collected;
}

} // namespace

// BASIC side entry (declared in basic.h). text is reserved (pass
// NULL); example 0 = terms, 1-60 = record seconds (default 5).
extern "C" void IJB_listen(const char* text, int example) {
	(void) text;
	if (example == 0) {
		listen_terms();
		return;
	}

	// Lazy engine bring-up (same path as TALK).
	if (!chibi_ready()) {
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

	listen_abort = false;
	talk_screen_puts("LISTEN: speak now ");
	int collected = listen_record(example);
	if (collected < 0)
		return;
	if (collected < kMinSamples) {
		talk_screen_puts("\nLISTEN ERR: too short\n");
		return;
	}

	char textbuf[talkjam::kMaxTextBytes + 1];
	char kanabuf[256];
	int count = chibi_recognize(listen_rec, collected,
				    textbuf, sizeof textbuf,
				    kanabuf, sizeof kanabuf);
	if (listen_abort && count <= 0) {
		return;	// ESC during recognition: silent stop
	}
	if (count <= 0) {
		talk_screen_puts("\nLISTEN ERR: not recognized\n");
		return;
	}

	// Show the recognized text. The kana string is what goes to
	// the key buffer and the last-utterance slot (the kanji-kana
	// text cannot be spoken back by TALK's romaji/kana input).
	std::string shown = textbuf;
	std::string kana = to_half_kana(kanabuf[0] ? kanabuf : textbuf);
	talk_screen_puts("\n");
	talk_screen_puts(shown.c_str());
	talk_screen_puts("\n");

	// Push the kana into the key buffer (arrives at the next
	// INPUT / typed command) and register it as the last
	// utterance for a following bare TALK.
	if (!kana.empty()) {
		listen_key_puts(kana.c_str());
		IJB_listen_result(kana.c_str());
	}
}
