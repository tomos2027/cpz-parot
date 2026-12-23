// ijb.cpp - CPZ BASIC translation unit for CardputerZero.
//
// Single-TU layout modeled on the Pico port (IchigoJam_P): the
// header-only IchigoJam_BASIC core is included together with this
// port's platform headers (config/keyboard/display/io/system/sound/
// storage/i2c/ext_ws/usr/mainc_funcs), and the REPL at the bottom
// follows IchigoJam_P/src/main.c. The Circle kernel (kernel.cpp)
// talks to this TU only through plat_bridge.h.
//
// Platform timing model: there is no timer interrupt on this side.
// ijb_service() (called from the REPL loop, IJB_wait and
// stopExecute) lets the kernel pump USB input and advance the
// 60 Hz tick, which drives frames/linecnt, psg_tick(), key
// auto-repeat and frame buffer rendering.

#define IJB_BUILD 0
#define IJB_VER 161
#define printf(...)	// like the Pico port's IJB_PICO_NO_PRINT

#include "plat_bridge.h"
#include <circle/setjmp.h>

// Forward declaration: defined at the bottom of this file, used by
// platform headers (stopExecute, IJB_wait, video_waitSync, ...).
static void ijb_service(void);

// IchigoJam_BASIC core (same include order as IchigoJam_P's
// all_includes.h, minus the pico-sdk/PicoDVI/TinyUSB parts).
#include "config.h"
#include "ichigojam-stddef.h"
// Stage 4: include this port's ram.h before the remaining core
// headers (it needs ichigojam-stddef.h's types, hence this
// position). It is a copy of the core's ram.h with
// SIZE_RAM_LIST enlarged to (8192 + 2); once its include guard
// is set, the core's own ram.h (included by screen.h and
// basic.h below) is skipped, so the enlarged layout applies to
// the whole translation unit. This port's basic.h (a copy with
// IJB_SIZEOF_LIST (8192 + 2)) is likewise picked up instead of
// the core's, because this file's directory is searched first
// for quoted includes.
#include "ram.h"
#include "random.h"
#include "lang.h"
#include "vars.h"
#include "screen.h"
#include "error.h"
#include "psg.h"
#include "basic.h"

// Key conversion tables (used by keyboard.h's set_keymap()).
#include "keymap_tables.h"

// Platform layer.
#include "grove.h"
#include "i2c.h"
#include "storage.h"
#include "keyboard.h"
#include "display.h"
#include "io.h"
#include "system.h"
#include "sound.h"

// Stage 31: bridge for the TALK speech TU (talk.cpp, which
// cannot share this TU's headers). PCM ring lives in
// sound.h; ESC poll and screen output are core services.
extern "C" {
unsigned talk_ring_free(void) { return snd_talk_free(); }
unsigned talk_ring_level(void) { return snd_talk_level(); }
void talk_ring_push(short s) { snd_talk_push(s); }
void talk_ring_clear(void) { snd_talk_clear(); }
int talk_stop_execute(void) { return stopExecute(); }
void talk_screen_puts(const char* s) { screen_puts((char*)s); }
void talk_silence_tone(void) { _g.psgtone = 0; }

// Stage 32: bridge for the LISTEN recognition TU (listen.cpp).
// Recognition results are pushed into the key buffer as
// half-width kana so a program can consume them at the next
// INPUT / command; the screen output and ESC poll reuse the
// talk_* services above.
void listen_key_puts(const char* s) { key_push((char*)s); }
}
#include "ext_ws.h"
#include "mainc_funcs.h"
#include "usr.h"

// Romaji-kana conversion (core header; uses key_pushc, so it comes
// after keyboard.h, as in the Pico port's include order).
#include "romajikana.h"

// ----------------------------------------------------------------
// Bridge functions called from kernel.cpp
// ----------------------------------------------------------------

static jmp_buf s_reboot_jmp;
static int s_in_service;

static void ijb_service(void) {
	if (s_in_service)
		return;
	s_in_service = 1;
	// Stage 9: restore the persisted USB keyboard layout
	// before any pending key report is dispatched, retrying
	// while the microSD mount is still pending (no-op once
	// restored or once KBD has been used).
	kbd_config_service();
	int reboot = plat_service();
	// Grove UART receive (stage 5): while the connector is
	// routed to the UART and reception is enabled (the UART
	// command's rxd mode), bytes arriving there join the key
	// input, mirroring the Pico port's UART RX interrupt.
	if (_g.uartmode_rxd && !grove_is_i2c()) {
		for (int i = 0; i < 64; i++) {
			int c = plat_uart_read();
			if (c < 0)
				break;
			key_pushc((char)c);
		}
	}
	s_in_service = 0;
	if (reboot)
		longjmp(s_reboot_jmp, 1);
}

void plat_set_fb(unsigned int buffer, unsigned width, unsigned height,
                 unsigned pitch) {
	s_fb_addr = buffer;
	s_fb_width = width;
	s_fb_height = height;
	s_fb_pitch = pitch;
	fb_setup();
	s_prev_valid = 0;
}

int ijb_led_status(void) {
	// USB LED byte: bit1 = CapsLock. The core's key_flg.caps is
	// inverted against PC convention (caps=1 at boot produces
	// uppercase letters); light the LED in the lowercase mode.
	return key_flg.caps ? 0 : 2;
}

unsigned ijb_sound_fill(short* buf, unsigned nFrames) {
	// PCM pump entry for the kernel side: the synth itself
	// lives in sound.h and reads _g.psgtone directly.
	return snd_fill_pcm(buf, nFrames);
}

void ijb_tick_60hz(void) {
	frames++;
	_g.linecnt += 261;	// one frame of scanlines, as on the Pico port
	psg_tick();
	plat_key_repeat_service();
	plat_render();
	lcd_render();	// LCD mirror to the active panel (stage 2/6)
}

// ----------------------------------------------------------------
// USB keyboard report conversion.
// Port of process_kbd_report() in IchigoJam_P/src/hid_app.c,
// including function keys, caps semantics and kana toggling.
// Differences: no deep-sleep early return (no deep sleep here),
// time source is plat_time_us().
// ----------------------------------------------------------------

// Stage 9: nonzero while a report synthesized from the
// internal matrix keyboard is being converted. The matrix
// keyboard's legends are US, so its reports always go
// through the US table, independent of the USB-side layout
// (KBD command / persisted config). Everything else in the
// conversion (caps, function keys, the kana toggle paths)
// stays shared between the two keyboards.
static int s_matrix_report = 0;

static int find_key_in_report(const struct ijb_kbd_report* report, uint8 keycode) {
	for (int i = 0; i < 6; i++) {
		if (report->keycode[i] == keycode)
			return 1;
	}
	return 0;
}

static void toggle_kana_mode() {
	key_flg.kana = !key_flg.kana;
	_g.key_kana_buf_0 = _g.key_kana_buf_1 = 0;
}

static void delete_line_and_key_push(char* s) {
	key_pushc(24);
	key_push(s);
}

static void put_function_key(uint8 key) {
	switch (key) {
	case 0x3a: // F1
		key_push((char*)"\x13\x0c");
		break;
	case 0x3b: // F2
		delete_line_and_key_push((char*)"LOAD");
		break;
	case 0x3c: // F3
		delete_line_and_key_push((char*)"SAVE");
		break;
	case 0x3d: // F4
		delete_line_and_key_push((char*)"LIST\n");
		break;
	case 0x3e: // F5
		delete_line_and_key_push((char*)"RUN\n");
		break;
	case 0x3f: // F6
		delete_line_and_key_push((char*)"?FREE()\n");
		break;
	case 0x40: // F7
		delete_line_and_key_push((char*)"OUT0\n");
		break;
	case 0x41: // F8
		delete_line_and_key_push((char*)"VIDEO1\n");
		break;
	case 0x42: // F9
		delete_line_and_key_push((char*)"FILES");
		break;
	case 0x43: // F10
		delete_line_and_key_push((char*)"SWITCH\n");
		break;
	case 0x44: // F11
		key_pushc(0x0c);
		break;
	case 0x45: // F12
		key_pushc(24);
		break;
	default:
		break;
	}
}

void ijb_key_report(unsigned char modifiers, const unsigned char keys[6]) {
	static uint8 last_keycode = 0;

	struct ijb_kbd_report report;
	report.modifier = modifiers;
	report.reserved = 0;
	for (int i = 0; i < 6; i++)
		report.keycode[i] = keys[i];

	lp.last_key_report_time = plat_time_us();
	int no_keycode = 1;
	int should_reset_last_char = 1;
	const int is_ctrl = modifiers & 0x11;	// L/R Ctrl
	const int is_shift = modifiers & 0x22;	// L/R Shift
	const int is_alt = (modifiers & 0x44)	// L/R Alt
		|| find_key_in_report(&report, NOCHG);
	for (int i = 0; i < 6; i++) {
		uint8 keycode = report.keycode[i];
		if (keycode) {
			no_keycode = 0;
			if (find_key_in_report(&prev_report, keycode)) {
				// key is being held
				if (keycode == last_keycode) {
					should_reset_last_char = 0;
				}
			} else {
				// key was newly pressed
				int mods = ((is_alt ? 1 : 0) << 1) | (is_shift ? 1 : 0);
				uint8 ch = 0;
				if (keycode >= 128) {
					if (keycode == UNDBAR) {
						ch = '_';
					} else if (keycode == JAKANA) {
						toggle_kana_mode();
					} else if (keycode == YENPIPE) {
						ch = is_shift ? '|' : '\\';
					}
				} else if (s_matrix_report) {
					// Internal keyboard: US table, always (stage 9).
					ch = keycode_to_ascii_us[keycode][mods];
				} else {
					ch = keycode2ascii[keycode][mods];
				}

				if (is_ctrl && ch == ' ') {
					toggle_kana_mode();
				} else if (ch == 0) {
					if (keycode == 0x48) {	// Pause/Break = F12
						keycode = 0x45;
					}
					if (0x3a <= keycode && keycode <= 0x45) {
						put_function_key(keycode);
					} else if (keycode == 0x39) {	// CapsLock
						key_flg.caps = !key_flg.caps;
					}
				} else {
					if (key_flg.caps) {
						if ('a' <= ch && ch <= 'z') {
							ch -= 32;
						} else if ('A' <= ch && ch <= 'Z') {
							ch += 32;
						}
					}
					if (key_flg.kana) {
						ch = romajikana_input(ch);
					}
					if (ch == ESC) {
						_g.key_flg_esc = 1;
					}
					key_pushc(ch);
				}
				lp.last_char = ch;
				lp.is_first_putc = 1;
				last_keycode = keycode;
				should_reset_last_char = 0;
			}
		}
	}

	if (no_keycode) {
		if (is_ctrl && is_shift) {
			toggle_kana_mode();
		}
		if (is_ctrl && is_alt) {
			key_flg.insert = !key_flg.insert;
		}
	}
	if (should_reset_last_char) {
		lp.last_char = 0;
	}
	prev_report = report;
}

// ----------------------------------------------------------------
// Internal matrix keyboard (stage 3).
// The kernel polls the TCA8418 and reports raw matrix events
// through ijb_matrix_event(). Each event is translated into a
// virtual USB HID report and fed to ijb_key_report() above, so
// the internal keyboard shares the USB path's conversion
// machinery (caps/kana semantics, function keys, ESC flag) and
// its auto-repeat (plat_key_repeat_service works off
// lp.last_char, which ijb_key_report maintains). One part is
// NOT shared since stage 9: the ascii table. The KBD layout
// (US/JA) applies to the USB keyboard only; reports from
// this keyboard always convert with the US table (see
// s_matrix_report), matching its fixed US legends. Known limitation:
// ijb_key_report's prev_report is shared with the real USB
// keyboard, so holding the same key on both keyboards at once
// can lose a press; typing on one keyboard at a time (the normal
// case) is unaffected. BTN() still reads the USB report only.
//
// Key map source: the production OS overlay shipped in the
// official OS image (cardputerzero-v5-overlay.dtbo, node
// tca8418@34, compatible "m5stack,tca8418c"). Its three tables
// give (row, col, Linux keycode) per layer: base = linux,keymap,
// SYM layer = linux,keymap1, Fn layer = linux,keymap2. All
// modifiers (ctrl/alt/shift/sym/fn) are matrix keys; the M5IOE1
// only drives their LEDs. Positions below are row*10 + col.
// ----------------------------------------------------------------

// Special positions.
#define MK_POS_CTRL	30	// (3,0)
#define MK_POS_ALT	31	// (3,1)
#define MK_POS_SHIFT	41	// (4,1)
// NOTE: the overlay assigns the constant codes 389 to (4,2) and
// 383 to (4,3) in all three layers without naming them, and the
// node's sym-button-code (0x43) / fn-button-code (0x42) cannot be
// tied to positions from public sources. The initial working
// assignment was FN = (4,3), SYM = (4,2); the hardware test on
// 2026-12-08 showed them swapped, so the two defines below were
// exchanged: FN = (4,2), SYM = (4,3) is now confirmed.
#define MK_POS_SYM	43	// (4,3) confirmed 2026-12-08 (was 42)
#define MK_POS_FN	42	// (4,2) confirmed 2026-12-08 (was 43)

// Base layer: USB HID keycodes (0 = no key / handled elsewhere).
static const unsigned char mkb_base_hid[50] = {
	// row 0: '2' '3' '4' '5' '6' '7' '8' '9' '0' Backspace
	31, 32, 33, 34, 35, 36, 37, 38, 39, 42,
	// row 1: Q W E R T Y U I O P
	20, 26, 8, 21, 23, 28, 24, 12, 18, 19,
	// row 2: A S D F G H J K L Enter
	4, 22, 7, 9, 10, 11, 13, 14, 15, 40,
	// row 3: Ctrl Alt Z X C V B N M Space
	0, 0, 29, 27, 6, 25, 5, 17, 16, 44,
	// row 4: Esc Shift Sym Fn '1' - - - - Tab
	41, 0, 0, 0, 30, 0, 0, 0, 0, 43
};

// Fn layer (linux,keymap2): USB HID keycodes. 0 = fall back to
// the base layer (the production table keeps R/T/Y/G/V, Enter,
// Space, Esc, Tab unchanged), 0xFF = swallow (media / volume /
// brightness / help keys: no BASIC meaning).
static const unsigned char mkb_fn_hid[50] = {
	// row 0: F2 F3 F4 F5 F6 F7 F8 F9 F10 Delete
	59, 60, 61, 62, 63, 64, 65, 66, 67, 76,
	// row 1: PlayPause Prev Next . . . Brt- Brt+ F11 F12
	0xFF, 0xFF, 0xFF, 0, 0, 0, 0xFF, 0xFF, 68, 69,
	// row 2: Mute Vol- Vol+ Up . Help PrtSc Home PgUp .
	0xFF, 0xFF, 0xFF, 82, 0, 0xFF, 70, 74, 75, 0,
	// row 3: Ctrl Alt Left Down Right . Insert End PgDn .
	0, 0, 80, 81, 79, 0, 73, 77, 78, 0,
	// row 4: . . . . F1 - - - - .
	0, 0, 0, 0, 58, 0, 0, 0, 0, 0
};

// SYM layer: encoded as HID keycode | (shift ? 0x100 : 0), so the
// existing US ascii table produces the wanted character.
// 0 = fall back to the base layer. All rows follow the blue
// sub-legends printed on the keytops (the production table,
// linux,keymap1, encodes the letter positions as numpad/
// Japanese keycodes, which have no ASCII meaning for BASIC,
// and its number row does not match the legends either).
// If shift is also active, the shifted variant of the
// synthesized key is used (e.g. SYM+SHIFT+V = '<').
// Stage 12: the number row used to come from linux,keymap1,
// whose symbols do not match the keytops; the user reported
// that the blue legends (! @ # ...) could only be typed with
// shift. The digits are now encoded as digit keycode | 0x100,
// i.e. SYM+digit types the blue legend itself. SYM+SHIFT+digit
// yields the same symbol (the entry already carries shift, and
// an active shift forces shift on anyway); the digit itself is
// typed on the base layer.
static const unsigned short mkb_sym_hid[50] = {
	// row 0: '@' '#' '$' '%' '^' '&' '*' '(' ')' (BS: base)
	0x100 | 31, 0x100 | 32, 0x100 | 33, 0x100 | 34, 0x100 | 35,
	0x100 | 36, 0x100 | 37, 0x100 | 38, 0x100 | 39, 0,
	// row 1: '~' '`' '_' '-' '+' '=' '[' ']' '{' '}'
	0x100 | 53, 53, 0x100 | 45, 45, 0x100 | 46, 46, 47, 48,
	0x100 | 47, 0x100 | 48,
	// row 2: ';' ':' '\'' . '"' '<' '>' '\\' '|' .
	51, 0x100 | 51, 52, 0, 0x100 | 52, 0x100 | 54, 0x100 | 55,
	49, 0x100 | 49, 0,
	// row 3: . . . . . ',' '.' '/' '?' .
	0, 0, 0, 0, 0, 54, 55, 56, 0x100 | 56, 0,
	// row 4: . . . . '!' - - - - .
	0, 0, 0, 0, 0x100 | 30, 0, 0, 0, 0, 0
};

// Modifier latch state, mirroring the stock OS behaviour
// (official CardputerZero guide): hold = momentary, tap =
// one-shot for the next key, double-tap = lock until tapped
// again. The M5IOE1 LED shows the state (held: steady,
// one-shot: slow blink, locked: fast blink).
struct mkb_mod {
	int held;		// physically down
	int used;		// a key was pressed while held
	int latch;		// 0 = off, 1 = one-shot, 2 = locked
	int unlocking;		// pressed while locked: unlock on release
	int lock_pending;	// press follows a tap: lock on release
	unsigned long tap_end;	// release time of the last tap (us)
	int last_was_tap;
};
static struct mkb_mod mkb_shift, mkb_fn, mkb_sym;
static int mkb_ctrl_held, mkb_alt_held;

static int mkb_mod_active(const struct mkb_mod* m) {
	return m->held || m->latch;
}

// Stage 7: the BASIC LED command shares the SYM key LED
// (this board has no user LED; the user suggested borrowing
// one of the keyboard LEDs, and SYM's indication is the one
// that can yield). s_led_cmd_on is the LED command's own
// state, kept behind the modifier indication: while SYM is
// held or latched the modifier display wins (modes 3/1/2 as
// before), and when it clears, the LED command's state is
// what shows. Every SYM LED update flows through
// mkb_mod_led(), so the composition lives only here.
static int s_led_cmd_on = 0;

static void mkb_mod_led(int led, const struct mkb_mod* m) {
	int mode = 0;
	if (m->held)
		mode = 3;
	else if (m->latch == 1)
		mode = 1;
	else if (m->latch == 2)
		mode = 2;
	if (led == 2 && mode == 0 && s_led_cmd_on)
		mode = 3;	// LED command state, under the modifier display
	plat_matrix_led(led, mode);
}

// LED command entry point (IJB_led() in io.h forwards here).
// Only records the state and re-applies the composed SYM
// LED: if a modifier indication is currently showing, the
// visible LED does not change now; the new state appears
// when the indication clears.
void ijb_led_command_set(int on) {
	s_led_cmd_on = on ? 1 : 0;
	mkb_mod_led(2, &mkb_sym);
}

static void mkb_mod_press(struct mkb_mod* m, int led) {
	m->held = 1;
	m->used = 0;
	m->unlocking = 0;
	m->lock_pending = 0;
	if (m->latch == 2) {
		m->unlocking = 1;
	} else if (m->last_was_tap
		   && plat_time_us() - m->tap_end < 400000) {
		m->lock_pending = 1;
	}
	mkb_mod_led(led, m);
}

static void mkb_mod_release(struct mkb_mod* m, int led) {
	m->held = 0;
	m->last_was_tap = 0;
	if (m->unlocking) {
		m->latch = 0;
	} else if (m->used) {
		m->latch = 0;
	} else if (m->lock_pending) {
		m->latch = 2;
	} else {
		m->latch = 1;
		m->last_was_tap = 1;
		m->tap_end = plat_time_us();
	}
	m->unlocking = 0;
	m->lock_pending = 0;
	mkb_mod_led(led, m);
}

// Keys currently held, with the HID code latched at press time
// (later layer changes do not rewrite a held key).
struct mkb_down_entry {
	int pos;
	unsigned char hid;
	int xshift;	// this key needs the shift bit (SYM layer)
};
static struct mkb_down_entry mkb_down[6];
static int mkb_down_count = 0;

static void mkb_send_report(void) {
	unsigned char keys[6] = { 0, 0, 0, 0, 0, 0 };
	unsigned char mods = 0;
	int xshift = 0;
	if (mkb_ctrl_held)
		mods |= 0x01;
	if (mkb_alt_held)
		mods |= 0x04;
	for (int i = 0; i < mkb_down_count && i < 6; i++) {
		keys[i] = mkb_down[i].hid;
		if (mkb_down[i].xshift)
			xshift = 1;
	}
	if (mkb_mod_active(&mkb_shift) || xshift)
		mods |= 0x02;

	// Suppress exact duplicates (e.g. releasing a swallowed
	// key): an unchanged report would only disturb the shared
	// prev_report state on the USB side.
	static unsigned char last_mods = 0;
	static unsigned char last_keys[6] = { 0, 0, 0, 0, 0, 0 };
	static int last_valid = 0;
	if (last_valid && mods == last_mods) {
		int same = 1;
		for (int i = 0; i < 6; i++) {
			if (keys[i] != last_keys[i])
				same = 0;
		}
		if (same)
			return;
	}
	last_mods = mods;
	for (int i = 0; i < 6; i++)
		last_keys[i] = keys[i];
	last_valid = 1;

	// Stage 9: mark the source so the conversion uses the
	// US table for this keyboard regardless of the USB-side
	// KBD layout.
	s_matrix_report = 1;
	ijb_key_report(mods, keys);
	s_matrix_report = 0;
}

static void mkb_key_press(int pos) {
	// A key pressed while a modifier is held makes that
	// modifier momentary (no latch on release).
	if (mkb_shift.held)
		mkb_shift.used = 1;
	if (mkb_fn.held)
		mkb_fn.used = 1;
	if (mkb_sym.held)
		mkb_sym.used = 1;

	unsigned char hid = 0;
	int xshift = 0;
	int swallow = 0;
	if (mkb_mod_active(&mkb_fn)) {
		unsigned char f = mkb_fn_hid[pos];
		if (f == 0xFF)
			swallow = 1;
		else if (f)
			hid = f;
		else
			hid = mkb_base_hid[pos];
	} else if (mkb_mod_active(&mkb_sym)) {
		unsigned short s = mkb_sym_hid[pos];
		if (s) {
			hid = (unsigned char)(s & 0xFF);
			xshift = (s & 0x100) ? 1 : 0;
			if (mkb_mod_active(&mkb_shift))
				xshift = 1;
		} else {
			hid = mkb_base_hid[pos];
		}
	} else {
		hid = mkb_base_hid[pos];
	}

	// One-shot latches apply to this key; they are cleared
	// after the report is sent so the report still carries
	// the layer state.
	int consume_shift = mkb_shift.latch == 1;
	int consume_fn = mkb_fn.latch == 1;
	int consume_sym = mkb_sym.latch == 1;

	if (!swallow && hid && mkb_down_count < 6) {
		mkb_down[mkb_down_count].pos = pos;
		mkb_down[mkb_down_count].hid = hid;
		mkb_down[mkb_down_count].xshift = xshift;
		mkb_down_count++;
		mkb_send_report();
	}
	if (consume_shift) {
		mkb_shift.latch = 0;
		mkb_shift.last_was_tap = 0;
		mkb_mod_led(0, &mkb_shift);
	}
	if (consume_fn) {
		mkb_fn.latch = 0;
		mkb_fn.last_was_tap = 0;
		mkb_mod_led(1, &mkb_fn);
	}
	if (consume_sym) {
		mkb_sym.latch = 0;
		mkb_sym.last_was_tap = 0;
		mkb_mod_led(2, &mkb_sym);
	}
}

static void mkb_key_release(int pos) {
	for (int i = 0; i < mkb_down_count; i++) {
		if (mkb_down[i].pos == pos) {
			for (int j = i + 1; j < mkb_down_count; j++)
				mkb_down[j - 1] = mkb_down[j];
			mkb_down_count--;
			break;
		}
	}
	mkb_send_report();
}

void ijb_matrix_event(int row, int col, int pressed) {
	if (row < 0 || row > 4 || col < 0 || col > 9)
		return;
	int pos = row * 10 + col;
	switch (pos) {
	case MK_POS_CTRL:
		mkb_ctrl_held = pressed;
		mkb_send_report();
		break;
	case MK_POS_ALT:
		mkb_alt_held = pressed;
		mkb_send_report();
		break;
	case MK_POS_SHIFT:
		if (pressed)
			mkb_mod_press(&mkb_shift, 0);
		else
			mkb_mod_release(&mkb_shift, 0);
		mkb_send_report();
		break;
	case MK_POS_FN:
		if (pressed)
			mkb_mod_press(&mkb_fn, 1);
		else
			mkb_mod_release(&mkb_fn, 1);
		mkb_send_report();
		break;
	case MK_POS_SYM:
		if (pressed)
			mkb_mod_press(&mkb_sym, 2);
		else
			mkb_mod_release(&mkb_sym, 2);
		mkb_send_report();
		break;
	default:
		if (pressed)
			mkb_key_press(pos);
		else
			mkb_key_release(pos);
		break;
	}
}

// ----------------------------------------------------------------
// Init + REPL (modeled on IchigoJam_P/src/init.h ichigojam_init()
// and IchigoJam_P/src/main.c main()).
// ----------------------------------------------------------------

static void ichigojam_init() {
	SCREEN_W = CHAR_MAX_COLS;
	SCREEN_H = CHAR_MAX_ROWS;
	screen_clear();

	key_clearKey();
	key_flg.caps = 1;
	set_keymap(key_getKeyboardID());
	random_init();
	io_init();
	screen_clp();
	sound_init();
	uart_init_IJ();
	i2c0_init();
	flash_init();
	basic_init();

	// No @ARUN / sleep-wake auto run in stage 1: always show the
	// title and prompt. The boot beep sounds since stage 8
	// (it was silent while the sound output was a stub).
	psg_beep(10, 3);
	for (int i = 0;; i++) {
		char c = IJB_TITLE[i];
		if (c == '\n') {
			// Battery suffix (stage 18, format as
			// specified by the user; period removed
			// in stage 19 per the user's correction):
			// when the BQ27220 fuel gauge answers,
			// the title line becomes
			// "CPZ BASIC 1.0.0     batt.85%" - five
			// spaces, "batt." and the plain number
			// (no zero padding). When the gauge does
			// not answer (no battery / read failure),
			// the title stays exactly the plain
			// IJB_TITLE string.
			int batt = plat_battery_percent();
			if (batt >= 0) {
				char buf[16];
				int n = 0;
				buf[n++] = ' ';
				buf[n++] = ' ';
				buf[n++] = ' ';
				buf[n++] = ' ';
				buf[n++] = ' ';
				buf[n++] = 'b';
				buf[n++] = 'a';
				buf[n++] = 't';
				buf[n++] = 't';
				buf[n++] = '.';
				if (batt >= 100) {
					buf[n++] = '1';
					buf[n++] = '0';
					buf[n++] = '0';
				} else if (batt >= 10) {
					buf[n++] = (char)('0' + batt / 10);
					buf[n++] = (char)('0' + batt % 10);
				} else {
					buf[n++] = (char)('0' + batt);
				}
				buf[n++] = '%';
				buf[n] = '\0';
				put_str(buf);
			}
			put_chr('\n');
			break;
		}
		put_chr(c);
	}
	put_str("OK\n");
	_g.sleepflg = 0;
}

static void exec(char* s) {
	key_flg.bkinsert = key_flg.insert;
	key_flg.insert = 1;

	_g.screen_insertmode = 1;
	_g.key_flg_esc = 0;
	screen_showCursor(0);
	int res = basic_execute(s);
	if (_g.cursory == -1)
		_g.cursory = 0;
	if (res == BASIC_RESULT_EXECUTE && !noresmode) {
		put_str("OK\n");
	}
	if (res == BASIC_RESULT_STOP_OR_ERR) {
		key_clearKey();
	}

	key_flg.insert = key_flg.bkinsert;
}

void ijb_run(void) {
	if (setjmp(s_reboot_jmp)) {
		return;	// reboot requested (RESET command or Ctrl+Alt+Del)
	}
	ichigojam_init();

	char* linebuf = (char*)ram + OFFSET_RAM_LINEBUF;
	while (1) {
		ijb_service();
		screen_showCursor(1);
		IJB_random(1);
		int ch = key_getKey();
		if (ch <= 0) {
			continue;
		}
		if (_g.uartmode_txd & 4) {	// UART echo back (no-op sink)
			uart_putc(ch);
		}
		if (ch == ESC) {
			continue;
		}
		_g.screen_insertmode = key_flg.insert;
		screen_putc(ch);
		if (ch == RETURN) {
			uint8* s = screen_gets();
			if (*s == '\'') {
			} else if (*s != 0) {
				uint8 i;
				for (i = 0; i < N_LINEBUF; i++) {
					linebuf[i] = s[i];
					if (!s[i])
						break;
				}
				if (s[i]) {
					put_str("Too long\n");
				} else {
					linebuf[i] = 0;
					exec(linebuf);
				}
			}
		}
	}
}
