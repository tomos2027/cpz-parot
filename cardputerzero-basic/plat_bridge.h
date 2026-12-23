// plat_bridge.h - bridge between the Circle kernel TU (kernel.cpp)
// and the CPZ BASIC TU (ijb.cpp). Plain C linkage only, so the
// IchigoJam_BASIC core headers (which define their own uint/uint8 types)
// never have to be mixed with Circle headers in one translation unit.
#ifndef PLAT_BRIDGE_H
#define PLAT_BRIDGE_H

#ifdef __cplusplus
extern "C" {
#endif

// ---- implemented in ijb.cpp, called from kernel.cpp ----

// Runs the BASIC init + REPL loop. Returns only when a reboot
// was requested (Ctrl+Alt+Del on the USB keyboard).
void ijb_run(void);

// One USB HID boot-protocol keyboard report (called at task level
// from plat_service(), never from interrupt context).
void ijb_key_report(unsigned char modifiers, const unsigned char keys[6]);

// 60 Hz tick: frames/linecnt advance, psg_tick(), key repeat, render.
void ijb_tick_60hz(void);

// USB keyboard LED byte (bit0 NumLock, bit1 CapsLock, bit2 ScrollLock)
// reflecting the current BASIC keyboard state.
int ijb_led_status(void);

// Fill nFrames stereo frames (interleaved signed 16-bit, the
// mono mix on both channels) with the tone synth's output
// (sound stages 1-2). Called at task level from the kernel's
// PCM pump; returns the number of frames written (always
// nFrames).
unsigned ijb_sound_fill(short *pBuffer, unsigned nFrames);

// One internal matrix keyboard event (stage 3): row 0-4, col 0-9,
// pressed 1/0, from the TCA8418 key scanner. Called at task level
// from the kernel's poll, never from interrupt context.
void ijb_matrix_event(int row, int col, int pressed);

// ---- implemented in kernel.cpp, called from ijb.cpp ----

// Hands the HDMI frame buffer to the BASIC side before ijb_run().
// buffer is the CPU address of the frame buffer (32bpp), pitch in bytes.
void plat_set_fb(unsigned int buffer, unsigned width, unsigned height,
                 unsigned pitch);

// Periodic service: USB plug-and-play update, keyboard attach,
// pending keyboard report dispatch, 60 Hz tick dispatch, LED update.
// Returns 1 when a reboot was requested, otherwise 0.
int plat_service(void);

// ---- display select (stage 2/6/21, SWITCH in stage 22) ----

// The selected main display: 0 = internal LCD (ST7789v3),
// 1 = HDMI, 2 = external LCD (ILI9341 or ST7796 on the EXT
// connector). At boot the external panel is selected when it
// answers its ID read, otherwise the internal panel (the
// stage 6/21 auto-detection); SWITCH/LCD override at runtime.
// The HDMI signal itself is always output and always carries
// the BASIC picture; selecting HDMI only darkens both LCD
// backlights and stops the LCD mirror rendering. The LCD
// backlights follow the selection: only the selected panel
// is lit.

// 1 when an LCD panel is selected (target 0 or 2) and that
// panel was initialized successfully. The BASIC side mirrors
// its VRAM rendering to the LCD only then.
int plat_lcd_ready(void);

// Copy a rectangle of RGB565 pixels (host byte order, row-major,
// w*h entries) to the selected LCD panel at logical landscape
// position (x, y). The logical area is 320x170 (internal),
// 320x240 (external ILI9341) or 480x320 (external ST7796);
// the kernel adds the panel RAM offsets and serializes the
// pixels big-endian. A no-op while HDMI is selected.
void plat_lcd_blit(int x, int y, int w, int h,
		   const unsigned short *pixels);

// Select the main display (0/1/2 as above). Selecting the
// external panel retries its probe/init when it was not found
// at boot (stage 26: the probe needs two agreeing ID reads,
// so a floating MISO line cannot select a nonexistent
// panel). Returns 1 when the requested display is available
// and is now selected; on 0 (panel unavailable, or a target
// outside 0-2) the previous selection stays in effect and
// the BASIC side raises an Illegal argument error for an
// explicit request. Backlights are re-applied for the
// resulting selection either way.
int plat_display_set_target(int target);

// The currently selected display (0/1/2 as above).
int plat_display_target(void);

// Width/height in pixels of the selected LCD panel (320x170
// internal, 320x240 external ILI9341, 480x320 external
// ST7796; the internal size while HDMI is selected). The
// BASIC renderer asks every frame, so a switch takes effect
// immediately.
int plat_lcd_panel_w(void);
int plat_lcd_panel_h(void);

// ---- EXT connector general-purpose I/O (stage 24) ----

// BASIC ports 13-16 are four EXT connector pins, exclusive
// with the external LCD (which uses the same pins for RESET,
// backlight, DC and SPI CS1): port 13 = pin 1 / GPIO26,
// port 14 = pin 3 / GPIO23, port 15 = pin 5 / GPIO22,
// port 16 = pin 13 / GPIO7. They are usable only while the
// external LCD is not the selected display (SWITCH 0/1);
// selecting it (SWITCH 2) reclaims the pins and resets any
// EXT output state. Inputs default to input with the CM0
// pull-up enabled, except GPIO7: it reaches the connector
// through the TXB0104 level translator, whose weak keeper
// makes a pull-up ineffective, so it is a plain input meant
// for push-pull logic signals. The BASIC side turns a
// conflict (OUT/PWM/ANA on ports 13-16 while the external
// LCD is selected) into a BASIC error; IN() simply reports
// the EXT bits as 0 then.

// Drive one EXT port (13-16) as an output. Returns 1 on
// success, 0 when the external LCD owns the pins or the EXT
// connector could not be enabled.
int plat_ext_io_out(int port, int st);

// Drive all four EXT ports from bits 12-15 of a bitmap (the
// OUT bitmap form). Same return convention as above.
int plat_ext_io_out_all(int bits);

// EXT input bitmap in bits 12-15 (ports 13-16). A port that
// is currently an output reports its driven state. Returns
// 0 while the external LCD is selected.
int plat_ext_io_in(void);

// Return all EXT ports to inputs (the CLO command). A no-op
// while the external LCD is selected, so CLO never disturbs
// the panel.
void plat_ext_io_reset(void);

// ---- internal matrix keyboard (stage 3) ----

// Set a modifier-key LED mode through the M5IOE1 (kernel side).
// led: 0 = SHIFT, 1 = FN, 2 = SYM. mode: 0 = off, 1 = slow blink
// (one-shot armed), 2 = fast blink (locked), 3 = steady on (held).
void plat_matrix_led(int led, int mode);

// ---- Grove connector (stage 5) ----

// Set the Grove function switch (CM0 GPIO4): 0 routes the
// PL011 UART0 (GPIO14/15) to the connector (power-on default),
// 1 routes I2C1 (GPIO2/3). The two functions are exclusive.
void plat_grove_set_mode(int i2c);

// Set the clock of the shared I2C1 bus in Hz (BPS command).
// Everything on the bus (M5IOE1, TCA8418, Grove devices) sees
// the new clock; all of them tolerate 100-400 kHz.
void plat_i2c_set_clock(unsigned hz);

// Plain I2C1 write / read. Return the number of bytes
// transferred, or -1 on error (e.g. no ACK from the address).
int plat_i2c_write(unsigned addr, const unsigned char *data,
		   unsigned len);
int plat_i2c_read(unsigned addr, unsigned char *data, unsigned len);

// I2C1 write followed by a repeated-start read (the register
// access pattern of the M5IOE1 helpers). 0 = success, -1 = error.
int plat_i2c_write_read(unsigned addr, const unsigned char *wdata,
			unsigned wlen, unsigned char *rdata,
			unsigned rlen);

// Grove UART (= the PL011 UART0 that Circle's serial device
// already runs on GPIO14/15; the kernel logger shares it).
// plat_uart_set_baud re-initializes the serial device, so the
// log output changes baud rate together with the BASIC UART.
void plat_uart_set_baud(unsigned baud);

// Next received UART byte (0-255), or -1 when none is available.
// Polled from the BASIC side's service loop; never blocks.
int plat_uart_read(void);

// Send one raw byte (no NL translation), waiting for TX FIFO
// space like CSerialDevice::Write does.
void plat_uart_write(unsigned char c);

// ---- microSD storage (stage 4) ----

// Mount the boot microSD's FAT partition (idempotent, retried on
// each call until it succeeds). Returns 1 when the card is ready.
int plat_sd_prepare(void);

// Read the file for slot n into data (at most maxsize bytes).
// Returns the number of bytes read (>= 0), or -1 when the slot
// has no file or the card is unavailable.
int plat_sd_load(int slot, void *data, unsigned maxsize);

// Stage 32 (chibi engine): read a raw binary model file from the
// boot card. pPath is a FatFs path on the mounted volume (e.g.
// "SD:/CPZB/CHIBI_TRIO.BIN"). Returns the byte count read, or -1
// when the file is missing or the card is unavailable.
int plat_sd_read_file(const char *pPath, void *data, unsigned maxsize);

// Write size bytes from data to the file for slot n (created or
// truncated, flushed to the card before returning).
// 0 = success, 1 = error.
int plat_sd_save(int slot, const void *data, unsigned size);

// ---- keyboard layout config (stage 9) ----

// Load the persisted USB keyboard layout (the KBD command's
// choice) from the config file "CPZB/KBD.TXT" on the microSD.
// Returns -1 while the card is not ready yet (mount pending;
// the caller retries later). Any non-negative result is
// final: 0 = US, 1 = JA, where a missing or invalid file
// reads as US.
int plat_kbd_config_load(void);

// Persist the USB keyboard layout (0 = US, 1 = JA) to the
// config file, flushed before returning. 0 = success,
// 1 = error (e.g. card unavailable); the caller keeps the
// in-RAM layout either way.
int plat_kbd_config_save(int mode);

// ---- battery gauge (stage 18) ----

// Battery charge in percent (0..100) from the BQ27220 fuel
// gauge, read once and cached by the kernel. Returns -1 when
// the gauge or battery does not answer sanely (e.g. running
// without a battery); the caller then shows no percentage.
int plat_battery_percent(void);

// Monotonic time in microseconds.
unsigned long plat_time_us(void);

// ---- microphone capture (stage 32, chibi LISTEN) ----

// Start capturing from the built-in microphone (unmutes the
// codec's ADC, resets the 16 kHz capture ring). Returns 1 when the
// sound device is running and capture has started.
int plat_mic_start(void);

// Stop capturing (mutes the ADC again). Safe to call twice.
void plat_mic_stop(void);

// Drain up to maxsamples 16 kHz mono samples into data.
// Returns the sample count (0 while nothing new arrived).
int plat_mic_read(short *data, int maxsamples);

// Samples currently buffered in the capture ring (16 kHz).
int plat_mic_level(void);

// 1 while a capture is running.
int plat_mic_active(void);

// Ask the kernel to reboot: the next plat_service() call returns 1
// (used by the BASIC RESET command and Ctrl+Alt+Del handling).
void plat_request_reboot(void);

#ifdef __cplusplus
}
#endif

#endif
