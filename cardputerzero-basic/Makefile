#
# Makefile - CardputerZero CPZ BASIC (stage 32 boot fix: the
# chibi engine's static buffers push the kernel BSS end (_end)
# to ~5.71 MB, and Circle's sysinit() silently halts (black
# screen, before constructors or LCD init) when _end exceeds
# MEM_KERNEL_END, which is derived from KERNEL_MAX_SIZE
# (default 2 MB); fetch_sources.sh raises it to 6 MB in
# ../circle/include/circle/sysconfig.h and the Circle libraries
# must be rebuilt after that - stage 31: TALK speech
# synthesis - Koyori-TTS Nano (yossy, voice Tsukuyomi-chan)
# bundled under koyori/, TalkJam-compatible TALK command;
# stage 30: external LCD wiring matched to prior art
# (RESET=pin5, DC=pin3, LED=pin1); stage 29: defensive EXT
# output re-assert; stage 28: PbHub commands
# re-select Grove I2C mode on every call - pbhub_present()
# returned early on a cached version without grove_use_i2c(),
# so after any PRINT flipped the Grove pins to UART
# (DEFAULT_UARTMODE_TXD) every later PbHub command went out
# on UART pins and silently failed; stage 27: PbHub RGB pacing - WS.LED single-LED writes now wait total*50us+2ms and retry up to 5 times instead of aborting, total cap raised 34 -> 74 with array colors wrapping and the repeat argument honored; stage 26: SWITCH
# display-select fixes from the 2026-12-16 hardware report -
# an explicit SWITCH 2 / LCD 1 with no external panel (and
# any out-of-range value) is now an Illegal argument error
# instead of silently keeping the previous display and
# printing OK; the external probe needs two agreeing ID
# reads so a floating MISO line cannot select a nonexistent
# panel; backlights are applied from one place after every
# selection change, the internal PWM3 duty write is verified
# by readback with retries, and Service() re-checks it once
# a second and corrects any disagreement; stage 25: boot hang
# fix - the stage 21 ST7796 band buffer (~100 KB) made the
# LCD clear-black paths issue a single SPI write over
# Circle's 16-bit transfer-length assert, halting the boot
# in LcdInit with the internal panel showing GRAM noise;
# pixel-data writes are now split into <= 32 KB chunks in
# SpiWriteChunked(), and the band buffer moved from the
# CKernel object (128 KB kernel stack in main()) to BSS;
# stage 24: EXT
# connector general-purpose I/O as ports 13-16 - OUT/IN
# bitmaps extended, CLO resets to inputs, exclusive with
# the external LCD: conflicting OUT and any PWM/ANA on
# 13-16 raise a BASIC error, IN() reports EXT bits 0
# while the panel is selected, SWITCH 2 reclaims the pins;
# stage 23: PWM argument
# meanings corrected to the official form - PWM port, pulse
# width, period; duty = width / period, omitted period
# defaults to 2000 (20 ms) as on IchigoJam-P; before, width
# and period were swapped; stage 22: display
# select reworked to the user's SWITCH numbering - SWITCH 0
# internal LCD / 1 HDMI / 2 external LCD, backlights follow
# the selection, HDMI signal always up; the old stages 6-21
# numbering stays as a new LCD alias keyword appended to a
# port-local tokens_v1.5.h copy, reachable via a longest-
# match tokenizer; stage 21: external
# LCD gains ST7796 (480x320, MSP4021 class) support next to
# the ILI9341 - ID read (0xD3: 0x93,0x41 vs 0x77,0x96)
# auto-detects the controller, each with its own init
# sequence; the ST7796 draws 32x24 cells at 15x13 px
# (480x312, centred), renderer reads the panel width too;
# stage 20: preset
# retune from the stage 17/19 listening report - flute
# breath 7% -> 3%, piano strike thickened with faster
# brightness fall, violin brightened with deeper vibrato
# and a bow-noise mix, drum gains a sine body under its
# noise (new SND_MODE_DRUM), hi-hat decay 45 -> 140 ms,
# kick becomes a fixed 150 -> 45 Hz pitch envelope with
# a 320 ms decay and a head click, no longer following
# the note; sound.h only, no other behaviour changes;
# stage 19: battery
# suffix format corrected per the user - the period in
# stage 18 was a typo; now five spaces and no period,
# "CPZ BASIC 1.0.0     batt.85%"; stage 18: the boot
# title gains a battery suffix from the BQ27220 fuel gauge
# (I2C1 0x55, RelativeStateOfCharge 0x2C) in the user-
# specified format "CPZ BASIC 1.0.0.    batt.85%", read
# once at startup with a voltage plausibility check and
# silently omitted when the gauge/battery does not answer;
# stage 17: click fix -
# the synth trigger keeps the waveform phase continuous
# across pitch changes and retriggers (it reset to 0 on
# every note, stepping the output up to full scale), with a
# 1 ms dezipper crossfade for residual steps; the microSD
# storage folder and slot file names are renamed
# IJB/IJBnn.TXT -> CPZB/CPZBnn.TXT (KBD.TXT keeps its name;
# the old layout is no longer read); the stage 15
# presets are differentiated further (piano/guitar bright-
# ness decays to a mellow table, violin vibrato deepened,
# flute given a slower attack, shallower vibrato and a
# breath-noise mix, organ attacks to full level at once);
# stage 16: boot title
# changed to this port's own name "CPZ BASIC 1.0.0" only
# (display-only; VER() still reports the core version 16100);
# stage 15: sound stage
# 3 - instrument presets and volume via MML extensions in
# this port's new local copy of psg.h: '@' + letter selects
# the timbre (@V violin, @F flute, @P piano, @O organ,
# @S square, @G guitar, @D drum, @K kick, @H hi-hat, the
# last three with noise / pitch-sweep generators and
# vibrato on the string/flute presets) and 'V' + number
# sets the volume V0-V15 (persisting across PLAY and
# applying to BEEP; the core has no volume of its own);
# stage 14: sound stage
# 2 - the fixed sine becomes a wavetable synth built from a
# harmonic recipe with an ADSR envelope, so low notes stay
# audible on the small speaker through their harmonics; the
# stage 10-13 sound diagnostics (boot burst sequence and
# the SND DIAG screen) are removed and boot is back to the
# plain title + OK; stage 13: the boot
# self-test tone is replaced by a scripted sound diagnostic
# sequence - length series, level series and a continuous
# pitch-step series, each burst announced on screen - to
# discriminate the AW8737A NCN AGC hypothesis for short
# tones being inaudible from the speaker; stage 12: the internal
# keyboard SYM number row now follows the keytop blue legends
# (! @ # ... instead of the linux,keymap1 symbols), and the
# internal LCD draws the font at its native 8x8 size, centred
# horizontally, while the external ILI9341 keeps 10x10 cells;
# stage 11: LCD font
# mapping switched to centre sampling so glyphs no longer
# look squeezed at the top, and the internal keyboard SYM
# layer letter rows fixed to match the keytop sub-legends
# (9 entries); stage 10: sound
# diagnostics - the codec clock now comes from the I2S bit
# clock as in M5Stack's production driver, plus a kernel
# boot self-test tone and an on-screen sound diag report;
# stage 9: KBD layout persists in IJB/KBD.TXT and applies
# to the USB keyboard only, the internal keyboard stays
# US; stage 8 added sound stage 1, ES8389 codec + I2S
# single-tone output; stage 7
# restored the LED command on the SYM key LED; stage 6 added
# the external ILI9341 LCD on the EXT connector, stage 5 the
# Grove/PbHub commands)
#
# Built outside the Circle tree against the already-configured
# Circle in ../circle (configure -r 3 -p aarch64-none-elf-, libs
# built with ./makeall). The IchigoJam_BASIC core headers are used
# read-only from ../ichigojam-firm, except basic.h, ram.h,
# psg.h and tokens_v1.5.h: this port carries local copies of
# those - basic.h/ram.h with the program area enlarged to
# 8192 bytes, psg.h with the stage 15 MML extensions,
# tokens_v1.5.h with the stage 22 LCD alias keyword appended
# (see the notes at their tops). The
# SDCard and FatFs addons must be built once first:
#   make -C ../circle/addon/SDCard
#   make -C ../circle/addon/fatfs
# (ChaN FatFs is used for storage because Circle's own
# CFATFileSystem only supports the root directory, while the
# SAVE/LOAD files live in the "IJB" folder on the card.)

CIRCLEHOME = ../circle

# Stage 31: Koyori-TTS Nano is C++ with <string>/<vector>, so
# the app objects need the C++ standard library headers and
# libstdc++ (Circle's STDLIB_SUPPORT level 3). The Circle
# libraries themselves stay as built. libm is only added by
# Rules.mk at level 1, so add it explicitly here.
STDLIB_SUPPORT = 3
EXTRALIBS += "$(shell aarch64-none-elf-gcc -print-file-name=libm.a)"

# Stage 32: the Koyori-TTS Nano engine objects are gone (TALK now
# uses the chibi engine); only koyori/talk_text.o (the TalkJam
# romaji/kana converter talk.cpp shares) remains from that folder.
OBJS	= main.o kernel.o ijb.o talk.o listen.o chibi_bridge.o \
	  koyori/talk_text.o \
	  chibi/src/asr/recognizer.o chibi/src/asr/encoder.o \
	  chibi/src/asr/fbank.o chibi/src/asr/ctc.o \
	  chibi/src/asr/matmul_q4.o chibi/src/asr/matmul_q8.o \
	  chibi/src/asr/nn_ops.o chibi/src/asr/subsample.o \
	  chibi/src/asr/kernels_ref.o chibi/src/asr/runtime.o \
	  chibi/src/core/synth.o chibi/src/core/s3/tts.o

LIBS	= $(CIRCLEHOME)/addon/SDCard/libsdcard.a \
	  $(CIRCLEHOME)/addon/fatfs/libfatfs.a \
	  $(CIRCLEHOME)/lib/sound/libsound.a \
	  $(CIRCLEHOME)/lib/usb/libusb.a \
	  $(CIRCLEHOME)/lib/input/libinput.a \
	  $(CIRCLEHOME)/lib/fs/libfs.a \
	  $(CIRCLEHOME)/lib/libcircle.a

# -fpermissive / -Wno-write-strings: the BASIC core is C code
# compiled as C++ in this single-TU layout (same approach as other
# C++ hosted ports); these flags downgrade the C-isms it relies on.
# Stage 32 (chibi engine): the chibi tree builds with CHIBI_CIRCLE
# (Circle bare-metal glue: heap allocs, no threads, timer/yield
# via chibi_bridge.cpp) and CHIBI_MAPPED (models live in one
# contiguous RAM block - no flash-mmap layout here, the pointer
# just happens to point at malloc'd memory instead of the flash
# window). CHIBI_YOMI folds the yomi inference into tts.cpp.
CFLAGS	+= -I. -I../ichigojam-firm/IchigoJam_BASIC \
	   -I$(CIRCLEHOME)/addon \
	   -Ichibi/include -Ichibi/work -Ichibi/src/asr -Ichibi/src/core \
	   -Ichibi/src/core/s3 \
	   -DCHIBI_CIRCLE -DCHIBI_MAPPED -DCHIBI_YOMI \
	   -fpermissive -Wno-write-strings -Wno-narrowing

# Chibi engine objects: the reference kernels are plain C++ (the
# P4 PIE assembly is not used here), so mirror the S3 build's
# float flags for throughput; only the engine gets them.
CHIBI_OBJS = chibi/src/asr/recognizer.o chibi/src/asr/encoder.o \
	     chibi/src/asr/fbank.o chibi/src/asr/ctc.o \
	     chibi/src/asr/matmul_q4.o chibi/src/asr/matmul_q8.o \
	     chibi/src/asr/nn_ops.o chibi/src/asr/subsample.o \
	     chibi/src/asr/kernels_ref.o chibi/src/asr/runtime.o \
	     chibi/src/core/synth.o chibi/src/core/s3/tts.o
$(CHIBI_OBJS): CPPFLAGS += -O3 -ffast-math -fno-math-errno

include $(CIRCLEHOME)/Rules.mk

-include $(DEPS)
