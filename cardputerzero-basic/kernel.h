// kernel.h - Circle kernel for the CardputerZero CPZ BASIC port.
// Based on Circle sample 08-usbkeyboard's kernel, with the text
// screen replaced by a raw frame buffer (the BASIC side draws
// its character VRAM itself) and an I2C master for the M5IOE1
// READY write.
#ifndef _kernel_h
#define _kernel_h

#include <circle/actled.h>
#include <circle/koptions.h>
#include <circle/devicenameservice.h>
#include <circle/bcmframebuffer.h>
#include <circle/serial.h>
#include <circle/exceptionhandler.h>
#include <circle/interrupt.h>
#include <circle/timer.h>
#include <circle/logger.h>
#include <circle/i2cmaster.h>
#include <circle/spimaster.h>
#include <circle/sound/i2ssoundbasedevice.h>
#include <circle/gpiopin.h>
#include <circle/usb/usbhcidevice.h>
#include <circle/usb/usbkeyboard.h>
#include <SDCard/emmc.h>
#include <fatfs/ff.h>
#include <circle/types.h>

enum TShutdownMode
{
	ShutdownNone,
	ShutdownHalt,
	ShutdownReboot
};

class CKernel
{
public:
	CKernel (void);
	~CKernel (void);

	boolean Initialize (void);

	TShutdownMode Run (void);

	// Called from the BASIC side via plat_service() (task level):
	// USB PnP update, keyboard report dispatch, 60 Hz tick dispatch,
	// keyboard LED update. Returns TRUE when a reboot was requested.
	boolean Service (void);

	void RequestReboot (void);

	// Selected main display (stage 22 SWITCH numbering):
	// 0 = internal LCD (ST7789v3), 1 = HDMI, 2 = external
	// LCD on the EXT connector (ILI9341 320x240, or since
	// stage 21 an ST7796 480x320, told apart by ID read).
	// The BASIC side mirrors its screen to the selected LCD
	// panel; the HDMI picture is always rendered. The LCD
	// backlights follow the selection (only the selected
	// panel is lit; both dark while HDMI is selected).
	// LcdReady() reports whether an LCD panel is selected
	// and ready to mirror to.
	boolean LcdReady (void) const
	{
		return m_nDisplayTarget == 2 ? m_bExtLcdReady
		     : m_nDisplayTarget == 0 ? m_bLcdReady : FALSE;
	}
	int LcdPanelWidth (void) const
	{
		return m_nDisplayTarget == 2 ? ExtLcdWidth () : 320;
	}
	int LcdPanelHeight (void) const
	{
		return m_nDisplayTarget == 2 ? ExtLcdHeight () : 170;
	}
	int DisplayTarget (void) const
	{
		return m_nDisplayTarget;
	}

	// Select the main display (the BASIC SWITCH/LCD
	// commands). Target 2 retries the external probe/init
	// when the panel was not found at boot. Returns TRUE
	// when the requested display is available and is now
	// selected; on FALSE (panel unavailable, or a target
	// outside 0-2) the previous selection stays in effect
	// and the BASIC side raises an Illegal argument error
	// (stage 26: until stage 25 the failure was silent, so
	// SWITCH 2 with no panel connected looked like it had
	// worked; the no-argument SWITCH cycle is the one form
	// that still skips an unavailable panel quietly).
	boolean DisplaySetTarget (int nTarget);

	// EXT connector general-purpose I/O (stage 24): BASIC
	// ports 13-16 = EXT pin 1/GPIO26, pin 3/GPIO23,
	// pin 5/GPIO22, pin 13/GPIO7. The same four pins are
	// the external LCD's RESET/backlight/DC/CS1, so they
	// are available only while the external LCD is not
	// selected; DisplaySetTarget(2) reclaims them and
	// resets the EXT state. ExtIoOut()/ExtIoOutAll()
	// return FALSE on that conflict (the BASIC side turns
	// it into an error); ExtIoIn() reports bits 12-15 and
	// returns 0 while the panel is selected; ExtIoReset()
	// returns the pins to inputs and is a no-op while the
	// panel is selected.
	boolean ExtIoOut (int nPort, int nState);
	boolean ExtIoOutAll (int nBits);
	int ExtIoIn (void);
	void ExtIoReset (void);

	// Modifier-key LED via the M5IOE1 (stage 3). nLed: 0 = SHIFT,
	// 1 = FN, 2 = SYM. nMode: 0 = off, 1 = slow blink, 2 = fast
	// blink, 3 = steady on (KEY_LED_MODE registers, protocol 4.3.10).
	void MatrixLed (int nLed, int nMode);

	// Grove connector (stage 5): GPIO4 is GROVE_FUNC_SW
	// (LOW = UART routed to the connector, HIGH = I2C1; the
	// power-on default is UART). The 5 V output is enabled
	// once at boot through the M5IOE1 (PYG4_GROVE_EN, <500 mA)
	// and left on. The UART side is the PL011 UART0 on
	// GPIO14/15, which Circle's CSerialDevice already runs
	// for the kernel log; the BASIC UART shares that device.
	void GroveInit (void);
	void GroveSetMode (boolean bI2C);
	void I2cSetClock (unsigned nHz);
	int I2cWrite (u8 ucAddress, const u8 *pBuffer, unsigned nCount);
	int I2cRead (u8 ucAddress, u8 *pBuffer, unsigned nCount);
	int I2cWriteRead (u8 ucAddress, const u8 *pWriteBuffer,
			  unsigned nWriteCount, u8 *pReadBuffer,
			  unsigned nReadCount);
	void GroveUartSetBaud (unsigned nBaudRate);
	int GroveUartRead (void);
	void GroveUartWrite (u8 ucChar);

	// microSD storage for BASIC SAVE/LOAD (stage 4): the boot
	// card, accessed through the Circle SDCard addon's EMMC
	// driver and the ChaN FatFs addon (Circle's own
	// CFATFileSystem is root-directory only, so it cannot put
	// the files in a folder). Slot n lives in the file
	// CPZB/CPZBnn.TXT inside the dedicated folder "CPZB" on the
	// card, created automatically when missing. Files that an
	// earlier build left behind (.BIN files, in the folder or
	// in the root) are not seen anymore.
	// Every failure is logged and reported to the caller;
	// BASIC startup never depends on the card being usable
	// for storage.
	boolean SdEnsureMounted (void);
	int SdReadSlot (int nSlot, void *pBuffer, unsigned nMaxSize);
	boolean SdWriteSlot (int nSlot, const void *pBuffer, unsigned nSize);

	// chibi engine models (stage 32): read/write a raw file
	// given as "SD:/CPZB/<name>" (relative to the boot card's
	// FatFs volume). Same error conventions as the slot API:
	// SdReadFile returns the byte count or -1.
	int SdReadFile (const char *pPath, void *pBuffer, unsigned nMaxSize);

	// Keyboard layout config (stage 9): the KBD command's
	// USB-side layout choice persists in the small text file
	// CPZB/KBD.TXT next to the SAVE/LOAD slots (the FILES
	// command is slot-driven, so it never sees this file).
	// SdReadKbdConfig() returns -1 while the card is not
	// ready, else 0 = US / 1 = JA; a missing or invalid
	// file reads as US.
	int SdReadKbdConfig (void);
	boolean SdWriteKbdConfig (int nMode);

	// Battery gauge (stage 18): TI BQ27220 fuel gauge on
	// I2C1 at 0x55, the chip the production OS loads through
	// the bq27220_v5 overlay. BatteryPercent() reads the
	// gauge's own RelativeStateOfCharge (register 0x2C,
	// percent) once, cross-checks the cell voltage
	// (register 0x08, mV) for plausibility, caches the
	// outcome and returns 0..100, or -1 when the gauge or
	// battery does not answer sanely.
	int BatteryPercent (void);

	// Sound (stage 8, sound stage 1): ES8389 codec setup over
	// I2C1, I2S playback through CI2SSoundBaseDevice and the
	// AW8737A speaker amp enable on GPIO24. SoundInit() runs
	// once from Run(); every failure is logged and leaves
	// m_bSoundReady FALSE, so BASIC never depends on audio.
	// SoundService() tops up the PCM queue from Service();
	// the samples themselves come from the BASIC side's tone
	// synth (ijb_sound_fill()).
	void SoundInit (void);
	void SoundService (void);

	// Stage 32: microphone capture (chibi LISTEN). MicStart
	// resets the capture ring and unmutes the codec's ADC;
	// MicStop mutes it again. The 48 kHz stereo DMA RX stream
	// is decimated 3:1 into a 16 kHz mono ring that
	// plat_mic_read() drains in task context.
	boolean MicStart (void);
	void MicStop (void);

	// Copy w*h RGB565 pixels (host byte order, row-major) to
	// the selected LCD panel, at logical landscape position
	// (x, y). The logical area is 320x170 (internal),
	// 320x240 (external ILI9341) or 480x320 (external
	// ST7796). A no-op while HDMI is selected.
	void LcdBlit (int x, int y, int w, int h, const u16 *pPixels);

private:
	void WriteM5IOE1Ready (void);

	// M5IOE1 register helpers (I2C1, address 0x4F).
	boolean M5IOE1WriteReg (u8 ucReg, u8 ucValue);
	boolean M5IOE1ReadReg (u8 ucReg, u8 *pValue);
	boolean M5IOE1UpdateReg (u8 ucReg, u8 ucMask, u8 ucValue);

	// Internal LCD (ST7789v3 on SPI0, reset/backlight via M5IOE1).
	// Every step logs and gives up on failure; BASIC on HDMI is
	// never blocked by an LCD problem.
	boolean LcdInit (void);
	boolean LcdResetPulse (void);
	boolean LcdPanelInit (void);
	boolean LcdBacklightOn (void);
	// PWM3 duty full / 0 (stage 22), written with readback
	// verification and retries (stage 26: the write result
	// used to be ignored by every caller, so a single lost
	// I2C write left the backlight disagreeing with the
	// selected display until the next switch).
	boolean LcdBacklightSet (boolean bOn);
	// Drive both LCD backlights from m_nDisplayTarget
	// (internal lit only for target 0, external only for
	// target 2 while it is ready and its pins are not
	// claimed as EXT GPIO). The one place that decides
	// backlight state, called after every selection
	// change, successful or not.
	void ApplyBacklights (void);
	// Once a second from Service(): read the PWM3 duty
	// back and rewrite it when it disagrees with the
	// selection (e.g. the M5IOE1 firmware's one-time
	// backlight init landing after our write), so the
	// backlight state is self-healing (stage 26).
	void BacklightService (void);
	boolean LcdWriteCommand (u8 ucCmd, const u8 *pParams,
				 unsigned nParams);
	boolean LcdWriteData (const void *pData, unsigned nCount);
	// Pixel-data SPI write split into <= 32 KB chunks:
	// Circle's CSPIMaster asserts a 16-bit transfer length
	// (stage 25, see kernel.cpp).
	boolean SpiWriteChunked (unsigned nChipSelect,
				 const void *pData, unsigned nCount);
	boolean LcdSetWindow (int x, int y, int w, int h);
	void LcdClearBlack (void);

	// External LCD (stage 6, ST7796 added in stage 21):
	// ILI9341 or ST7796 module on the EXT 2.54-14P connector
	// (Cap-Bus). The connector is dead until the M5IOE1's
	// PYG13_HAT_EN is switched on; the module then shares
	// SPI0 with the internal panel and is selected with CS1
	// (GPIO7). DC = GPIO23 (HAT_P1), RESET = GPIO22,
	// backlight = GPIO26 (HAT_P0). Detection reads the
	// controller ID over MISO (ILI9341: 0x93,0x41; ST7796:
	// 0x77,0x96); any failure leaves the internal panel as
	// the target.
	boolean HatPowerOn (void);
	boolean ExtLcdInit (void);
	int ExtLcdProbe (void);		// 0 = none, 1 = ILI9341, 2 = ST7796
	int ExtLcdProbeOnce (void); // one reset + ID read, same codes
	boolean ExtLcdPanelInit (int nKind);
	int ExtLcdWidth (void) const
	{
		return m_nExtLcdKind == 2 ? 480 : 320;
	}
	int ExtLcdHeight (void) const
	{
		return m_nExtLcdKind == 2 ? 320 : 240;
	}
	void ExtLcdResetPulse (void);
	boolean ExtLcdReadId (u8 ucCmd, u8 *pBuffer, unsigned nCount);
	boolean ExtLcdWriteCommand (u8 ucCmd, const u8 *pParams,
				    unsigned nParams);
	boolean ExtLcdWriteData (const void *pData, unsigned nCount);
	boolean ExtLcdSetWindow (int x, int y, int w, int h);
	void ExtLcdClearBlack (void);
	void ExtLcdBlit (int x, int y, int w, int h, const u16 *pPixels);

	// EXT general-purpose I/O helpers (stage 24). Index
	// 0-3 is BASIC port 13-16. ExtIoClaim() enables the
	// connector (HatPowerOn, which also selects GPIO over
	// USB for HAT_P0/P1) and parks all four pins as inputs;
	// ExtIoReleaseForLcd() resets the EXT state and puts
	// the pins back into their LCD roles (DC/RESET/
	// backlight outputs, GPIO7 as SPI0 CS1).
	CGPIOPin *ExtIoPin (int nIndex);
	void ExtIoSetInput (int nIndex);
	void ExtIoSetOutput (int nIndex, int nState);
	boolean ExtIoClaim (void);
	void ExtIoReleaseForLcd (void);

	// Internal matrix keyboard (stage 3): TCA8418 key scanner on
	// I2C1 (address 0x34), polled from Service(); no reset pulse
	// (the reset line is M5IOE1 PYG3, shared with the USB hub).
	boolean TcaInit (void);
	void TcaPoll (void);
	boolean TcaReadReg (u8 ucReg, u8 *pValue);
	boolean TcaWriteReg (u8 ucReg, u8 ucValue);

	static void KeyStatusHandlerRaw (unsigned char ucModifiers,
					 const unsigned char RawKeys[6],
					 void *pArg);

	static void KeyboardRemovedHandler (CDevice *pDevice, void *pContext);

private:
	// do not change this order
	CActLED			m_ActLED;
	CKernelOptions		m_Options;
	CDeviceNameService	m_DeviceNameService;
	CBcmFrameBuffer		m_FrameBuffer;
	CSerialDevice		m_Serial;
	CExceptionHandler	m_ExceptionHandler;
	CInterruptSystem	m_Interrupt;
	CTimer			m_Timer;
	CLogger			m_Logger;
	CI2CMaster		m_I2C;
	CUSBHCIDevice		m_USBHCI;
	CSPIMaster		m_SPI;		// SPI0 for both LCDs
	CGPIOPin		m_LcdDC;	// GPIO25, LCD D/C#
	CGPIOPin		m_GroveFuncSw;	// GPIO4, Grove UART/I2C switch
	CGPIOPin		m_ExtLcdDC;	// GPIO23, external LCD D/C# / EXT port 14
	CGPIOPin		m_ExtLcdRST;	// GPIO22, external LCD RESET# / EXT port 15
	CGPIOPin		m_ExtLcdBL;	// GPIO26, external LCD backlight / EXT port 13
	CGPIOPin		m_ExtIoCS1;	// GPIO7, SPI0 CS1 / EXT port 16 (stage 24)
	CGPIOPin		m_AmpEnable;	// GPIO24, speaker amp AW8737A EN

	boolean m_bSpiReady;
	boolean m_bLcdReady;
	boolean m_bExtLcdReady;		// external panel (stage 6)
	int m_nExtLcdKind;		// 0 = none, 1 = ILI9341, 2 = ST7796
	int m_nDisplayTarget;	// 0 = internal LCD, 1 = HDMI, 2 = external LCD (stage 22)
	boolean m_bExtIoClaimed;	// EXT pins in GPIO roles (stage 24)
	boolean m_bExtIoOutput[4];	// per port 13-16: output mode?
	boolean m_bExtIoValue[4];	// per port 13-16: driven state
	boolean m_bExtLcdDirty;		// panel may have been disturbed by EXT I/O
	boolean m_bLcdBacklightOn;	// desired internal backlight state (stage 26)
	unsigned m_nBacklightCheck;	// next PWM3 readback check tick (us)

	// Serialized (big-endian) pixel data for one LCD blit
	// lives in a file-static buffer in kernel.cpp, not in
	// this object: CKernel sits on the 128 KB kernel stack
	// in main(), and the stage 21 ST7796 band size (480x104
	// px, ~100 KB) left almost no headroom for nested calls
	// (stage 25). Blits are row bands of the panel-wide
	// logical screen (see display.h on the BASIC side); the
	// tallest band is the ST7796's 13 px cell at
	// magnification 8.
#define LCD_TXBUF_PIXELS	(480 * 104)	// widest x tallest band

	CEMMCDevice		m_EMMC;		// boot microSD (stage 4)
	FATFS			m_FileSystem;	// ChaN FatFs (addon/fatfs)
	boolean m_bEmmcReady;
	boolean m_bSdMounted;

	CUSBKeyboardDevice * volatile m_pKeyboard;

	volatile boolean m_bRebootRequest;

	// Latest keyboard report, written by the raw handler
	// (interrupt context), consumed by Service() (task level).
	volatile unsigned char m_ucReportModifiers;
	volatile unsigned char m_ucReportKeys[6];
	volatile boolean m_bReportPending;

	unsigned m_nNextTick;		// next 60 Hz tick time (us)
	boolean m_bTickStarted;
	int m_nLastLEDStatus;

	boolean m_bKbdReady;		// TCA8418 initialized (stage 3)
	unsigned m_nLastKbdPoll;	// last TCA8418 poll time (us)

	// Sound state (stage 8). m_pSound is created in
	// SoundInit() and lives for the whole run.
	CI2SSoundBaseDevice *m_pSound;
	boolean m_bSoundReady;
#define SOUND_BLOCK_FRAMES	128	// PCM pump block, stereo frames
	short m_SoundTxBuf[SOUND_BLOCK_FRAMES * 2];

	static CKernel *s_pThis;
};

#endif
