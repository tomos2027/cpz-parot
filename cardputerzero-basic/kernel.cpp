// kernel.cpp - Circle kernel for the CardputerZero CPZ BASIC port.
// See kernel.h. The BASIC itself lives in ijb.cpp; this file owns
// the hardware (frame buffer, USB host, I2C) and the services the
// BASIC side pumps cooperatively through plat_bridge.h.
#include "kernel.h"
#include "plat_bridge.h"
#include <circle/util.h>
#include <assert.h>

static const char FromKernel[] = "kernel";

// M5IOE1 (I2C expander on CM0 I2C1, address 0x4F):
// register 0xB0 is READY (bit0). Writing 1 stops the automatic
// KEY_LED sequence (SHIFT/FN/SYM) that runs while READY=0.
// Source: M5Stack "CardputerZero M5IOE1 I2C Control Protocol",
// sections 1 and 4.3.1.
#define M5IOE1_ADDRESS		0x4F
#define M5IOE1_REG_READY	0xB0

// M5IOE1 GPIO registers (protocol sections 1.1 and 5.1). GPIO9-14
// live in the _H registers, one bit each in order: bit0 = PYG9 ...
// bit5 = PYG14. PYG12 (LCD reset) is bit3, PYG10 (backlight PWM)
// is bit1 (driven by PWM3, not by GPIO output).
#define M5IOE1_REG_GPIO_M_H	0x04	// direction, 1 = output
#define M5IOE1_REG_GPIO_O_H	0x06	// output level
#define M5IOE1_REG_GPIO_DRV_H	0x14	// drive, 0 = push-pull, 1 = open-drain
#define M5IOE1_PYG12_MASK	0x08
// PYG13_HAT_EN (bit4 of the same _H registers) gates the whole
// EXT connector: the level shifters' output enables and the
// 5VOUT load switch (stage 6, STAGE1_NOTES section 30.2).
#define M5IOE1_PYG13_MASK	0x10
// Backlight PWM3 (protocol section 7): frequency register is a
// little-endian Hz value, duty is 12 bit, high byte carries
// EN (bit7) and POL (bit6).
#define M5IOE1_REG_PWM_FREQ_L	0x25
#define M5IOE1_REG_PWM3_L	0x21
#define M5IOE1_REG_PWR_LED_STATUS 0xB9	// bit4: one-time BL init done

// M5IOE1 low GPIO registers (protocol sections 1.1 and 5.1):
// GPIO1-8 live in the _L registers, bit0 = PYG1 ... bit7 = PYG8.
#define M5IOE1_REG_GPIO_M_L	0x03	// direction, 1 = output
#define M5IOE1_REG_GPIO_O_L	0x05	// output level
#define M5IOE1_REG_GPIO_DRV_L	0x13	// drive, 0 = push-pull, 1 = open-drain
// PYG1_HAT_SW (bit0 of the _L registers) selects what EXT
// pins 1/3 (HAT_P0/P1) carry: LOW = GPIO26/GPIO23 (the
// power-on default, used by the external LCD RESET/backlight
// and by EXT ports 13/14 since stage 24), HIGH = the USB
// hub's USB4 D+/D-. HatPowerOn() drives it LOW explicitly
// instead of relying on the default.
#define M5IOE1_PYG1_MASK	0x01
// Modifier-key LED modes (protocol section 4.3.10): write 0 = GPIO
// mode, 1 = slow blink (500 ms), 2 = fast blink (150 ms),
// 3 = steady on. The LEDs are active low and wired to SHIFT = PYG8
// (GPIO_O_L bit7), FN = PYG9 (GPIO_O_H bit0), SYM = PYG11
// (GPIO_O_H bit2).
#define M5IOE1_REG_LED_SHIFT	0xBD
#define M5IOE1_REG_LED_FN	0xBE
#define M5IOE1_REG_LED_SYM	0xBF

// TCA8418 key scanner (internal keyboard, stage 3): I2C1 address
// 0x34, matrix 5 rows x 10 cols (46 keys). Register map and the
// init sequence follow the mainline Linux driver
// (drivers/input/keyboard/tca8418_keypad.c) and TI datasheet
// SCPS192. The chip's reset input is M5IOE1 PYG3, shared with the
// GL852G USB hub (protocol section 1.1: PYG3_KB&HUB_RST), so it
// is deliberately NOT pulsed: the hub demonstrably works on this
// board, which proves the shared reset line is released, and the
// TCA8418 is fully configurable over I2C from power-on state
// (the Linux driver never resets it either). GPIO27 (the chip's
// INT output) is not used; Service() polls the event FIFO.
#define TCA8418_ADDRESS		0x34
#define TCA_REG_CFG		0x01
#define TCA_REG_INT_STAT	0x02
#define TCA_REG_KEY_LCK_EC	0x03
#define TCA_REG_KEY_EVENT_A	0x04
#define TCA_REG_KP_GPIO1	0x1D
#define TCA_REG_KP_GPIO2	0x1E
#define TCA_REG_KP_GPIO3	0x1F
#define TCA_REG_DEBOUNCE_DIS1	0x29
#define TCA_REG_DEBOUNCE_DIS2	0x2A
#define TCA_REG_DEBOUNCE_DIS3	0x2B
// CFG = AI | KE_IEN | OVR_FLOW_IEN | INT_CFG | OVR_FLOW_M as
// written by the mainline driver (0x39 with AUTO_INCREMENT off).
#define TCA_CFG_VALUE		0x39
#define TCA_POLL_INTERVAL_US	8000	// ~125 Hz FIFO poll

// Battery fuel gauge (stage 18): TI BQ27220 on I2C1 at 0x55.
// The production OS loads it through the bq27220_v5 overlay
// (compatible ti,bq27220; 10 mohm sense resistor; 3.7 V /
// 1750 mAh design values in the overlay), and its capacity
// shows up as the standard power_supply percentage, which
// the Linux bq27xxx driver takes from the gauge's own
// RelativeStateOfCharge. Standard commands are 16-bit
// little-endian registers; the ones used here are Voltage()
// and RelativeStateOfCharge(). Reads need no unsealing.
#define BQ27220_ADDRESS		0x55
#define BQ27220_REG_VOLTAGE	0x08	// mV
#define BQ27220_REG_SOC		0x2C	// percent, 0..100

// Grove connector (stage 5): the function switch is CM0 GPIO4
// (GROVE_FUNC_SW, LOW = UART / HIGH = I2C1, power-on default is
// UART). The 5 V output enable is M5IOE1 PYG4_GROVE_EN, which
// lives in the _L GPIO registers at bit3 (bit0 = PYG1, so
// PYGn = bit n-1), push-pull, active high, <500 mA.
#define M5IOE1_PYG4_MASK	0x08

// Internal LCD: ST7789v3 on SPI0 (MOSI=G10, SCLK=G11, CE0=G8),
// D/C# on GPIO25. Logical landscape geometry 320x170 comes from
// the production overlay (cardputerzero-v5-overlay.dts: panel
// timing hactive=320, vactive=170); the panel RAM window is
// offset by +35 in the page (row) address, which is the centred
// position of the 170-wide visible area inside the 240-wide RAM
// ((240-170)/2 = 35, passed as vback-porch by that overlay and
// added by drm_mipi_dbi). The older fbtft overlay/driver pair
// uses +32 instead; 35 is the value the shipped OS uses.
#define LCD_WIDTH		320
#define LCD_HEIGHT		170
#define LCD_ROW_OFFSET		35
#define LCD_SPI_HZ		40000000	// fbtft overlay spi-max-frequency

// External LCD (stage 6, ST7796 added in stage 21): a generic
// SPI module (the user's ILI9341 is a 2.8" red-board type,
// MSP2807 class; the ST7796 is a 4.0" red-board MSP4021) on
// the EXT 2.54-14P connector. It shares SPI0 with the internal
// panel and uses CS1 (GPIO7), DC = GPIO23 (pin 3, HAT_P1),
// RESET = GPIO22 (pin 5), backlight = GPIO26 (pin 1,
// HAT_P0), powered from 5VOUT
// (pin 6) through the module's own 3.3 V regulator (J1 open
// on both module families). Landscape, no RAM offset:
// ILI9341 320x240, ST7796 480x320. The clock starts at
// 20 MHz: the path goes through a TXB0104 level translator,
// 33 ohm series resistors and jumper wires, unlike the
// internal panel's short on-board route. Raise EXT_LCD_SPI_HZ
// here if the hardware proves stable.
#define EXT_LCD_WIDTH		320	// ILI9341
#define EXT_LCD_HEIGHT		240
#define EXT_LCD_SPI_HZ		20000000
#define EXT_LCD_ID		0x9341
#define ST7796_WIDTH		480
#define ST7796_HEIGHT		320
#define ST7796_ID		0x7796

CKernel *CKernel::s_pThis = 0;

// Separate pointer for the plat_bridge.h free functions below
// (CKernel::s_pThis is private to the class).
static CKernel *s_pBridgeKernel = 0;

// Serialized (big-endian) pixel data for one LCD blit / clear.
// File-static (BSS), not a CKernel member: CKernel is a local
// in main() on the 128 KB kernel stack, and at the stage 21
// ST7796 band size this buffer alone is ~100 KB (stage 25).
static u8 s_LcdTxBuf[LCD_TXBUF_PIXELS * 2];

CKernel::CKernel (void)
:	m_FrameBuffer (640, 480, 32),
	m_Timer (&m_Interrupt),
	m_Logger (m_Options.GetLogLevel (), &m_Timer),
	m_I2C (1, FALSE),		// I2C1, 100 kHz standard mode
	m_USBHCI (&m_Interrupt, &m_Timer, TRUE),	// TRUE: plug-and-play
	m_SPI (LCD_SPI_HZ, 0, 0, 0),	// SPI0, mode 0 (both LCDs)
	m_LcdDC (25, GPIOModeOutput),	// LCD D/C#
	m_GroveFuncSw (4, GPIOModeOutput),	// Grove UART/I2C switch
	m_ExtLcdDC (23, GPIOModeOutput),	// external LCD D/C#
	m_ExtLcdRST (22, GPIOModeOutput),	// external LCD RESET#
	m_ExtLcdBL (26, GPIOModeOutput),	// external LCD backlight
	m_ExtIoCS1 (7, GPIOModeAlternateFunction0), // SPI0 CS1 / EXT port 16
	m_AmpEnable (24, GPIOModeOutput),	// speaker amp enable (stage 8)
	m_bSpiReady (FALSE),
	m_bLcdReady (FALSE),
	m_bExtLcdReady (FALSE),
	m_nExtLcdKind (0),
	m_nDisplayTarget (0),
	m_bExtIoClaimed (FALSE),
	m_bExtIoOutput {FALSE, FALSE, FALSE, FALSE},
	m_bExtIoValue {FALSE, FALSE, FALSE, FALSE},
	m_bExtLcdDirty (FALSE),
	m_bLcdBacklightOn (TRUE),
	m_nBacklightCheck (0),
	m_EMMC (&m_Interrupt, &m_Timer, &m_ActLED),
	m_bEmmcReady (FALSE),
	m_bSdMounted (FALSE),
	m_pKeyboard (0),
	m_bRebootRequest (FALSE),
	m_ucReportModifiers (0),
	m_bReportPending (FALSE),
	m_nNextTick (0),
	m_bTickStarted (FALSE),
	m_nLastLEDStatus (-1),
	m_bKbdReady (FALSE),
	m_nLastKbdPoll (0),
	m_pSound (0),
	m_bSoundReady (FALSE)
{
	s_pThis = this;
	s_pBridgeKernel = this;

	m_ActLED.Blink (5);	// show we are alive
}

CKernel::~CKernel (void)
{
	s_pThis = 0;
}

boolean CKernel::Initialize (void)
{
	boolean bOK = TRUE;

	if (bOK)
	{
		bOK = m_Serial.Initialize (115200);
	}

	if (bOK)
	{
		// Log goes to the serial port only, so the HDMI display
		// belongs entirely to the BASIC side.
		bOK = m_Logger.Initialize (&m_Serial);
	}

	if (bOK)
	{
		bOK = m_Interrupt.Initialize ();
	}

	if (bOK)
	{
		bOK = m_Timer.Initialize ();
	}

	if (bOK)
	{
		bOK = m_FrameBuffer.Initialize ();
	}

	if (bOK)
	{
		// Failure here must not block BASIC: WriteM5IOE1Ready()
		// checks the result of each transfer and gives up.
		m_I2C.Initialize ();
	}

	{
		// Same for the LCD SPI: remember the result, BASIC
		// (HDMI) runs either way. LcdInit() checks the flag.
		m_LcdDC.Write (LOW);
		m_bSpiReady = m_SPI.Initialize ();
		if (!m_bSpiReady)
		{
			m_Logger.Write (FromKernel, LogWarning,
					"SPI0 initialize failed, LCD disabled");
		}
	}

	if (bOK)
	{
		bOK = m_USBHCI.Initialize ();
	}

	{
		// microSD (stage 4): re-initializing the boot card
		// through the EMMC driver must not block BASIC either.
		// The FAT partition is mounted lazily on the first
		// storage access (SdEnsureMounted()).
		m_bEmmcReady = m_EMMC.Initialize ();
		if (!m_bEmmcReady)
		{
			m_Logger.Write (FromKernel, LogWarning,
					"EMMC initialize failed, microSD storage disabled");
		}
	}

	return bOK;
}

void CKernel::WriteM5IOE1Ready (void)
{
	unsigned char ucBuffer[2] = { M5IOE1_REG_READY, 0x01 };

	int nResult = m_I2C.Write (M5IOE1_ADDRESS, ucBuffer, 2);
	if (nResult == 2)
	{
		m_Logger.Write (FromKernel, LogNotice,
				"M5IOE1 READY=1 written (KEY_LED sequence stop requested)");
	}
	else
	{
		// Not fatal: the LED sequence keeps running, BASIC is
		// unaffected. Possible causes: I2C1 not routed as
		// expected on this board revision.
		m_Logger.Write (FromKernel, LogWarning,
				"M5IOE1 READY write failed (%d), continuing without it",
				nResult);
	}
}

// ----------------------------------------------------------------
// M5IOE1 register helpers
// ----------------------------------------------------------------

boolean CKernel::M5IOE1WriteReg (u8 ucReg, u8 ucValue)
{
	unsigned char ucBuffer[2] = { ucReg, ucValue };

	return m_I2C.Write (M5IOE1_ADDRESS, ucBuffer, 2) == 2;
}

boolean CKernel::M5IOE1ReadReg (u8 ucReg, u8 *pValue)
{
	// Register read per protocol section 2.2: write the register
	// address, then read with a repeated start.
	return m_I2C.WriteReadRepeatedStart (M5IOE1_ADDRESS,
					     &ucReg, 1, pValue, 1) == 1;
}

boolean CKernel::M5IOE1UpdateReg (u8 ucReg, u8 ucMask, u8 ucValue)
{
	u8 ucCurrent;
	if (!M5IOE1ReadReg (ucReg, &ucCurrent))
	{
		return FALSE;
	}

	return M5IOE1WriteReg (ucReg,
			       (ucCurrent & ~ucMask) | (ucValue & ucMask));
}

// ----------------------------------------------------------------
// Battery fuel gauge (stage 18)
//
// One bounded read of the BQ27220, done lazily on the first
// call and cached for the rest of the boot (the only consumer
// is the startup title). Each attempt is two short I2C
// transactions; a NACK or implausible values simply leave the
// result at -1, so a missing battery or gauge can neither
// delay nor block BASIC startup.
// ----------------------------------------------------------------

int CKernel::BatteryPercent (void)
{
	static int s_nCached = -2;	// -2 = not read yet
	if (s_nCached != -2)
	{
		return s_nCached;
	}
	s_nCached = -1;

	for (int nAttempt = 0; nAttempt < 2; nAttempt++)
	{
		u8 ucReg = BQ27220_REG_VOLTAGE;
		u8 ucData[2];
		if (m_I2C.WriteReadRepeatedStart (BQ27220_ADDRESS,
						  &ucReg, 1,
						  ucData, 2) != 2)
		{
			continue;
		}
		unsigned nVoltageMV = ucData[0] | (ucData[1] << 8);

		ucReg = BQ27220_REG_SOC;
		if (m_I2C.WriteReadRepeatedStart (BQ27220_ADDRESS,
						  &ucReg, 1,
						  ucData, 2) != 2)
		{
			continue;
		}
		unsigned nSOC = ucData[0] | (ucData[1] << 8);

		m_Logger.Write (FromKernel, LogNotice,
				"BQ27220: voltage %u mV, SoC %u %%",
				nVoltageMV, nSOC);

		// Plausibility gate: a single Li-ion cell answers
		// roughly 2.5..5.0 V and the gauge reports
		// 0..100 %. Anything else means "no usable
		// battery reading" (e.g. gauge present but no
		// cell), and the title stays without a suffix.
		if (nVoltageMV >= 2500 && nVoltageMV <= 5000
		    && nSOC <= 100)
		{
			s_nCached = (int) nSOC;
		}
		break;
	}

	if (s_nCached < 0)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"BQ27220 not readable; title without percentage");
	}

	return s_nCached;
}

// ----------------------------------------------------------------
// Grove connector (stage 5)
//
// The connector's two signal pins are shared: GPIO4
// (GROVE_FUNC_SW) routes either the PL011 UART0 (GPIO14 TX /
// GPIO15 RX, LOW, the power-on default) or I2C1 (GPIO2 SDA /
// GPIO3 SCL, HIGH) to them; the two are exclusive. The BASIC
// side flips the switch automatically depending on the command
// being executed (see grove.h on the BASIC side), so this layer
// only provides the raw switch, the 5 V enable and bus access.
//
// The UART is Circle's CSerialDevice: it already runs the
// PL011 on GPIO14/15 at 115200 for the kernel log, and its
// polling Read()/Write(u8) (no interrupt system is registered)
// are exactly what the BASIC side needs. One consequence,
// unchanged since stage 1: kernel log lines also leave through
// the Grove TX pin while the connector is in UART mode.
// ----------------------------------------------------------------

void CKernel::GroveInit (void)
{
	// Default to UART routing (also the power-on state, but
	// drive it explicitly so the mode is known).
	m_GroveFuncSw.Write (LOW);

	// Enable the Grove 5 V output (PYG4_GROVE_EN): preset the
	// level high, then switch to push-pull output, so the pin
	// never glitches low. A failure is logged only; BASIC runs
	// either way (the connector then simply stays unpowered).
	boolean bOK = M5IOE1UpdateReg (M5IOE1_REG_GPIO_O_L,
				       M5IOE1_PYG4_MASK, M5IOE1_PYG4_MASK);
	bOK &= M5IOE1UpdateReg (M5IOE1_REG_GPIO_DRV_L,
				M5IOE1_PYG4_MASK, 0);
	bOK &= M5IOE1UpdateReg (M5IOE1_REG_GPIO_M_L,
				M5IOE1_PYG4_MASK, M5IOE1_PYG4_MASK);
	if (bOK)
	{
		m_Logger.Write (FromKernel, LogNotice,
				"Grove 5V output enabled (PYG4_GROVE_EN)");
	}
	else
	{
		m_Logger.Write (FromKernel, LogWarning,
				"Grove 5V enable via M5IOE1 failed");
	}
}

void CKernel::GroveSetMode (boolean bI2C)
{
	m_GroveFuncSw.Write (bI2C ? HIGH : LOW);
}

void CKernel::I2cSetClock (unsigned nHz)
{
	m_I2C.SetClock (nHz);
}

int CKernel::I2cWrite (u8 ucAddress, const u8 *pBuffer, unsigned nCount)
{
	return m_I2C.Write (ucAddress, pBuffer, nCount);
}

int CKernel::I2cRead (u8 ucAddress, u8 *pBuffer, unsigned nCount)
{
	return m_I2C.Read (ucAddress, pBuffer, nCount);
}

int CKernel::I2cWriteRead (u8 ucAddress, const u8 *pWriteBuffer,
			   unsigned nWriteCount, u8 *pReadBuffer,
			   unsigned nReadCount)
{
	return m_I2C.WriteReadRepeatedStart (ucAddress, pWriteBuffer,
					     nWriteCount, pReadBuffer,
					     nReadCount);
}

void CKernel::GroveUartSetBaud (unsigned nBaudRate)
{
	// CSerialDevice has no baud-rate setter in this Circle
	// version; re-running Initialize() reprograms the PL011.
	// The kernel logger shares the device, so its output
	// changes baud rate together with the BASIC UART.
	if (m_Serial.Initialize ((int) nBaudRate))
	{
		m_Logger.Write (FromKernel, LogNotice,
				"UART baud rate set to %u", nBaudRate);
	}
	else
	{
		m_Logger.Write (FromKernel, LogWarning,
				"UART baud rate change to %u failed", nBaudRate);
	}
}

int CKernel::GroveUartRead (void)
{
	u8 ucChar;
	if (m_Serial.Read (&ucChar, 1) == 1)
	{
		return ucChar;
	}

	return -1;
}

void CKernel::GroveUartWrite (u8 ucChar)
{
	// The raw single-byte Write() is private in this Circle
	// version, and the public buffer Write() appends a CR
	// after every NL (ONLCR, on by default) - wrong for BASIC
	// UART data, whose line-ending handling is the core's own
	// business. Clear the option just for this byte and put
	// it back; everything here runs cooperatively at task
	// level, so the logger never writes in between.
	unsigned nOptions = m_Serial.GetOptions ();
	m_Serial.SetOptions (0);
	m_Serial.Write (&ucChar, 1);
	m_Serial.SetOptions (nOptions);
}

// ----------------------------------------------------------------
// Sound (stage 8, sound stage 1 of 4)
//
// Path: CM0 I2S (GPIO18-21) -> ES8389 codec (I2C1, 0x10) ->
// AW8737A speaker amp (EN = GPIO24) -> 1 W mono speaker (the
// codec's analog output also feeds the 3.5 mm jack; HP_DET on
// GPIO17 is not handled yet). The SoC is the I2S clock master
// and the codec the slave, as in M5Stack's overlay; the codec
// MCLK is the board's fixed 12.288 MHz oscillator
// (256 x 48 kHz), not a GPIO output.
//
// The codec register sequence mirrors the Linux mainline
// driver (sound/soc/codecs/es8389.c, Everest's own): its
// es8389_init() table, then set_dai_fmt (I2S, slave) +
// hw_params, then the BIAS_ON power-up sequence, DAC
// routing/volume, and the DAC unmute last.
//
// Source note: the register values below were transcribed
// from the ES8389 codec driver in the Linux kernel
// (sound/soc/codecs/es8389.c and es8389.h), which is
// licensed under GPL-2.0. Only the hardware register
// programming sequence (register addresses and values) is
// carried over; no driver code is copied. The board's chip
// is driven as everest,es8390 by M5Stack's overlay, so the
// CHIP_ID (0xFD/0xFE) is read and logged first; an unexpected
// value does not stop the sequence, it is evidence for the
// hardware test report.
//
// Stage 10 correction (the stage 8/9 build was totally
// silent on hardware, speaker and headphones alike, with
// only the amp power-up pop audible at SoundInit time):
// stage 8 assumed the codec's system clock comes from a
// 12.288 MHz oscillator on the MCLK pin and used the
// coeff_div row for fs=256. M5Stack's production driver
// (es8389_m5stack.c, the same Everest code) tells a
// different story: the v5 overlay sets no everest,mclk-src
// property, so the driver's mclk_src defaults to
// ES8389_MCLK_SOURCE (1<<6) - which equals ES8389_SCLK_PIN
// (1<<6) - so its hw_params() ALWAYS takes the "clock from
// the SCLK pin" branch: it sets MASTER_CLK (0x02) bit 6
// (the internal MCLK source selector; esp_codec_dev uses
// the same bit for use_mclk=false) and picks the coeff_div
// row for sysclk = BCLK. In other words the production
// codec runs its clock chain from the I2S bit clock, not
// from an MCLK pin oscillator. Circle's I2S always uses
// 32-bit slots, so BCLK here is 2 x 32 x 48000 = 3.072 MHz
// and the matching row is {64, 3072000, 48000}. Stage 10
// applies exactly that, and also mirrors the production
// flow more closely: init is followed by the BIAS_STANDBY
// state the production probe ends in, the I2S clocks run
// before the BIAS_ON power-up, and the unmute path checks
// CSM_STATE1 (0xF1, 13 = ON) like es8389_mute() does.
// ----------------------------------------------------------------

#define ES8389_ADDRESS		0x10
#define SOUND_SAMPLE_RATE	48000
#define SOUND_CHUNK_WORDS	960	// 480 stereo frames = 10 ms per DMA chunk
#define SOUND_QUEUE_MSECS	60
#define ES8389_DAC_VOLUME	0xB3	// DAC playback volume, -6 dB (0xBF = 0 dB)

// Speaker amp enable polarity: active high, confirmed
// against the production configuration in stage 10: the v5
// overlay declares enable-gpios = <&gpio 24 0> (flag 0 =
// GPIO_ACTIVE_HIGH) for the simple-audio-amplifier, whose
// driver switches the amp with logical gpiod values, and
// the stage 8/9 hardware test heard the amp's power-up pop
// at exactly the SoundInit amp-enable moment. (The older
// es8389_m5stack overlay's flag 1 description was the odd
// one out.) The constant stays so the polarity remains a
// one-line change if hardware ever disagrees.
#define AMP_ENABLE_ACTIVE_HIGH	1

// One codec register operation: a plain write, or a
// read-modify-write when bUpdate is set (mask selects the
// bits the value replaces).
struct TEs8389Op
{
	u8 ucReg;
	u8 ucMask;
	u8 ucValue;
	boolean bUpdate;
};

#define ES8389_W(reg, val)		{ reg, 0xFF, val, FALSE }
#define ES8389_U(reg, mask, val)	{ reg, mask, val, TRUE }

// es8389_init() from the mainline driver, in order. Ends with
// both the ADC and the DAC muted; the DAC is unmuted in
// SoundInit() once the I2S stream runs.
static const TEs8389Op Es8389InitOps[] =
{
	ES8389_W (0xF3, 0x00),	// ISO_CTL
	ES8389_W (0x00, 0x7E),	// RESET
	ES8389_W (0xF3, 0x38),	// ISO_CTL
	ES8389_W (0x24, 0x64),	// ADC_HPF1
	ES8389_W (0x25, 0x04),	// ADC_HPF2
	ES8389_W (0x45, 0x03),	// DAC_INV
	ES8389_W (0x60, 0x2A),	// VMID
	ES8389_W (0x61, 0xC9),	// ANA_CTL1
	ES8389_W (0x62, 0x4F),	// ANA_VSEL
	ES8389_W (0x63, 0x06),	// ANA_CTL2
	ES8389_W (0x6B, 0x00),	// LOW_POWER1
	ES8389_W (0x6D, 0x16),	// DMIC_EN
	ES8389_W (0x6E, 0xAA),	// PGA_SW
	ES8389_W (0x6F, 0x66),	// MOD_SW1
	ES8389_W (0x70, 0x99),	// MOD_SW2
	ES8389_W (0x23, 0x00),	// ADC_MODE (TDM off)
	ES8389_U (0x6D, 0xC0, 0x00),	// DMIC_EN: analog mic
	ES8389_U (0x23, 0x03, 0x00),	// ADC_MODE
	ES8389_U (0x72, 0x70, 0x10),	// MIC1_GAIN: default input
	ES8389_U (0x73, 0x70, 0x10),	// MIC2_GAIN: default input
	ES8389_W (0x10, 0xC4),	// CSM_JUMP
	ES8389_W (0x01, 0x08),	// MASTER_MODE (bit0 = 0: slave)
	ES8389_W (0xF1, 0x00),	// CSM_STATE1
	ES8389_W (0x12, 0x01),	// SYSTEM12
	ES8389_W (0x13, 0x01),	// SYSTEM13
	ES8389_W (0x14, 0x01),	// SYSTEM14
	ES8389_W (0x15, 0x01),	// SYSTEM15
	ES8389_W (0x16, 0x35),	// SYSTEM16
	ES8389_W (0x17, 0x09),	// SYSTEM17
	ES8389_W (0x18, 0x91),	// SYSTEM18
	ES8389_W (0x19, 0x28),	// SYSTEM19
	ES8389_W (0x1A, 0x01),	// SYSTEM1A
	ES8389_W (0x1B, 0x01),	// SYSTEM1B
	ES8389_W (0x1C, 0x11),	// SYSTEM1C
	ES8389_W (0xF0, 0x13),	// CHIP_MISC
	ES8389_W (0x02, 0x00),	// MASTER_CLK
	ES8389_W (0x04, 0x00),	// CLK_DIV1
	ES8389_W (0x05, 0x10),	// CLK_MUL
	ES8389_W (0x06, 0x00),	// CLK_MUX1
	ES8389_W (0x07, 0xC0),	// CLK_MUX2
	ES8389_W (0x08, 0x00),	// CLK_CTL1
	ES8389_W (0x09, 0xC0),	// CLK_CTL2
	ES8389_W (0x0A, 0x80),	// CLK_CTL3
	ES8389_W (0x0B, 0x04),	// SCLK_DIV
	ES8389_W (0x0C, 0x01),	// LRCK_DIV1
	ES8389_W (0x0D, 0x00),	// LRCK_DIV2
	ES8389_W (0x0F, 0x00),	// OSC_CLK
	ES8389_W (0x21, 0x1F),	// ADC_OSR
	ES8389_W (0x22, 0x7F),	// ADC_DSP
	ES8389_W (0x2F, 0xC0),	// ADC_MUTE
	ES8389_W (0x30, 0xF4),	// SYSTEM30
	ES8389_W (0x41, 0x7F),	// DAC_DSM_OSR
	ES8389_W (0x42, 0x7F),	// DAC_DSP_OSR
	ES8389_W (0x43, 0x10),	// DAC_MISC
	ES8389_W (0x49, 0x0F),	// DAC_RAMP
	ES8389_W (0x4C, 0xC0),	// SYSTEM4C
	ES8389_W (0x00, 0x00),	// RESET
	ES8389_W (0x03, 0xC1),	// CLK_OFF1
	ES8389_W (0x00, 0x01),	// RESET
	ES8389_W (0x4D, 0x02),	// DAC_RESET
	ES8389_U (0x20, 0x03, 0x03),	// ADC_FORMAT_MUTE: mute ADC
	ES8389_U (0x40, 0x03, 0x03),	// DAC_FORMAT_MUTE: mute DAC
};

// set_dai_fmt() (I2S format; slave mode needs no register
// change beyond MASTER_MODE = 0x08 above) and the
// hw_params() writes for S16_LE at 48 kHz. Stage 10: the
// first op is the production driver's clock-source step
// (MASTER_CLK bit 6: take the codec's internal MCLK from
// the SCLK/BCLK pin), and the coeff_div row is the one for
// sysclk = BCLK = 3.072 MHz (Circle's 32-bit slots at
// 48 kHz), {64, 3072000, 48000} in the driver's table.
// Stage 8's fs=256 row (MCLK pin, 12.288 MHz) is what made
// the stage 8/9 build silent; see the section comment.
static const TEs8389Op Es8389FormatOps[] =
{
	ES8389_U (0x02, 0x40, 0x40),	// MASTER_CLK: MCLK source = SCLK pin
	ES8389_U (0x20, 0xE0, 0x60),	// ADC data length: S16_LE
	ES8389_U (0x40, 0xE0, 0x60),	// DAC data length: S16_LE
	ES8389_U (0x20, 0x1C, 0x00),	// ADC format: I2S
	ES8389_U (0x40, 0x1C, 0x00),	// DAC format: I2S
	ES8389_W (0x04, 0x00),	// CLK_DIV1
	ES8389_W (0x05, 0x51),	// CLK_MUL
	ES8389_W (0x06, 0x04),	// CLK_MUX1
	ES8389_W (0x07, 0xC0),	// CLK_MUX2
	ES8389_W (0x08, 0x10),	// CLK_CTL1
	ES8389_W (0x09, 0xC1),	// CLK_CTL2
	ES8389_W (0x0A, 0x80),	// CLK_CTL3
	ES8389_U (0x0F, 0xC0, 0x00),	// OSC_CLK
	ES8389_W (0x11, 0x00),	// CLK_DIV2
	ES8389_W (0x21, 0x1F),	// ADC_OSR
	ES8389_W (0x22, 0x7F),	// ADC_DSP
	ES8389_W (0x26, 0xBF),	// OSR_VOL
	ES8389_U (0x30, 0xC0, 0xC0),	// SYSTEM30
	ES8389_W (0x41, 0x7F),	// DAC_DSM_OSR
	ES8389_W (0x42, 0x7F),	// DAC_DSP_OSR
	ES8389_U (0x43, 0x81, 0x00),	// DAC_MISC
	ES8389_U (0xF0, 0x72, 0x12),	// CHIP_MISC
	ES8389_W (0xF1, 0x00),	// CSM_STATE1
	ES8389_W (0x16, 0x35),	// SYSTEM16
	ES8389_W (0x18, 0x91),	// SYSTEM18
	ES8389_W (0x19, 0x28),	// SYSTEM19
};

// set_bias_level(BIAS_STANDBY) from the production driver:
// its probe() ends in this state after es8389_init(), and
// playback later leaves it via BIAS_ON. Split at the
// driver's 70 ms delay, like the BIAS_ON tables below.
// Stage 8 skipped this state entirely; stage 10 mirrors
// the production flow.
static const TEs8389Op Es8389StandbyOps1[] =
{
	ES8389_U (0x24, 0x0F, 0x04),	// ADC_HPF1
	ES8389_U (0x25, 0x0F, 0x04),	// ADC_HPF2
	ES8389_W (0x10, 0xD4),	// CSM_JUMP
};

static const TEs8389Op Es8389StandbyOps2[] =
{
	ES8389_W (0x61, 0x59),	// ANA_CTL1
	ES8389_W (0x64, 0x00),	// ADC_EN
	ES8389_W (0x03, 0x00),	// CLK_OFF1
	ES8389_W (0x00, 0x3E),	// RESET
	ES8389_U (0x45, 0x80, 0x80),	// DAC_INV: soft ramp pulse, part 1
};

static const TEs8389Op Es8389StandbyOps3[] =
{
	ES8389_U (0x45, 0x80, 0x00),	// DAC_INV: soft ramp pulse, part 2
};

// set_bias_level(BIAS_ON) from the mainline driver, split at
// its 70 ms settle delay: part 1, delay, part 2 (DAC_RESET).
static const TEs8389Op Es8389BiasOnOps1[] =
{
	ES8389_U (0x69, 0x20, 0x20),	// HPSW
	ES8389_W (0x61, 0xD9),	// ANA_CTL1
	ES8389_W (0x64, 0x8F),	// ADC_EN
	ES8389_W (0x10, 0xE4),	// CSM_JUMP
	ES8389_W (0x00, 0x01),	// RESET
	ES8389_W (0x03, 0xC3),	// CLK_OFF1
	ES8389_U (0x24, 0x0F, 0x0A),	// ADC_HPF1
	ES8389_U (0x25, 0x0F, 0x0A),	// ADC_HPF2
};

static const TEs8389Op Es8389BiasOnOps2[] =
{
	ES8389_W (0x4D, 0x00),	// DAC_RESET
};

static boolean Es8389WriteReg (CI2CMaster &rI2C, u8 ucReg, u8 ucValue)
{
	u8 ucBuffer[2] = { ucReg, ucValue };

	return rI2C.Write (ES8389_ADDRESS, ucBuffer, 2) == 2;
}

static boolean Es8389ReadReg (CI2CMaster &rI2C, u8 ucReg, u8 *pValue)
{
	return rI2C.WriteReadRepeatedStart (ES8389_ADDRESS,
					    &ucReg, 1, pValue, 1) == 1;
}

static boolean Es8389UpdateReg (CI2CMaster &rI2C, u8 ucReg,
				u8 ucMask, u8 ucValue)
{
	u8 ucCurrent;
	if (!Es8389ReadReg (rI2C, ucReg, &ucCurrent))
	{
		return FALSE;
	}

	return Es8389WriteReg (rI2C, ucReg,
			       (ucCurrent & ~ucMask) | (ucValue & ucMask));
}

// Applies one op table; returns the number of failed transfers.
static unsigned Es8389ApplyOps (CI2CMaster &rI2C,
				const TEs8389Op *pOps, unsigned nOps)
{
	unsigned nFailures = 0;

	for (unsigned i = 0; i < nOps; i++)
	{
		boolean bOK = pOps[i].bUpdate
			? Es8389UpdateReg (rI2C, pOps[i].ucReg,
					   pOps[i].ucMask, pOps[i].ucValue)
			: Es8389WriteReg (rI2C, pOps[i].ucReg,
					  pOps[i].ucValue);
		if (!bOK)
		{
			nFailures++;
		}
	}

	return nFailures;
}

// ----------------------------------------------------------------
// Stage 32: microphone capture for the chibi LISTEN command.
//
// The PCM controller is switched to TXRX so the same I2S stream
// feeds the DMA RX buffers; CI2SSoundBaseDevice calls PutChunk()
// per completed RX chunk (DMA callback context - keep it light).
// The codec's ADC analog path is powered already by
// Es8389BiasOnOps1 (ADC_EN = 0x8F) and its digital output is
// muted (0x20 bits 0-1); plat_mic_start() unmutes it, and
// plat_mic_stop() mutes again.
//
// The SoC stream runs 48 kHz stereo; the ASR wants 16 kHz mono.
// Each chunk word carries two 16-bit slots (left | right); the
// left slot feeds a 3-sample moving-average decimator into the
// mic ring (drop-on-full, single producer, so a plain head/tail
// ring is safe with the consumer in task context).
//
// NOTE (bring-up, needs one live check on the hardware): the RX
// slot bit packing is assumed to mirror the TX path (16-bit
// signed, little-endian, left slot low). If a LISTEN recording
// comes out as noise, try the high half here (pBuffer[i] >> 16)
// - the playback side is verified, the capture side is new.
#define MIC_RING_SAMPLES	(16000 * 75)	// 75 s @ 16 kHz
static short s_MicRing[MIC_RING_SAMPLES];
static volatile unsigned s_MicHead;	// 16 kHz write index (PutChunk)
static volatile unsigned s_MicTail;	// 16 kHz read index (LISTEN)
static unsigned s_MicPhase;		// 48 -> 16 kHz decimator phase
static unsigned s_MicAcc;
static volatile int s_MicActive;

// Circle builds with -fno-rtti, so the sound library's vtable
// references a typeinfo symbol that is never emitted. Nothing in
// this kernel dynamic_casts through the device hierarchy, so a
// null (si_class_type_info shaped) definition satisfies the
// reference. Defined at asm level because the compiler keeps an
// implicit pseudo declaration of the symbol for the subclass's
// vtable, and a C-level definition conflicts with it.
asm(".pushsection .rodata\n"
    ".balign 8\n"
    ".globl _ZTI19CI2SSoundBaseDevice\n"
    "_ZTI19CI2SSoundBaseDevice:\n"
    ".xword 0\n"
    ".xword 0\n"
    ".xword 0\n"
    ".popsection\n");

class CPZSoundDevice : public CI2SSoundBaseDevice
{
public:
	CPZSoundDevice (CInterruptSystem *pInterrupt, unsigned nSampleRate,
			unsigned nChunkSize)
	: CI2SSoundBaseDevice (pInterrupt, nSampleRate, nChunkSize, FALSE,
			       0, 0, DeviceModeTXRX, 2)
	{
	}

protected:
	// consume received sound samples (DMA callback context)
	void PutChunk (const u32 *pBuffer, unsigned nChunkSize) override
	{
		if (!s_MicActive)
		{
			return;
		}

		for (unsigned i = 0; i < nChunkSize; i++)
		{
			int s = (short) (pBuffer[i] & 0xFFFF);
			s_MicAcc += s;
			if (++s_MicPhase == 3)
			{
				short v = (short) (s_MicAcc / 3);
				s_MicAcc = 0;
				s_MicPhase = 0;
				unsigned next = s_MicHead + 1;
				if (next != s_MicTail)
				{
					s_MicRing[s_MicHead & (MIC_RING_SAMPLES-1)] = v;
					s_MicHead = next;
				}
			}
		}
	}
};

void CKernel::SoundInit (void)
{
	// Amp off first, at the inactive level for the configured
	// polarity, so nothing can pop while the codec comes up.
	m_AmpEnable.Write (AMP_ENABLE_ACTIVE_HIGH ? LOW : HIGH);

	// CHIP_ID first (logged only, never gated on: the
	// board's chip is an es8390-family part per M5Stack's
	// overlay, driven by the same production driver as
	// the es8389; the stage 10 hardware readback showed
	// 0x83 0x89).
	u8 ucChipId0 = 0, ucChipId1 = 0;
	boolean bIdOK = Es8389ReadReg (m_I2C, 0xFD, &ucChipId0);
	bIdOK &= Es8389ReadReg (m_I2C, 0xFE, &ucChipId1);
	if (bIdOK)
	{
		m_Logger.Write (FromKernel, LogNotice,
				"ES8389 CHIP_ID = 0x%02X 0x%02X",
				ucChipId0, ucChipId1);
	}
	else
	{
		m_Logger.Write (FromKernel, LogWarning,
				"ES8389 CHIP_ID read failed (codec not responding?)");
	}

	// Production flow (es8389_m5stack.c): probe() runs
	// es8389_init() and ends in BIAS_STANDBY; a playback
	// stream then applies hw_params (format + clock) and
	// moves to BIAS_ON. Stage 10 follows the same states.
	unsigned nFailures = 0;
	nFailures += Es8389ApplyOps (m_I2C, Es8389InitOps,
		sizeof (Es8389InitOps) / sizeof (Es8389InitOps[0]));
	nFailures += Es8389ApplyOps (m_I2C, Es8389StandbyOps1,
		sizeof (Es8389StandbyOps1) / sizeof (Es8389StandbyOps1[0]));
	CTimer::SimpleMsDelay (70);	// standby settle, as in the driver
	nFailures += Es8389ApplyOps (m_I2C, Es8389StandbyOps2,
		sizeof (Es8389StandbyOps2) / sizeof (Es8389StandbyOps2[0]));
	CTimer::SimpleMsDelay (8);	// DAC_INV ramp pulse width
	nFailures += Es8389ApplyOps (m_I2C, Es8389StandbyOps3,
		sizeof (Es8389StandbyOps3) / sizeof (Es8389StandbyOps3[0]));
	nFailures += Es8389ApplyOps (m_I2C, Es8389FormatOps,
		sizeof (Es8389FormatOps) / sizeof (Es8389FormatOps[0]));

	// I2S stream, started before the codec power-up so the
	// bit/frame clocks already run while the codec's state
	// machine advances (as in a live ASoC stream). No I2C
	// controller is handed to the device (pI2CMaster = 0):
	// the codec setup here is our own. Stage 32: TXRX so the
	// DMA RX side feeds the chibi LISTEN capture ring (the
	// capture is muted at the codec until plat_mic_start()).
	m_pSound = new CPZSoundDevice (&m_Interrupt,
				       SOUND_SAMPLE_RATE,
				       SOUND_CHUNK_WORDS);
	if (!m_pSound->AllocateQueue (SOUND_QUEUE_MSECS))
	{
		m_Logger.Write (FromKernel, LogWarning,
				"Sound queue allocation failed, sound disabled");
		delete m_pSound;
		m_pSound = 0;
		return;
	}
	m_pSound->SetWriteFormat (SoundFormatSigned16, 2);
	if (!m_pSound->Start ())
	{
		m_Logger.Write (FromKernel, LogWarning,
				"I2S start failed, sound disabled");
		return;
	}
	m_bSoundReady = TRUE;
	m_Logger.Write (FromKernel, LogNotice,
			"I2S playback started (48000 Hz, SoC clock master)");

	// BIAS_ON power-up (production set_bias_level), now
	// with the I2S clocks running.
	nFailures += Es8389ApplyOps (m_I2C, Es8389BiasOnOps1,
		sizeof (Es8389BiasOnOps1) / sizeof (Es8389BiasOnOps1[0]));
	CTimer::SimpleMsDelay (70);	// bias settle, as in the driver
	nFailures += Es8389ApplyOps (m_I2C, Es8389BiasOnOps2,
		sizeof (Es8389BiasOnOps2) / sizeof (Es8389BiasOnOps2[0]));

	// Playback routing: DAC_MIX 0x00 selects "Normal" on both
	// output muxes with all crossfeed/ADC mix switches off;
	// the straight DAC -> mixer -> mux path has no switches.
	if (!Es8389WriteReg (m_I2C, 0x44, 0x00))
	{
		nFailures++;
	}
	if (!Es8389WriteReg (m_I2C, 0x46, ES8389_DAC_VOLUME))
	{
		nFailures++;
	}
	if (!Es8389WriteReg (m_I2C, 0x47, ES8389_DAC_VOLUME))
	{
		nFailures++;
	}

	// The production unmute path (es8389_mute) checks the
	// codec state machine first: if CSM_STATE1 is not ON
	// (13), it re-runs the power-up subset before unmuting.
	// Mirror that. (On the real board the state reads 4,
	// an unnamed intermediate state, and playback works;
	// the production driver proceeds the same way - see
	// STAGE1_NOTES section 40.)
	int nCsmState = -1;
	u8 ucState;
	if (Es8389ReadReg (m_I2C, 0xF1, &ucState))
	{
		nCsmState = ucState;
	}
	if (nCsmState != 13)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"ES8389 CSM_STATE1 = %d (expected 13), re-running power-up",
				nCsmState);
		Es8389UpdateReg (m_I2C, 0x69, 0x20, 0x20);	// HPSW
		Es8389WriteReg (m_I2C, 0x61, 0xD9);		// ANA_CTL1
		Es8389WriteReg (m_I2C, 0x64, 0x8F);		// ADC_EN
		Es8389WriteReg (m_I2C, 0x10, 0xE4);		// CSM_JUMP
		Es8389WriteReg (m_I2C, 0x00, 0x01);		// RESET
		Es8389WriteReg (m_I2C, 0x03, 0xC3);		// CLK_OFF1
		CTimer::SimpleMsDelay (70);
		Es8389WriteReg (m_I2C, 0x4D, 0x00);		// DAC_RESET
	}

	// Unmute the DAC.
	Es8389UpdateReg (m_I2C, 0x40, 0x03, 0x00);

	if (nFailures == 0)
	{
		m_Logger.Write (FromKernel, LogNotice,
				"ES8389 initialized (48 kHz, I2S slave, clock from BCLK, DAC volume -6 dB)");
	}
	else
	{
		m_Logger.Write (FromKernel, LogWarning,
				"ES8389 init: %u register transfer(s) failed",
				nFailures);
	}

	// Power the amp last, with the clocks running and the
	// DAC unmuted, to keep the power-up pop small. (The
	// stage 8/9 hardware test heard this pop at exactly
	// this moment - the "ja" noise at the title screen -
	// which is how we know the amp side reacts.)
	CTimer::SimpleMsDelay (50);
	m_AmpEnable.Write (AMP_ENABLE_ACTIVE_HIGH ? HIGH : LOW);
	m_Logger.Write (FromKernel, LogNotice,
			"Speaker amp enabled (GPIO24, active %s)",
			AMP_ENABLE_ACTIVE_HIGH ? "high" : "low");
}

// Stage 32: mic capture control. MicStart resets the ring and
// unmutes the codec's ADC digital output; MicStop mutes again so
// the LISTEN recording never leaks into a later PLAY/TALK. The
// analog ADC path is already powered (Es8389BiasOnOps1). Returns
// FALSE when the sound device is not running.
boolean CKernel::MicStart (void)
{
	if (!m_bSoundReady || m_pSound == 0)
	{
		return FALSE;
	}

	// Reset the capture ring (single consumer in task context,
	// producer dormant while s_MicActive == 0).
	s_MicTail = s_MicHead;
	s_MicPhase = 0;
	s_MicAcc = 0;
	s_MicActive = 1;

	// ADC unmute (0x20 bits 0-1; the ADC data path was muted at
	// the end of Es8389InitOps).
	Es8389UpdateReg (m_I2C, 0x20, 0x03, 0x00);

	m_Logger.Write (FromKernel, LogNotice, "mic capture started");
	return TRUE;
}

void CKernel::MicStop (void)
{
	if (s_MicActive)
	{
		s_MicActive = 0;
		Es8389UpdateReg (m_I2C, 0x20, 0x03, 0x03);	// ADC mute
		m_Logger.Write (FromKernel, LogNotice, "mic capture stopped");
	}
}

void CKernel::SoundService (void)
{
	if (!m_bSoundReady || m_pSound == 0)
	{
		return;
	}

	// Top up the queue with freshly synthesized PCM. The
	// synth runs here, at task level; when the queue is full
	// (or BASIC is busy for a while) the DMA side simply
	// plays silence, so an underrun is a pause, never a hang.
	for (int nGuard = 0; nGuard < 32; nGuard++)
	{
		unsigned nFree = m_pSound->GetQueueSizeFrames ()
			       - m_pSound->GetQueueFramesAvail ();
		if (nFree < SOUND_BLOCK_FRAMES)
		{
			break;
		}

		ijb_sound_fill (m_SoundTxBuf, SOUND_BLOCK_FRAMES);

		int nWritten = m_pSound->Write (m_SoundTxBuf,
						SOUND_BLOCK_FRAMES * 4);
		if (nWritten <= 0)
		{
			break;
		}
	}
}

// ----------------------------------------------------------------
// Internal matrix keyboard (TCA8418, stage 3)
// ----------------------------------------------------------------

boolean CKernel::TcaReadReg (u8 ucReg, u8 *pValue)
{
	return m_I2C.WriteReadRepeatedStart (TCA8418_ADDRESS,
					     &ucReg, 1, pValue, 1) == 1;
}

boolean CKernel::TcaWriteReg (u8 ucReg, u8 ucValue)
{
	unsigned char ucBuffer[2] = { ucReg, ucValue };

	return m_I2C.Write (TCA8418_ADDRESS, ucBuffer, 2) == 2;
}

boolean CKernel::TcaInit (void)
{
	// Presence check first (the mainline driver does the same):
	// if the chip does not ACK, the internal keyboard is simply
	// absent and BASIC keeps running on USB keyboard + HDMI/LCD.
	u8 ucDummy;
	if (!TcaReadReg (TCA_REG_KEY_LCK_EC, &ucDummy))
	{
		m_Logger.Write (FromKernel, LogWarning,
				"TCA8418 not responding at 0x34, internal keyboard disabled");
		return FALSE;
	}

	// Matrix geometry: rows 0-4 on KP_GPIO1 (bits 0-4), columns
	// 0-7 on KP_GPIO2, columns 8-9 on KP_GPIO3 (bits 0-1).
	// The mainline driver also copies the same mask into the
	// DEBOUNCE_DIS registers; keep parity with it.
	boolean bOK = TRUE;
	bOK &= TcaWriteReg (TCA_REG_KP_GPIO1, 0x1F);
	bOK &= TcaWriteReg (TCA_REG_KP_GPIO2, 0xFF);
	bOK &= TcaWriteReg (TCA_REG_KP_GPIO3, 0x03);
	bOK &= TcaWriteReg (TCA_REG_DEBOUNCE_DIS1, 0x1F);
	bOK &= TcaWriteReg (TCA_REG_DEBOUNCE_DIS2, 0xFF);
	bOK &= TcaWriteReg (TCA_REG_DEBOUNCE_DIS3, 0x03);
	bOK &= TcaWriteReg (TCA_REG_CFG, TCA_CFG_VALUE);
	bOK &= TcaWriteReg (TCA_REG_INT_STAT, 0xFF);	// clear latched status

	// Drain any events latched before we started.
	for (int i = 0; i < 16; i++)
	{
		u8 ucEvent;
		if (!TcaReadReg (TCA_REG_KEY_EVENT_A, &ucEvent) || ucEvent == 0)
		{
			break;
		}
	}

	if (!bOK)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"TCA8418 init write failed, internal keyboard disabled");
		return FALSE;
	}

	m_bKbdReady = TRUE;
	m_Logger.Write (FromKernel, LogNotice,
			"TCA8418 initialized (5x10 matrix, polling)");

	return TRUE;
}

void CKernel::TcaPoll (void)
{
	if (!m_bKbdReady)
	{
		return;
	}

	unsigned nNow = CTimer::GetClockTicks ();
	if ((int) (nNow - m_nLastKbdPoll) < TCA_POLL_INTERVAL_US)
	{
		return;
	}
	m_nLastKbdPoll = nNow;

	// Read the event FIFO until it reports empty (event byte 0).
	// Byte format (TI datasheet / mainline driver): bit7 = 1 for
	// key down, 0 for key up; bits 6:0 hold the key code
	// row*10 + col + 1.
	boolean bAny = FALSE;
	for (int i = 0; i < 16; i++)
	{
		u8 ucEvent;
		if (!TcaReadReg (TCA_REG_KEY_EVENT_A, &ucEvent) || ucEvent == 0)
		{
			break;
		}
		bAny = TRUE;

		int nCode = ucEvent & 0x7F;
		int nRow = nCode / 10;
		int nCol = nCode % 10;
		if (nCol == 0)
		{
			nRow--;
			nCol = 9;
		}
		else
		{
			nCol--;
		}

		if (nRow >= 0 && nRow < 5)
		{
			ijb_matrix_event (nRow, nCol, (ucEvent & 0x80) ? 1 : 0);
		}
	}

	if (bAny)
	{
		// Clear the latched interrupt status bits, as the
		// mainline driver's IRQ handler does after draining.
		TcaWriteReg (TCA_REG_INT_STAT, 0xFF);
	}
}

void CKernel::MatrixLed (int nLed, int nMode)
{
	static const u8 ucModeReg[3] = { M5IOE1_REG_LED_SHIFT,
					 M5IOE1_REG_LED_FN,
					 M5IOE1_REG_LED_SYM };

	if (nLed < 0 || nLed > 2 || nMode < 0 || nMode > 3)
	{
		return;
	}

	if (nMode != 0)
	{
		// In a KEY_LED_MODE user mode the M5IOE1 firmware
		// drives the LED pin itself.
		M5IOE1WriteReg (ucModeReg[nLed], (u8) nMode);
		return;
	}

	// Off: hand the pin back to GPIO mode and drive it high
	// (the LEDs are active low). All updates are
	// read-modify-write, so unrelated bits (e.g. GPIO_O_H bit3,
	// the LCD reset) are never disturbed.
	M5IOE1WriteReg (ucModeReg[nLed], 0x00);
	if (nLed == 0)	// SHIFT = PYG8: _L registers, bit7
	{
		M5IOE1UpdateReg (M5IOE1_REG_GPIO_DRV_L, 0x80, 0);	// push-pull
		M5IOE1UpdateReg (M5IOE1_REG_GPIO_O_L, 0x80, 0x80);	// high = off
		M5IOE1UpdateReg (M5IOE1_REG_GPIO_M_L, 0x80, 0x80);	// output
	}
	else		// FN = PYG9 (bit0), SYM = PYG11 (bit2), _H registers
	{
		u8 ucMask = (nLed == 1) ? 0x01 : 0x04;
		M5IOE1UpdateReg (M5IOE1_REG_GPIO_DRV_H, ucMask, 0);
		M5IOE1UpdateReg (M5IOE1_REG_GPIO_O_H, ucMask, ucMask);
		M5IOE1UpdateReg (M5IOE1_REG_GPIO_M_H, ucMask, ucMask);
	}
}

// ----------------------------------------------------------------
// microSD storage (stage 4)
//
// SAVE/LOAD files live in the dedicated folder "CPZB" on the
// boot card: slot n -> "SD:/CPZB/CPZBnn.TXT" (8.3 names, no
// clash with the boot files in the root). Up to stage 16 the
// layout was "IJB/IJBnn.TXT"; in stage 17, at the user's
// request, both the folder and the slot file names were
// renamed to CPZB (the KBD config keeps its name, KBD.TXT,
// inside the folder). The old layout is not read anymore;
// renaming the folder IJB -> CPZB and the files
// IJBnn.TXT -> CPZBnn.TXT on a PC carries the programs
// and the KBD config over as they are. The folder is
// created automatically when missing. Files an earlier build
// left behind (IJBnn.BIN, in the folder or in the root) are
// not seen anymore; they are neither read nor moved. The
// file contents are plain program text; the conversion
// between text and the core's list image happens on the
// BASIC side (storage.h), so this layer just moves bytes.
//
// The card is the same one the firmware booted from; the EMMC
// controller is free for Circle once the kernel runs. The
// file system is the ChaN FatFs addon (addon/fatfs), because
// Circle's own CFATFileSystem only supports the root
// directory. Its diskio glue drives the "emmc1" device that
// the SDCard addon's CEMMCDevice registers, and FatFs finds
// the first partition itself. The volume is mounted lazily on
// first use and the mount is retried on later accesses until
// it succeeds, so a storage problem can never block BASIC
// startup.
// ----------------------------------------------------------------

#define SD_DRIVE	"SD:"
#define SD_FOLDER	SD_DRIVE "/CPZB"

// Keyboard layout config (stage 9): CPZB/KBD.TXT holds the
// KBD command's USB-side layout as one text digit ("0" = US,
// "1" = JA). It sits in the SAVE/LOAD folder but is not a
// slot file: the FILES command only ever opens CPZBnn.TXT
// through SdSlotPath(), so it never sees this file.
#define SD_KBD_CONFIG_PATH	SD_FOLDER "/KBD.TXT"

static void SdSlotPath (int nSlot, char *pPath)
{
	// "SD:/CPZB/CPZB00.TXT" .. "SD:/CPZB/CPZB99.TXT"
	static const char Prefix[] = SD_FOLDER "/CPZB";
	unsigned i = 0;
	while (Prefix[i] != '\0')
	{
		pPath[i] = Prefix[i];
		i++;
	}
	pPath[i++] = (char) ('0' + (nSlot / 10) % 10);
	pPath[i++] = (char) ('0' + nSlot % 10);
	pPath[i++] = '.';
	pPath[i++] = 'T';
	pPath[i++] = 'X';
	pPath[i++] = 'T';
	pPath[i] = '\0';
}

boolean CKernel::SdEnsureMounted (void)
{
	if (m_bSdMounted)
	{
		return TRUE;
	}

	if (!m_bEmmcReady)
	{
		return FALSE;
	}

	FRESULT Result = f_mount (&m_FileSystem, SD_DRIVE, 1);
	if (Result != FR_OK)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"microSD mount failed (%d)", (int) Result);
		return FALSE;
	}

	// Create the SAVE/LOAD folder when it is missing. FR_EXIST
	// is the normal case from the second boot on.
	Result = f_mkdir (SD_FOLDER);
	if (Result != FR_OK && Result != FR_EXIST)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"microSD mkdir " SD_FOLDER " failed (%d)",
				(int) Result);
		f_mount (0, SD_DRIVE, 0);
		return FALSE;
	}

	m_bSdMounted = TRUE;
	m_Logger.Write (FromKernel, LogNotice,
			"microSD mounted, SAVE/LOAD folder " SD_FOLDER);
	return TRUE;
}

int CKernel::SdReadSlot (int nSlot, void *pBuffer, unsigned nMaxSize)
{
	if (nSlot < 0 || nSlot > 99 || !SdEnsureMounted ())
	{
		return -1;
	}

	char chPath[24];
	SdSlotPath (nSlot, chPath);

	FIL File;
	FRESULT Result = f_open (&File, chPath, FA_READ | FA_OPEN_EXISTING);
	if (Result != FR_OK)
	{
		if (Result != FR_NO_FILE && Result != FR_NO_PATH)
		{
			m_Logger.Write (FromKernel, LogWarning,
					"microSD open failed (%s, %d)",
					chPath, (int) Result);
		}
		return -1;	// no such file: empty slot
	}

	UINT nRead = 0;
	Result = f_read (&File, pBuffer, nMaxSize, &nRead);
	f_close (&File);

	if (Result != FR_OK)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"microSD read failed (%s, %d)",
				chPath, (int) Result);
		return -1;
	}

	return (int) nRead;
}

boolean CKernel::SdWriteSlot (int nSlot, const void *pBuffer, unsigned nSize)
{
	if (nSlot < 0 || nSlot > 99 || !SdEnsureMounted ())
	{
		return FALSE;
	}

	char chPath[24];
	SdSlotPath (nSlot, chPath);

	FIL File;
	FRESULT Result = f_open (&File, chPath, FA_WRITE | FA_CREATE_ALWAYS);
	if (Result != FR_OK)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"microSD create failed (%s, %d)",
				chPath, (int) Result);
		return FALSE;
	}

	boolean bOK = TRUE;
	const u8 *pData = (const u8 *) pBuffer;
	unsigned nRemaining = nSize;
	while (nRemaining > 0)
	{
		UINT nWritten = 0;
		Result = f_write (&File, pData, nRemaining, &nWritten);
		if (Result != FR_OK || nWritten == 0)
		{
			bOK = FALSE;
			break;
		}
		pData += nWritten;
		nRemaining -= nWritten;
	}

	// Flush so the file survives an immediate power-off
	// after SAVE, then close.
	if (bOK && f_sync (&File) != FR_OK)
	{
		bOK = FALSE;
	}

	if (f_close (&File) != FR_OK)
	{
		bOK = FALSE;
	}

	if (!bOK)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"microSD write failed (%s)", chPath);
	}

	return bOK;
}

// Stage 32 (chibi engine): read a raw binary file from the boot
// card's SAVE/LOAD folder (path given as "SD:/CPZB/<name>" - the
// chibi bridge passes that form). Same semantics as SdReadSlot:
// returns the byte count read, or -1 on a missing file or card
// error. Used for the multi-megabyte model files that must not go
// through the slot API (which maps slot numbers to fixed names).
int CKernel::SdReadFile (const char *pPath, void *pBuffer, unsigned nMaxSize)
{
	if (pPath == 0 || !SdEnsureMounted ())
	{
		return -1;
	}

	FIL File;
	FRESULT Result = f_open (&File, pPath, FA_READ | FA_OPEN_EXISTING);
	if (Result != FR_OK)
	{
		if (Result != FR_NO_FILE && Result != FR_NO_PATH)
		{
			m_Logger.Write (FromKernel, LogWarning,
					"microSD open failed (%s, %d)",
					pPath, (int) Result);
		}
		return -1;
	}

	UINT nRead = 0;
	Result = f_read (&File, pBuffer, nMaxSize, &nRead);
	f_close (&File);

	if (Result != FR_OK)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"microSD read failed (%s, %d)",
				pPath, (int) Result);
		return -1;
	}

	return (int) nRead;
}

int CKernel::SdReadKbdConfig (void)
{
	if (!SdEnsureMounted ())
	{
		return -1;	// card not ready: caller retries
	}

	FIL File;
	FRESULT Result = f_open (&File, SD_KBD_CONFIG_PATH,
				 FA_READ | FA_OPEN_EXISTING);
	if (Result != FR_OK)
	{
		// No config file yet (the normal case until the
		// first KBD command): the US default applies.
		return 0;
	}

	char Buffer[8];
	UINT nRead = 0;
	Result = f_read (&File, Buffer, sizeof (Buffer), &nRead);
	f_close (&File);

	if (Result != FR_OK)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"microSD kbd config read failed (%d)",
				(int) Result);
		return 0;
	}

	// The first non-blank character decides ("0" = US,
	// "1" = JA); anything else is invalid and falls back
	// to US, so a hand-edited or corrupted file is safe.
	for (unsigned i = 0; i < nRead; i++)
	{
		char c = Buffer[i];
		if (c == '0')
		{
			return 0;
		}
		if (c == '1')
		{
			return 1;
		}
		if (c != ' ' && c != '\t' && c != '\r' && c != '\n')
		{
			return 0;
		}
	}

	return 0;
}

boolean CKernel::SdWriteKbdConfig (int nMode)
{
	if (!SdEnsureMounted ())
	{
		return FALSE;
	}

	// One digit plus CRLF, so the file stays readable and
	// editable as text on a PC.
	const char Data[3] = { (char) (nMode ? '1' : '0'), '\r', '\n' };

	FIL File;
	FRESULT Result = f_open (&File, SD_KBD_CONFIG_PATH,
				 FA_WRITE | FA_CREATE_ALWAYS);
	if (Result != FR_OK)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"microSD kbd config create failed (%d)",
				(int) Result);
		return FALSE;
	}

	UINT nWritten = 0;
	Result = f_write (&File, Data, 3, &nWritten);
	boolean bOK = Result == FR_OK && nWritten == 3;

	// Flush so the choice survives an immediate power-off,
	// then close (same policy as SdWriteSlot).
	if (bOK && f_sync (&File) != FR_OK)
	{
		bOK = FALSE;
	}

	if (f_close (&File) != FR_OK)
	{
		bOK = FALSE;
	}

	if (!bOK)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"microSD kbd config write failed");
	}

	return bOK;
}

// ----------------------------------------------------------------
// Internal LCD (ST7789v3)
// ----------------------------------------------------------------

boolean CKernel::LcdResetPulse (void)
{
	// PYG12_LCD_RST via M5IOE1 GPIO12 (protocol sections 1.1, 5.1).
	// The Linux drivers never drive this line (reset-gpios is
	// commented out in both M5Stack overlays), so the panel relies
	// on its power-on state there; here we pulse it explicitly.
	// Drive push-pull (default is open-drain), preset the level
	// high (RESX deasserted) before enabling the output so the
	// pin never glitches low, then pulse low.
	if (!M5IOE1UpdateReg (M5IOE1_REG_GPIO_DRV_H, M5IOE1_PYG12_MASK, 0))
	{
		return FALSE;
	}
	if (!M5IOE1UpdateReg (M5IOE1_REG_GPIO_O_H, M5IOE1_PYG12_MASK,
			      M5IOE1_PYG12_MASK))
	{
		return FALSE;
	}
	if (!M5IOE1UpdateReg (M5IOE1_REG_GPIO_M_H, M5IOE1_PYG12_MASK,
			      M5IOE1_PYG12_MASK))
	{
		return FALSE;
	}

	CTimer::SimpleMsDelay (10);
	if (!M5IOE1UpdateReg (M5IOE1_REG_GPIO_O_H, M5IOE1_PYG12_MASK, 0))
	{
		return FALSE;
	}
	CTimer::SimpleMsDelay (20);
	if (!M5IOE1UpdateReg (M5IOE1_REG_GPIO_O_H, M5IOE1_PYG12_MASK,
			      M5IOE1_PYG12_MASK))
	{
		return FALSE;
	}
	CTimer::SimpleMsDelay (120);

	return TRUE;
}

boolean CKernel::LcdWriteCommand (u8 ucCmd, const u8 *pParams,
				    unsigned nParams)
{
	// The two panels share SPI0 at different clocks (stage 6);
	// every internal-panel transaction starts by restoring
	// this panel's clock, so the order of transfers between
	// the panels never matters.
	m_SPI.SetClock (LCD_SPI_HZ);
	m_LcdDC.Write (LOW);
	if (m_SPI.Write (0, &ucCmd, 1) != 1)
	{
		return FALSE;
	}

	if (nParams > 0)
	{
		m_LcdDC.Write (HIGH);
		if (m_SPI.Write (0, pParams, nParams) != (int) nParams)
		{
			return FALSE;
		}
	}

	return TRUE;
}

boolean CKernel::LcdWriteData (const void *pData, unsigned nCount)
{
	m_LcdDC.Write (HIGH);
	return SpiWriteChunked (0, pData, nCount);
}

boolean CKernel::SpiWriteChunked (unsigned nChipSelect,
				  const void *pData, unsigned nCount)
{
	// Circle's CSPIMaster asserts nCount <= 0xFFFF (the SPI
	// DLEN register is 16 bit) and halts the system when it
	// is exceeded. The stage 21 ST7796 band buffer grew to
	// ~100 KB, and the clear-black paths chunked their
	// writes at sizeof that buffer, so the first clear in
	// LcdInit() tripped the assert and the boot stopped
	// with the panel showing uninitialized GRAM noise
	// (stage 25). Split every pixel-data write here, at the
	// one place all of them pass through; the panel's GRAM
	// address counter carries over the chip-select gaps
	// between chunks (the pre-stage-21 clear already relied
	// on that with 51,200-byte chunks).
	const u8 *pBytes = (const u8 *) pData;
	while (nCount > 0)
	{
		unsigned nChunk = nCount > 32768 ? 32768 : nCount;
		if (m_SPI.Write (nChipSelect, pBytes, nChunk)
		    != (int) nChunk)
		{
			return FALSE;
		}
		pBytes += nChunk;
		nCount -= nChunk;
	}

	return TRUE;
}

boolean CKernel::LcdSetWindow (int x, int y, int w, int h)
{
	int xs = x;
	int xe = x + w - 1;
	int ys = y + LCD_ROW_OFFSET;
	int ye = y + h - 1 + LCD_ROW_OFFSET;

	u8 ucCol[4] = { (u8) (xs >> 8), (u8) xs, (u8) (xe >> 8), (u8) xe };
	u8 ucRow[4] = { (u8) (ys >> 8), (u8) ys, (u8) (ye >> 8), (u8) ye };

	return LcdWriteCommand (0x2A, ucCol, 4)
	    && LcdWriteCommand (0x2B, ucRow, 4)
	    && LcdWriteCommand (0x2C, 0, 0);	// RAMWR
}

boolean CKernel::LcdPanelInit (void)
{
	// Init sequence of M5Stack's production driver set for this
	// panel (HSD20 IPS, 170x320 native): the sequence in the
	// mipi-dbi firmware blob "cardputerzero,st7789v_lcd.bin"
	// (shipped with the official OS) matches fb_st7789v's
	// init_display() + HSD20_IPS gamma in st7789v_m5stack.c,
	// command for command. MADCTL 0xA0 = MV|MY, RGB order,
	// selects the 90-degree rotated (landscape) addressing.
	static const u8 ucPorch[]  = { 0x05, 0x05, 0x00, 0x33, 0x33 };
	static const u8 ucColMod[] = { 0x55 };	// RGB565
	static const u8 ucMadCtl[] = { 0xA0 };
	static const u8 ucGctrl[]  = { 0x75 };
	static const u8 ucVdvVrhen[] = { 0x01, 0xFF };
	static const u8 ucVrhs[]   = { 0x13 };
	static const u8 ucVdvs[]   = { 0x20 };
	static const u8 ucVcoms[]  = { 0x22 };
	static const u8 ucVcmOfset[] = { 0x20 };
	static const u8 ucPwctrl1[] = { 0xA4, 0xA1 };
	static const u8 ucGammaPos[] = { 0xD0, 0x05, 0x0A, 0x09, 0x08, 0x05,
					 0x2E, 0x44, 0x45, 0x0F, 0x17, 0x16,
					 0x2B, 0x33 };
	static const u8 ucGammaNeg[] = { 0xD0, 0x05, 0x0A, 0x09, 0x08, 0x05,
					 0x2E, 0x43, 0x45, 0x0F, 0x16, 0x16,
					 0x2B, 0x33 };

	boolean bOK = LcdWriteCommand (0x11, 0, 0);	// SLPOUT
	CTimer::SimpleMsDelay (120);
	bOK = bOK && LcdWriteCommand (0x3A, ucColMod, 1);
	bOK = bOK && LcdWriteCommand (0x36, ucMadCtl, 1);
	bOK = bOK && LcdWriteCommand (0xB2, ucPorch, 5);
	bOK = bOK && LcdWriteCommand (0xB7, ucGctrl, 1);
	bOK = bOK && LcdWriteCommand (0xC2, ucVdvVrhen, 2);
	bOK = bOK && LcdWriteCommand (0xC3, ucVrhs, 1);
	bOK = bOK && LcdWriteCommand (0xC4, ucVdvs, 1);
	bOK = bOK && LcdWriteCommand (0xBB, ucVcoms, 1);
	bOK = bOK && LcdWriteCommand (0xC5, ucVcmOfset, 1);
	bOK = bOK && LcdWriteCommand (0xD0, ucPwctrl1, 2);
	bOK = bOK && LcdWriteCommand (0xE0, ucGammaPos, 14);
	bOK = bOK && LcdWriteCommand (0xE1, ucGammaNeg, 14);
	bOK = bOK && LcdWriteCommand (0x21, 0, 0);	// INVON (IPS panel)
	bOK = bOK && LcdWriteCommand (0x29, 0, 0);	// DISPON

	return bOK;
}

void CKernel::LcdClearBlack (void)
{
	for (unsigned i = 0; i < sizeof s_LcdTxBuf; i++)
	{
		s_LcdTxBuf[i] = 0;
	}

	if (!LcdSetWindow (0, 0, LCD_WIDTH, LCD_HEIGHT))
	{
		return;
	}

	unsigned nRemaining = LCD_WIDTH * LCD_HEIGHT * 2;
	while (nRemaining > 0)
	{
		unsigned nChunk = nRemaining > sizeof s_LcdTxBuf
				? sizeof s_LcdTxBuf : nRemaining;
		if (!LcdWriteData (s_LcdTxBuf, nChunk))
		{
			return;
		}
		nRemaining -= nChunk;
	}
}

boolean CKernel::LcdBacklightOn (void)
{
	// Protocol section 12.6: the M5IOE1 firmware performs a
	// one-time backlight PWM init (20 kHz / 50%) on the
	// IDLE -> POWER_ON transition and sets PWR_LED_STATUS bit4;
	// write the user PWM config only after that, so it is not
	// overwritten. Poll with a timeout and continue anyway.
	boolean bInitSeen = FALSE;
	for (int i = 0; i < 50; i++)
	{
		u8 ucStatus;
		if (M5IOE1ReadReg (M5IOE1_REG_PWR_LED_STATUS, &ucStatus)
		    && (ucStatus & 0x10))
		{
			bInitSeen = TRUE;
			break;
		}
		CTimer::SimpleMsDelay (10);
	}
	if (!bInitSeen)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"M5IOE1 backlight init flag not seen, setting PWM anyway");
	}

	// PWM_FREQ = 20000 Hz little-endian (protocol section 12.6
	// example values), then PWM3 duty 0xFFF (approx. 100%),
	// EN=1, POL=0 in one continuous write each.
	unsigned char ucFreq[3] = { M5IOE1_REG_PWM_FREQ_L, 0x20, 0x4E };
	if (m_I2C.Write (M5IOE1_ADDRESS, ucFreq, 3) != 3)
	{
		return FALSE;
	}

	unsigned char ucPwm[3] = { M5IOE1_REG_PWM3_L, 0xFF, 0x8F };
	if (m_I2C.Write (M5IOE1_ADDRESS, ucPwm, 3) != 3)
	{
		return FALSE;
	}

	return TRUE;
}

boolean CKernel::LcdBacklightSet (boolean bOn)
{
	// Stage 22: the internal backlight follows the display
	// selection. Only the PWM3 duty changes (full or 0, EN=1
	// and POL=0 either way, the same encoding LcdBacklightOn
	// uses); the 20 kHz frequency config from boot stays.
	// Stage 26: remember the desired state, verify the write
	// by reading the duty registers back, and retry. Until
	// stage 25 every caller ignored the result, so one lost
	// I2C write (or the M5IOE1 firmware's one-time backlight
	// init landing after ours) left the panel lit while HDMI
	// or the external LCD was selected, with nothing to
	// correct it until the next switch.
	m_bLcdBacklightOn = bOn;

	unsigned char ucPwm[3] = { M5IOE1_REG_PWM3_L,
				   (unsigned char) (bOn ? 0xFF : 0x00),
				   (unsigned char) (bOn ? 0x8F : 0x80) };
	for (int nTry = 0; nTry < 3; nTry++)
	{
		if (m_I2C.Write (M5IOE1_ADDRESS, ucPwm, 3) == 3)
		{
			u8 ucLow, ucHigh;
			if (M5IOE1ReadReg (M5IOE1_REG_PWM3_L, &ucLow)
			    && M5IOE1ReadReg (M5IOE1_REG_PWM3_L + 1, &ucHigh)
			    && ucLow == ucPwm[1]
			    && (ucHigh & 0x8F) == (ucPwm[2] & 0x8F))
			{
				return TRUE;
			}
		}
		CTimer::SimpleMsDelay (5);
	}

	m_Logger.Write (FromKernel, LogWarning,
			"LCD backlight PWM duty write failed (target %s)",
			bOn ? "on" : "off");
	return FALSE;
}

void CKernel::ApplyBacklights (void)
{
	// The one place that decides backlight state from the
	// selection (stage 26): internal lit only while it is
	// the selected display, external lit only while it is
	// selected, ready, and its pins are not claimed as EXT
	// GPIO (GPIO26 is then port 13, not the backlight).
	// Called after every selection change, successful or
	// not, so a failed SWITCH 2 cannot leave the backlights
	// disagreeing with the display that stayed selected.
	LcdBacklightSet (m_nDisplayTarget == 0 ? TRUE : FALSE);
	if (m_bExtLcdReady && !m_bExtIoClaimed)
	{
		m_ExtLcdBL.Write (m_nDisplayTarget == 2 ? HIGH : LOW);
	}
}

void CKernel::BacklightService (void)
{
	// Once a second, read the PWM3 duty back and rewrite it
	// when it disagrees with the selection (stage 26). This
	// makes the backlight state self-healing against a lost
	// write or the M5IOE1 firmware overwriting the duty
	// (its one-time backlight init), instead of staying
	// wrong until the next SWITCH.
	if (!m_bLcdReady)
	{
		return;
	}
	unsigned nNow = CTimer::GetClockTicks ();
	if ((int) (nNow - m_nBacklightCheck) < 0)
	{
		return;
	}
	m_nBacklightCheck = nNow + 1000000;

	boolean bWantOn = m_nDisplayTarget == 0 ? TRUE : FALSE;
	u8 ucLow, ucHigh;
	if (!M5IOE1ReadReg (M5IOE1_REG_PWM3_L, &ucLow)
	    || !M5IOE1ReadReg (M5IOE1_REG_PWM3_L + 1, &ucHigh))
	{
		return;	// read failed; try again next second
	}
	unsigned nDuty = ucLow | ((ucHigh & 0x0F) << 8);
	boolean bIsOn = nDuty != 0 && (ucHigh & 0x80) != 0;
	if (bIsOn != bWantOn || m_bLcdBacklightOn != bWantOn)
	{
		m_Logger.Write (FromKernel, LogNotice,
				"LCD backlight duty %u disagrees with display %d, rewriting",
				nDuty, m_nDisplayTarget);
		LcdBacklightSet (bWantOn);
	}
}

boolean CKernel::LcdInit (void)
{
	if (!m_bSpiReady)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"LCD init skipped: SPI0 not ready");
		return FALSE;
	}

	if (!LcdResetPulse ())
	{
		m_Logger.Write (FromKernel, LogWarning,
				"LCD reset via M5IOE1 failed, LCD disabled");
		return FALSE;
	}

	if (!LcdPanelInit ())
	{
		m_Logger.Write (FromKernel, LogWarning,
				"LCD panel init failed, LCD disabled");
		return FALSE;
	}

	LcdClearBlack ();

	if (!LcdBacklightOn ())
	{
		// The panel itself is up; only the backlight control
		// failed. Keep the LCD marked ready (the M5IOE1
		// one-time 50% init may still light it) and log.
		m_Logger.Write (FromKernel, LogWarning,
				"LCD backlight PWM setup failed");
	}

	m_bLcdReady = TRUE;
	m_Logger.Write (FromKernel, LogNotice,
			"LCD initialized (ST7789v3, 320x170 landscape)");

	return TRUE;
}

void CKernel::LcdBlit (int x, int y, int w, int h, const u16 *pPixels)
{
	// Route to the selected LCD panel (stage 6, numbering
	// since stage 22). Each path programs its own SPI clock
	// first: the two panels share SPI0 but run at different
	// speeds. While HDMI is selected there is no LCD mirror.
	if (m_nDisplayTarget == 2)
	{
		ExtLcdBlit (x, y, w, h, pPixels);
		return;
	}

	if (m_nDisplayTarget != 0 || !m_bLcdReady || pPixels == 0)
	{
		return;
	}
	if (x < 0 || y < 0 || w <= 0 || h <= 0
	    || x + w > LCD_WIDTH || y + h > LCD_HEIGHT
	    || (unsigned) (w * h) > LCD_TXBUF_PIXELS)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"LCD blit out of range (%d,%d %dx%d)", x, y, w, h);
		return;
	}

	// Serialize big-endian: the controller expects MSB first,
	// the frame buffer on the BASIC side is host order.
	unsigned nPixels = (unsigned) (w * h);
	for (unsigned i = 0; i < nPixels; i++)
	{
		s_LcdTxBuf[i * 2] = (u8) (pPixels[i] >> 8);
		s_LcdTxBuf[i * 2 + 1] = (u8) pPixels[i];
	}

	if (!LcdSetWindow (x, y, w, h)
	    || !LcdWriteData (s_LcdTxBuf, nPixels * 2))
	{
		m_Logger.Write (FromKernel, LogWarning, "LCD blit transfer failed");
	}
}

// ----------------------------------------------------------------
// External LCD (ILI9341 / ST7796 on the EXT connector,
// stage 6 + stage 21)
// ----------------------------------------------------------------

boolean CKernel::HatPowerOn (void)
{
	// First select GPIO over USB for HAT_P0/P1 (EXT pins
	// 1/3): PYG1_HAT_SW low routes GPIO26/GPIO23 to them
	// (the external LCD RESET/backlight, EXT ports 13/14
	// since stage 24), high would route the USB hub's USB4.
	// Low is the power-on default; drive it explicitly so
	// the routing does not depend on whatever ran before.
	// Same preset-level / push-pull / enable-output order
	// as PYG13 below, read-modify-write throughout.
	boolean bOK = M5IOE1UpdateReg (M5IOE1_REG_GPIO_O_L,
				       M5IOE1_PYG1_MASK, 0);
	bOK &= M5IOE1UpdateReg (M5IOE1_REG_GPIO_DRV_L,
				M5IOE1_PYG1_MASK, 0);
	bOK &= M5IOE1UpdateReg (M5IOE1_REG_GPIO_M_L,
				M5IOE1_PYG1_MASK, M5IOE1_PYG1_MASK);

	// PYG13_HAT_EN via M5IOE1 GPIO13 (protocol sections 1.1,
	// 5.1): preset the level high, select push-pull drive,
	// then enable the output, so the enables and the 5VOUT
	// load switch come up together without a low glitch.
	// Read-modify-write throughout, so the neighbouring
	// PYG12 (internal LCD reset) bit is never disturbed.
	bOK &= M5IOE1UpdateReg (M5IOE1_REG_GPIO_O_H,
				       M5IOE1_PYG13_MASK, M5IOE1_PYG13_MASK);
	bOK &= M5IOE1UpdateReg (M5IOE1_REG_GPIO_DRV_H,
				M5IOE1_PYG13_MASK, 0);
	bOK &= M5IOE1UpdateReg (M5IOE1_REG_GPIO_M_H,
				M5IOE1_PYG13_MASK, M5IOE1_PYG13_MASK);
	if (bOK)
	{
		m_Logger.Write (FromKernel, LogNotice,
				"EXT connector enabled (PYG13_HAT_EN)");
	}
	else
	{
		m_Logger.Write (FromKernel, LogWarning,
				"EXT enable via M5IOE1 failed");
	}

	return bOK;
}


// ----------------------------------------------------------------
// EXT connector general-purpose I/O (stage 24)
//
// BASIC ports 13-16 are the four EXT pins that the external
// LCD uses as control lines: 13 = pin 1 / GPIO26 (backlight,
// through the FSW7227 analog mux that also carries USB4),
// 14 = pin 3 / GPIO23 (DC, same mux), 15 = pin 5 /
// GPIO22 (RESET, direct from the CM0 through 33 ohm - the
// schematic shows no buffer on this line), 16 = pin 13 /
// GPIO7 (SPI0 CS1, through the TXB0104 level translator
// that carries all four SPI signals). They are therefore
// exclusive with the external LCD: usable only while it is
// not the selected display, and SWITCH 2 reclaims them.
//
// Input pull-ups: GPIO26/23/22 get the CM0 internal pull-up
// (50-65 kohm class); it reaches the connector through the
// passive mux / direct line, so an open contact reads 1 and
// a switch to GND reads 0. GPIO7 gets no pull-up: the
// TXB0104 is a directionless translator with a weak keeper
// (about 4 kohm) on each side, and its datasheet only
// allows pull resistors above 50 kohm, which cannot
// overdrive that keeper - an open contact would simply
// hold its last state. Port 16 input is therefore meant
// for push-pull logic signals that drive both levels, and
// its output drive is likewise weak (logic loads only).
// ----------------------------------------------------------------

CGPIOPin *CKernel::ExtIoPin (int nIndex)
{
	switch (nIndex)
	{
	case 0: return &m_ExtLcdBL;	// port 13, GPIO26
	case 1: return &m_ExtLcdDC;	// port 14, GPIO23
	case 2: return &m_ExtLcdRST;	// port 15, GPIO22
	default: return &m_ExtIoCS1;	// port 16, GPIO7
	}
}

void CKernel::ExtIoSetInput (int nIndex)
{
	// No pull-up on GPIO7 (TXB0104 keeper, see above).
	ExtIoPin (nIndex)->SetMode (nIndex == 3 ? GPIOModeInput
						: GPIOModeInputPullUp);
	m_bExtIoOutput[nIndex] = FALSE;
}

void CKernel::ExtIoSetOutput (int nIndex, int nState)
{
	CGPIOPin *pPin = ExtIoPin (nIndex);

	// Preset the level while still an input, then switch
	// to output without Circle's default low pulse
	// (SetMode with bInitPin FALSE keeps the preset).
	// Stage 29: re-assert output mode on every call, not
	// only the first. Port 16 (GPIO7) was measured stuck
	// near 1.5 V in the low state on hardware; no path
	// that returns GPIO7 to ALT0 (SPI CS1) while the
	// output flag stays set was found in audit, but
	// re-asserting the mode each time removes that whole
	// class of cause at no cost. The external-LCD
	// exclusivity (claim rejected while target 2) keeps
	// this from fighting the panel CS.
	pPin->Write (nState ? HIGH : LOW);
	pPin->SetMode (GPIOModeOutput, FALSE);
	pPin->Write (nState ? HIGH : LOW);
	m_bExtIoOutput[nIndex] = TRUE;
	m_bExtIoValue[nIndex] = nState ? TRUE : FALSE;
}

boolean CKernel::ExtIoClaim (void)
{
	if (m_nDisplayTarget == 2)
	{
		return FALSE;	// external LCD owns the pins
	}
	if (m_bExtIoClaimed)
	{
		return TRUE;
	}
	if (!HatPowerOn ())
	{
		return FALSE;
	}

	for (int i = 0; i < 4; i++)
	{
		ExtIoSetInput (i);
		m_bExtIoValue[i] = FALSE;
	}
	m_bExtIoClaimed = TRUE;
	if (m_bExtLcdReady)
	{
		// A panel is still wired up: driving its
		// RESET/backlight/DC/CS1 lines as GPIO may
		// disturb it, so SWITCH 2 re-initializes it
		// instead of only relighting the backlight.
		m_bExtLcdDirty = TRUE;
	}
	m_Logger.Write (FromKernel, LogNotice,
			"EXT pins 1/3/5/13 claimed as GPIO (ports 13-16)");
	return TRUE;
}

void CKernel::ExtIoReleaseForLcd (void)
{
	// Reset the EXT state and put the four pins back into
	// their external-LCD roles, parked at idle levels.
	m_bExtIoClaimed = FALSE;
	for (int i = 0; i < 4; i++)
	{
		m_bExtIoOutput[i] = FALSE;
		m_bExtIoValue[i] = FALSE;
	}

	m_ExtLcdDC.SetMode (GPIOModeOutput, FALSE);
	m_ExtLcdDC.Write (LOW);
	m_ExtLcdBL.SetMode (GPIOModeOutput, FALSE);
	m_ExtLcdBL.Write (LOW);
	m_ExtLcdRST.SetMode (GPIOModeOutput, FALSE);
	m_ExtLcdRST.Write (HIGH);
	m_ExtIoCS1.SetMode (GPIOModeAlternateFunction0);
}

boolean CKernel::ExtIoOut (int nPort, int nState)
{
	if (nPort < 13 || nPort > 16 || !ExtIoClaim ())
	{
		return FALSE;
	}
	ExtIoSetOutput (nPort - 13, nState);
	return TRUE;
}

boolean CKernel::ExtIoOutAll (int nBits)
{
	if (!ExtIoClaim ())
	{
		return FALSE;
	}
	for (int i = 0; i < 4; i++)
	{
		ExtIoSetOutput (i, (nBits >> (12 + i)) & 1);
	}
	return TRUE;
}

int CKernel::ExtIoIn (void)
{
	if (m_nDisplayTarget == 2 || !ExtIoClaim ())
	{
		return 0;	// LCD selected: EXT bits read 0
	}

	int nResult = 0;
	for (int i = 0; i < 4; i++)
	{
		// An output port reports its driven state
		// (CGPIOPin::Read asserts input mode).
		boolean bLevel = m_bExtIoOutput[i]
			? m_bExtIoValue[i]
			: (ExtIoPin (i)->Read () == HIGH);
		if (bLevel)
		{
			nResult |= 1 << (12 + i);
		}
	}
	return nResult;
}

void CKernel::ExtIoReset (void)
{
	// CLO: back to inputs. While the external LCD is
	// selected this is a no-op, so CLO (which also clears
	// the PbHub outputs) never disturbs the panel.
	if (m_nDisplayTarget == 2 || !ExtIoClaim ())
	{
		return;
	}
	for (int i = 0; i < 4; i++)
	{
		ExtIoSetInput (i);
	}
}

void CKernel::ExtLcdResetPulse (void)
{
	m_ExtLcdRST.Write (HIGH);
	CTimer::SimpleMsDelay (5);
	m_ExtLcdRST.Write (LOW);
	CTimer::SimpleMsDelay (20);
	m_ExtLcdRST.Write (HIGH);
	CTimer::SimpleMsDelay (120);
}

boolean CKernel::ExtLcdReadId (u8 ucCmd, u8 *pBuffer, unsigned nCount)
{
	m_SPI.SetClock (EXT_LCD_SPI_HZ);
	m_ExtLcdDC.Write (LOW);
	if (m_SPI.Write (1, &ucCmd, 1) != 1)
	{
		return FALSE;
	}

	m_ExtLcdDC.Write (HIGH);
	return m_SPI.Read (1, pBuffer, nCount) == (int) nCount;
}

int CKernel::ExtLcdProbeOnce (void)
{
	u8 ucId[4];

	ExtLcdResetPulse ();

	// Read ID4 (0xD3): dummy, 0x00, then the ID pair
	// (ILI9341: 0x93,0x41; ST7796S: 0x77,0x96). The 0x00
	// byte is part of the match (stage 26): with no panel
	// wired up, MISO floats behind the TXB0104 keeper and
	// can return stale or coupled patterns, so every byte
	// that is known is checked.
	if (ExtLcdReadId (0xD3, ucId, 4))
	{
		m_Logger.Write (FromKernel, LogNotice,
				"EXT LCD ID4 read: %02X %02X %02X %02X",
				ucId[0], ucId[1], ucId[2], ucId[3]);
		if (ucId[1] == 0x00 && ucId[2] == 0x93 && ucId[3] == 0x41)
		{
			return 1;
		}
		if (ucId[1] == 0x00 && ucId[2] == 0x77 && ucId[3] == 0x96)
		{
			return 2;
		}
	}

	// Fallback: RDDID (0x04). The position of the ID pair
	// varies between datasheets and clones, so accept it
	// anywhere in the window.
	if (ExtLcdReadId (0x04, ucId, 4))
	{
		m_Logger.Write (FromKernel, LogNotice,
				"EXT LCD RDDID read: %02X %02X %02X %02X",
				ucId[0], ucId[1], ucId[2], ucId[3]);
		for (int i = 0; i < 3; i++)
		{
			if (ucId[i] == 0x93 && ucId[i + 1] == 0x41)
			{
				return 1;
			}
			if (ucId[i] == 0x77 && ucId[i + 1] == 0x96)
			{
				return 2;
			}
		}
	}

	return 0;
}

int CKernel::ExtLcdProbe (void)
{
	// Stage 26: a panel counts as found only when two
	// separate reset + ID reads agree on the same
	// controller. Until stage 25 the first matching read
	// won, so a single garbled pattern on the floating
	// MISO line (no panel wired up) could select a
	// nonexistent external LCD: the internal backlight
	// went dark, EXT OUT started erroring, and the next
	// SWITCH behaved differently from the one before.
	// Two empty reads in a row mean "absent" at once, so
	// the common no-panel boot does not get slower; a
	// lone match gets up to two more reads to confirm,
	// and seeing both controllers means noise, i.e.
	// absent. Returns 1 for an ILI9341, 2 for an ST7796,
	// 0 when neither answers consistently.
	int nVotes[3] = { 0, 0, 0 };
	for (int nTry = 0; nTry < 4; nTry++)
	{
		int nKind = ExtLcdProbeOnce ();
		if (nKind != 0)
		{
			nVotes[nKind]++;
			if (nVotes[nKind] >= 2)
			{
				return nKind;
			}
			if (nVotes[1] != 0 && nVotes[2] != 0)
			{
				break;	// both kinds seen: noise
			}
		}
		else if (nTry == 1 && nVotes[1] + nVotes[2] == 0)
		{
			break;	// two empty reads: absent
		}
	}

	return 0;
}

boolean CKernel::ExtLcdWriteCommand (u8 ucCmd, const u8 *pParams,
				       unsigned nParams)
{
	// See LcdWriteCommand(): restore this panel's clock at
	// the start of every transaction.
	m_SPI.SetClock (EXT_LCD_SPI_HZ);
	m_ExtLcdDC.Write (LOW);
	if (m_SPI.Write (1, &ucCmd, 1) != 1)
	{
		return FALSE;
	}

	if (nParams > 0)
	{
		m_ExtLcdDC.Write (HIGH);
		if (m_SPI.Write (1, pParams, nParams) != (int) nParams)
		{
			return FALSE;
		}
	}

	return TRUE;
}

boolean CKernel::ExtLcdWriteData (const void *pData, unsigned nCount)
{
	m_ExtLcdDC.Write (HIGH);
	return SpiWriteChunked (1, pData, nCount);
}

boolean CKernel::ExtLcdSetWindow (int x, int y, int w, int h)
{
	int xs = x;
	int xe = x + w - 1;
	int ys = y;		// no RAM offset on either panel
	int ye = y + h - 1;

	u8 ucCol[4] = { (u8) (xs >> 8), (u8) xs, (u8) (xe >> 8), (u8) xe };
	u8 ucRow[4] = { (u8) (ys >> 8), (u8) ys, (u8) (ye >> 8), (u8) ye };

	return ExtLcdWriteCommand (0x2A, ucCol, 4)
	    && ExtLcdWriteCommand (0x2B, ucRow, 4)
	    && ExtLcdWriteCommand (0x2C, 0, 0);	// RAMWR
}

boolean CKernel::ExtLcdPanelInit (int nKind)
{
	if (nKind == 2)
	{
		// ST7796S (stage 21): the init sequence used by
		// TFT_eSPI / LovyanGFX for these panels. The
		// power, gamma and timing registers sit behind
		// the command-set-2 unlock (0xF0 with 0xC3, then
		// 0x96; locked again with 0x3C, then 0x69).
		// MADCTL 0x28 = MV | BGR selects landscape
		// addressing (480x320), the same convention as
		// the ILI9341 below; if the picture comes up
		// mirrored or upside down on the user's module,
		// the MX/MY bits of this one value are the knob
		// to turn. No INVON: these TN panels show the
		// right colours without it (white on black here
		// either way, but a needless INVON would swap
		// them).
		static const u8 ucUnlock1[] = { 0xC3 };
		static const u8 ucUnlock2[] = { 0x96 };
		static const u8 ucLock1[]   = { 0x3C };
		static const u8 ucLock2[]   = { 0x69 };
		static const u8 ucMadCtl[]  = { 0x28 };
		static const u8 ucColMod[]  = { 0x55 };	// RGB565
		static const u8 ucInvCtl[]  = { 0x01 };	// 1-dot inversion
		static const u8 ucDispFn[]  = { 0x80, 0x02, 0x3B };
		static const u8 ucOutAdj[]  = { 0x40, 0x8A, 0x00, 0x00,
						0x29, 0x19, 0xA5, 0x33 };
		static const u8 ucPw2[]     = { 0x06 };
		static const u8 ucPw3[]     = { 0xA7 };
		static const u8 ucVcm[]     = { 0x18 };
		static const u8 ucGammaPos[] = { 0xF0, 0x09, 0x0B, 0x06,
						 0x04, 0x15, 0x2F, 0x54,
						 0x42, 0x3C, 0x17, 0x14,
						 0x18, 0x1B };
		static const u8 ucGammaNeg[] = { 0xE0, 0x09, 0x0B, 0x06,
						 0x04, 0x03, 0x2B, 0x43,
						 0x42, 0x3B, 0x16, 0x14,
						 0x17, 0x1B };

		boolean bOK = ExtLcdWriteCommand (0x01, 0, 0);	// SWRESET
		CTimer::SimpleMsDelay (120);
		bOK = bOK && ExtLcdWriteCommand (0x11, 0, 0);	// SLPOUT
		CTimer::SimpleMsDelay (120);
		bOK = bOK && ExtLcdWriteCommand (0xF0, ucUnlock1, 1);
		bOK = bOK && ExtLcdWriteCommand (0xF0, ucUnlock2, 1);
		bOK = bOK && ExtLcdWriteCommand (0x36, ucMadCtl, 1);
		bOK = bOK && ExtLcdWriteCommand (0x3A, ucColMod, 1);
		bOK = bOK && ExtLcdWriteCommand (0xB4, ucInvCtl, 1);
		bOK = bOK && ExtLcdWriteCommand (0xB6, ucDispFn, 3);
		bOK = bOK && ExtLcdWriteCommand (0xE8, ucOutAdj, 8);
		bOK = bOK && ExtLcdWriteCommand (0xC1, ucPw2, 1);
		bOK = bOK && ExtLcdWriteCommand (0xC2, ucPw3, 1);
		bOK = bOK && ExtLcdWriteCommand (0xC5, ucVcm, 1);
		CTimer::SimpleMsDelay (120);
		bOK = bOK && ExtLcdWriteCommand (0xE0, ucGammaPos, 14);
		bOK = bOK && ExtLcdWriteCommand (0xE1, ucGammaNeg, 14);
		CTimer::SimpleMsDelay (120);
		bOK = bOK && ExtLcdWriteCommand (0xF0, ucLock1, 1);
		bOK = bOK && ExtLcdWriteCommand (0xF0, ucLock2, 1);
		CTimer::SimpleMsDelay (120);
		bOK = bOK && ExtLcdWriteCommand (0x29, 0, 0);	// DISPON

		return bOK;
	}

	// The standard init sequence shipped with generic
	// ILI9341 modules (the red-board MSP2402/MSP2807 class):
	// power and gamma settings as in the common vendor
	// examples. MADCTL 0x28 = MV | BGR selects landscape
	// addressing (320x240); the BASIC screen is white on
	// black, so the RGB/BGR order has no visible effect here.
	// If the picture comes up mirrored on the user's module,
	// the MX/MY bits of this one value are the knob to turn.
	static const u8 ucPwCtrlB[] = { 0x00, 0xC1, 0x30 };
	static const u8 ucPwrSeq[]  = { 0x64, 0x03, 0x12, 0x81 };
	static const u8 ucTimA[]    = { 0x85, 0x00, 0x78 };
	static const u8 ucPwCtrlA[] = { 0x39, 0x2C, 0x00, 0x34, 0x02 };
	static const u8 ucPump[]    = { 0x20 };
	static const u8 ucTimB[]    = { 0x00, 0x00 };
	static const u8 ucPw1[]     = { 0x23 };
	static const u8 ucPw2[]     = { 0x10 };
	static const u8 ucVcm[]     = { 0x3E, 0x28 };
	static const u8 ucVcm2[]    = { 0x86 };
	static const u8 ucMadCtl[]  = { 0x28 };
	static const u8 ucColMod[]  = { 0x55 };	// RGB565
	static const u8 ucFrmCtr[]  = { 0x00, 0x18 };
	static const u8 ucDispFn[]  = { 0x08, 0x82, 0x27 };
	static const u8 ucGammaDis[] = { 0x00 };
	static const u8 ucGammaSet[] = { 0x01 };
	static const u8 ucGammaPos[] = { 0x0F, 0x31, 0x2B, 0x0C, 0x0E,
					 0x08, 0x4E, 0xF1, 0x37, 0x07,
					 0x10, 0x03, 0x0E, 0x09, 0x00 };
	static const u8 ucGammaNeg[] = { 0x00, 0x0E, 0x14, 0x03, 0x11,
					 0x07, 0x31, 0xC1, 0x48, 0x08,
					 0x0F, 0x0C, 0x31, 0x36, 0x0F };

	boolean bOK = ExtLcdWriteCommand (0xCF, ucPwCtrlB, 3);
	bOK = bOK && ExtLcdWriteCommand (0xED, ucPwrSeq, 4);
	bOK = bOK && ExtLcdWriteCommand (0xE8, ucTimA, 3);
	bOK = bOK && ExtLcdWriteCommand (0xCB, ucPwCtrlA, 5);
	bOK = bOK && ExtLcdWriteCommand (0xF7, ucPump, 1);
	bOK = bOK && ExtLcdWriteCommand (0xEA, ucTimB, 2);
	bOK = bOK && ExtLcdWriteCommand (0xC0, ucPw1, 1);
	bOK = bOK && ExtLcdWriteCommand (0xC1, ucPw2, 1);
	bOK = bOK && ExtLcdWriteCommand (0xC5, ucVcm, 2);
	bOK = bOK && ExtLcdWriteCommand (0xC7, ucVcm2, 1);
	bOK = bOK && ExtLcdWriteCommand (0x36, ucMadCtl, 1);
	bOK = bOK && ExtLcdWriteCommand (0x3A, ucColMod, 1);
	bOK = bOK && ExtLcdWriteCommand (0xB1, ucFrmCtr, 2);
	bOK = bOK && ExtLcdWriteCommand (0xB6, ucDispFn, 3);
	bOK = bOK && ExtLcdWriteCommand (0xF2, ucGammaDis, 1);
	bOK = bOK && ExtLcdWriteCommand (0x26, ucGammaSet, 1);
	bOK = bOK && ExtLcdWriteCommand (0xE0, ucGammaPos, 15);
	bOK = bOK && ExtLcdWriteCommand (0xE1, ucGammaNeg, 15);
	bOK = bOK && ExtLcdWriteCommand (0x11, 0, 0);	// SLPOUT
	CTimer::SimpleMsDelay (120);
	bOK = bOK && ExtLcdWriteCommand (0x29, 0, 0);	// DISPON

	return bOK;
}

void CKernel::ExtLcdClearBlack (void)
{
	for (unsigned i = 0; i < sizeof s_LcdTxBuf; i++)
	{
		s_LcdTxBuf[i] = 0;
	}

	if (!ExtLcdSetWindow (0, 0, ExtLcdWidth (), ExtLcdHeight ()))
	{
		return;
	}

	unsigned nRemaining = (unsigned) ExtLcdWidth ()
			    * (unsigned) ExtLcdHeight () * 2;
	while (nRemaining > 0)
	{
		unsigned nChunk = nRemaining > sizeof s_LcdTxBuf
				? sizeof s_LcdTxBuf : nRemaining;
		if (!ExtLcdWriteData (s_LcdTxBuf, nChunk))
		{
			return;
		}
		nRemaining -= nChunk;
	}
}

boolean CKernel::ExtLcdInit (void)
{
	if (m_bExtLcdReady)
	{
		return TRUE;
	}

	if (!m_bSpiReady)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"External LCD init skipped: SPI0 not ready");
		return FALSE;
	}

	// The control pins may currently be EXT GPIO (stage
	// 24); put them back into their LCD roles first.
	ExtIoReleaseForLcd ();

	if (!HatPowerOn ())
	{
		return FALSE;
	}

	// Give the module's regulator and the panel a moment
	// after 5VOUT comes up, and park the control lines in
	// their idle states before the reset pulse.
	m_ExtLcdDC.Write (LOW);
	m_ExtLcdBL.Write (LOW);
	m_ExtLcdRST.Write (HIGH);
	CTimer::SimpleMsDelay (50);

	int nKind = ExtLcdProbe ();
	if (nKind == 0)
	{
		m_Logger.Write (FromKernel, LogNotice,
				"No ILI9341/ST7796 found on EXT connector, using internal LCD");
		return FALSE;
	}
	m_nExtLcdKind = nKind;

	if (!ExtLcdPanelInit (nKind))
	{
		m_nExtLcdKind = 0;
		m_Logger.Write (FromKernel, LogWarning,
				"External LCD panel init failed, using internal LCD");
		return FALSE;
	}

	ExtLcdClearBlack ();
	m_ExtLcdBL.Write (HIGH);

	m_bExtLcdReady = TRUE;
	m_bExtLcdDirty = FALSE;
	m_nDisplayTarget = 2;
	// Backlights follow the selection (stage 22): the
	// external panel is now the main display, so the
	// internal panel goes dark (it keeps its picture).
	ApplyBacklights ();
	m_Logger.Write (FromKernel, LogNotice,
			nKind == 2
			? "External LCD initialized (ST7796, 480x320 landscape) and selected"
			: "External LCD initialized (ILI9341, 320x240 landscape) and selected");

	return TRUE;
}

void CKernel::ExtLcdBlit (int x, int y, int w, int h, const u16 *pPixels)
{
	if (!m_bExtLcdReady || pPixels == 0)
	{
		return;
	}
	if (x < 0 || y < 0 || w <= 0 || h <= 0
	    || x + w > ExtLcdWidth () || y + h > ExtLcdHeight ()
	    || (unsigned) (w * h) > LCD_TXBUF_PIXELS)
	{
		m_Logger.Write (FromKernel, LogWarning,
				"External LCD blit out of range (%d,%d %dx%d)",
				x, y, w, h);
		return;
	}

	// Serialize big-endian, as in the internal path.
	unsigned nPixels = (unsigned) (w * h);
	for (unsigned i = 0; i < nPixels; i++)
	{
		s_LcdTxBuf[i * 2] = (u8) (pPixels[i] >> 8);
		s_LcdTxBuf[i * 2 + 1] = (u8) pPixels[i];
	}

	if (!ExtLcdSetWindow (x, y, w, h)
	    || !ExtLcdWriteData (s_LcdTxBuf, nPixels * 2))
	{
		m_Logger.Write (FromKernel, LogWarning,
				"External LCD blit transfer failed");
	}
}

boolean CKernel::DisplaySetTarget (int nTarget)
{
	// Stage 22 SWITCH numbering: 0 = internal LCD,
	// 1 = HDMI, 2 = external LCD. The backlights follow
	// the selection; a panel that is not selected keeps
	// its picture, just dark. The HDMI signal and picture
	// are always up, so selecting HDMI always succeeds.
	// Stage 26: every path ends in ApplyBacklights(), so
	// the backlights always match the display that is
	// actually selected afterwards - including a failed
	// SWITCH 2, which keeps the previous display. The
	// FALSE return now reaches BASIC as an Illegal
	// argument error (see display.h), instead of the
	// silent keep-previous that made an unconnected
	// SWITCH 2 look successful until stage 25.
	if (nTarget == 2)
	{
		// Selecting the external LCD reclaims the four
		// EXT pins from GPIO use (stage 24): any EXT
		// output state is reset here.
		boolean bWasClaimed = m_bExtIoClaimed;
		ExtIoReleaseForLcd ();

		// Retry the probe/init when the panel was not
		// found at boot (it may have been connected, or
		// its ID read may have failed, since then).
		// ExtLcdInit() already selects the panel and
		// applies the backlights on success.
		if (!m_bExtLcdReady && !ExtLcdInit ())
		{
			// No panel: keep the previous display and
			// hand the pins back as EXT inputs, so a
			// failed SWITCH 2 does not strand them in
			// LCD roles (outputs stay reset).
			if (bWasClaimed)
			{
				ExtIoClaim ();
			}
			ApplyBacklights ();
			return FALSE;
		}

		if (m_bExtLcdDirty)
		{
			// EXT GPIO use may have disturbed the
			// still-wired panel (RESET/backlight/DC/
			// CS1 were driven as ports 13-16), so
			// initialize it again instead of only
			// relighting the backlight. The BASIC
			// side redraws the whole screen on a
			// successful switch.
			if (!ExtLcdPanelInit (m_nExtLcdKind))
			{
				m_bExtLcdReady = FALSE;
				m_nExtLcdKind = 0;
				m_bExtLcdDirty = FALSE;
				if (bWasClaimed)
				{
					ExtIoClaim ();
				}
				ApplyBacklights ();
				return FALSE;
			}
			ExtLcdClearBlack ();
			m_bExtLcdDirty = FALSE;
		}

		m_nDisplayTarget = 2;
		ApplyBacklights ();
		return TRUE;
	}

	if (nTarget == 1)
	{
		m_nDisplayTarget = 1;
		ApplyBacklights ();
		return TRUE;
	}

	if (nTarget != 0 || !m_bLcdReady)
	{
		ApplyBacklights ();
		return FALSE;
	}

	m_nDisplayTarget = 0;
	ApplyBacklights ();
	return TRUE;
}

TShutdownMode CKernel::Run (void)
{
	m_Logger.Write (FromKernel, LogNotice, "CardputerZero CPZ BASIC stage 10 (sound diag)");

	WriteM5IOE1Ready ();

	// Grove connector (stage 5): UART routing is the default,
	// 5 V output on. Logs and continues on failure.
	GroveInit ();

	// Internal LCD (stage 2). Logs and continues on any failure;
	// BASIC on HDMI must come up regardless.
	LcdInit ();

	// External LCD (stage 6, ST7796 in stage 21): enable the
	// EXT connector and probe for an ILI9341 or ST7796. When
	// one answers, it becomes the selected display (and the
	// internal backlight goes dark, stage 22); otherwise the
	// internal panel stays selected and nothing about the
	// boot changes.
	ExtLcdInit ();

	// Re-assert the backlights for whichever display the
	// boot probe selected (stage 26): if the M5IOE1
	// firmware's one-time backlight init landed after
	// LcdInit()/ExtLcdInit() wrote the duty, this puts it
	// back in agreement with the selection before BASIC
	// starts. BacklightService() keeps it that way.
	ApplyBacklights ();

	// Internal matrix keyboard (stage 3). Same policy: a
	// missing or silent TCA8418 never blocks BASIC.
	TcaInit ();

	// Sound (stage 8): ES8389 codec, I2S stream, speaker amp.
	// Same policy again: any failure is logged inside and
	// BASIC runs on, silent.
	SoundInit ();

	plat_set_fb (m_FrameBuffer.GetBuffer (), m_FrameBuffer.GetWidth (),
		     m_FrameBuffer.GetHeight (), m_FrameBuffer.GetPitch ());

	ijb_run ();	// returns only when a reboot was requested

	return ShutdownReboot;
}

boolean CKernel::Service (void)
{
	// This must be called from TASK_LEVEL to update the tree of
	// connected USB devices.
	boolean bUpdated = m_USBHCI.UpdatePlugAndPlay ();

	if (bUpdated && m_pKeyboard == 0)
	{
		m_pKeyboard = (CUSBKeyboardDevice *) m_DeviceNameService.GetDevice ("ukbd1", FALSE);
		if (m_pKeyboard != 0)
		{
			m_pKeyboard->RegisterRemovedHandler (KeyboardRemovedHandler);
			// Raw mode: this side only records reports; the
			// BASIC key conversion (Pico-port tables,
			// function keys, caps/kana semantics, auto-repeat)
			// happens on the BASIC side at task level.
			m_pKeyboard->RegisterKeyStatusHandlerRaw (KeyStatusHandlerRaw,
								  FALSE, this);
			m_nLastLEDStatus = -1;
			m_Logger.Write (FromKernel, LogNotice, "USB keyboard attached");
		}
	}

	if (m_bReportPending)
	{
		unsigned char ucModifiers = m_ucReportModifiers;
		unsigned char ucKeys[6];
		for (int i = 0; i < 6; i++)
		{
			ucKeys[i] = m_ucReportKeys[i];
		}
		m_bReportPending = FALSE;

		ijb_key_report (ucModifiers, ucKeys);
	}

	// Internal matrix keyboard FIFO drain (stage 3, rate
	// limited inside TcaPoll()).
	TcaPoll ();

	// Internal backlight self-healing (stage 26): once a
	// second, read the PWM3 duty back and correct it if
	// it disagrees with the selected display.
	BacklightService ();

	// Sound PCM pump (stage 8): keep the I2S queue topped up
	// with the BASIC side's synth output. No-op when the
	// sound init failed.
	SoundService ();

	// 60 Hz tick dispatch (frames, psg_tick, key repeat, render
	// on the BASIC side). Catch-up is capped so a long stall
	// cannot spiral.
	unsigned nNow = CTimer::GetClockTicks ();
	if (!m_bTickStarted)
	{
		m_nNextTick = nNow + 16667;
		m_bTickStarted = TRUE;
	}
	else
	{
		for (int nCount = 0; (int) (nNow - m_nNextTick) >= 0; nCount++)
		{
			if (nCount >= 4)
			{
				m_nNextTick = nNow + 16667;
				break;
			}
			ijb_tick_60hz ();
			m_nNextTick += 16667;
		}
	}

	if (m_pKeyboard != 0)
	{
		int nLEDStatus = ijb_led_status ();
		if (nLEDStatus != m_nLastLEDStatus)
		{
			// SetLEDs() must not be called in interrupt context;
			// Service() runs at task level.
			if (m_pKeyboard->SetLEDs ((u8) nLEDStatus))
			{
				m_nLastLEDStatus = nLEDStatus;
			}
		}
	}

	return m_bRebootRequest;
}

void CKernel::RequestReboot (void)
{
	m_bRebootRequest = TRUE;
}

void CKernel::KeyStatusHandlerRaw (unsigned char ucModifiers,
				   const unsigned char RawKeys[6],
				   void *pArg)
{
	CKernel *pThis = (CKernel *) pArg;
	assert (pThis != 0);

	// Ctrl+Alt+Del requests a reboot (as in Circle sample 08's
	// cooked-mode shutdown handler).
	if ((ucModifiers & 0x11) != 0 && (ucModifiers & 0x44) != 0)
	{
		for (int i = 0; i < 6; i++)
		{
			if (RawKeys[i] == 0x4C)	// Delete (forward)
			{
				pThis->m_bRebootRequest = TRUE;
			}
		}
	}

	pThis->m_ucReportModifiers = ucModifiers;
	for (int i = 0; i < 6; i++)
	{
		pThis->m_ucReportKeys[i] = RawKeys[i];
	}
	pThis->m_bReportPending = TRUE;
}

void CKernel::KeyboardRemovedHandler (CDevice *pDevice, void *pContext)
{
	assert (s_pThis != 0);
	s_pThis->m_pKeyboard = 0;
}

// ----------------------------------------------------------------
// plat_bridge.h implementations (called from ijb.cpp)
// ----------------------------------------------------------------

int plat_service (void)
{
	assert (s_pBridgeKernel != 0);
	return s_pBridgeKernel->Service () ? 1 : 0;
}

unsigned long plat_time_us (void)
{
	return CTimer::GetClockTicks ();
}

// ----------------------------------------------------------------
// Stage 32: microphone capture (chibi LISTEN). The 16 kHz ring is
// filled from the DMA RX callback (PutChunk in CPZSoundDevice);
// these entry points drain it in task context.
// ----------------------------------------------------------------

int plat_mic_start (void)
{
	return s_pBridgeKernel != 0 && s_pBridgeKernel->MicStart () ? 1 : 0;
}

void plat_mic_stop (void)
{
	if (s_pBridgeKernel != 0)
	{
		s_pBridgeKernel->MicStop ();
	}
}

// Read up to maxsamples 16 kHz mono samples into data.
// Returns the sample count (may be 0 while no speech arrived).
int plat_mic_read (short *pData, int nMaxSamples)
{
	if (pData == 0 || nMaxSamples <= 0)
	{
		return 0;
	}

	int nCount = 0;
	while (nCount < nMaxSamples && s_MicTail != s_MicHead)
	{
		pData[nCount++] = s_MicRing[s_MicTail & (MIC_RING_SAMPLES-1)];
		s_MicTail++;
	}
	return nCount;
}

// Samples currently buffered (16 kHz).
int plat_mic_level (void)
{
	return (int) (s_MicHead - s_MicTail);
}

// 1 while a capture is running (plat_mic_start without stop).
int plat_mic_active (void)
{
	return s_MicActive;
}

void plat_request_reboot (void)
{
	if (s_pBridgeKernel != 0)
	{
		s_pBridgeKernel->RequestReboot ();
	}
}

int plat_lcd_ready (void)
{
	return s_pBridgeKernel != 0 && s_pBridgeKernel->LcdReady () ? 1 : 0;
}

void plat_lcd_blit (int x, int y, int w, int h,
		    const unsigned short *pixels)
{
	if (s_pBridgeKernel != 0)
	{
		s_pBridgeKernel->LcdBlit (x, y, w, h, (const u16 *) pixels);
	}
}

int plat_display_set_target (int target)
{
	return s_pBridgeKernel != 0
	    && s_pBridgeKernel->DisplaySetTarget (target) ? 1 : 0;
}

int plat_display_target (void)
{
	return s_pBridgeKernel != 0
	     ? s_pBridgeKernel->DisplayTarget () : 0;
}

int plat_lcd_panel_w (void)
{
	return s_pBridgeKernel != 0
	     ? s_pBridgeKernel->LcdPanelWidth () : 320;
}

int plat_lcd_panel_h (void)
{
	return s_pBridgeKernel != 0
	     ? s_pBridgeKernel->LcdPanelHeight () : 170;
}

int plat_ext_io_out (int port, int st)
{
	return s_pBridgeKernel != 0
	    && s_pBridgeKernel->ExtIoOut (port, st) ? 1 : 0;
}

int plat_ext_io_out_all (int bits)
{
	return s_pBridgeKernel != 0
	    && s_pBridgeKernel->ExtIoOutAll (bits) ? 1 : 0;
}

int plat_ext_io_in (void)
{
	return s_pBridgeKernel != 0 ? s_pBridgeKernel->ExtIoIn () : 0;
}

void plat_ext_io_reset (void)
{
	if (s_pBridgeKernel != 0)
	{
		s_pBridgeKernel->ExtIoReset ();
	}
}

void plat_matrix_led (int led, int mode)
{
	if (s_pBridgeKernel != 0)
	{
		s_pBridgeKernel->MatrixLed (led, mode);
	}
}

void plat_grove_set_mode (int i2c)
{
	if (s_pBridgeKernel != 0)
	{
		s_pBridgeKernel->GroveSetMode (i2c ? TRUE : FALSE);
	}
}

void plat_i2c_set_clock (unsigned hz)
{
	if (s_pBridgeKernel != 0)
	{
		s_pBridgeKernel->I2cSetClock (hz);
	}
}

int plat_i2c_write (unsigned addr, const unsigned char *data,
		    unsigned len)
{
	if (s_pBridgeKernel == 0)
	{
		return -1;
	}

	int nResult = s_pBridgeKernel->I2cWrite ((u8) addr, data, len);
	return nResult == (int) len ? nResult : -1;
}

int plat_i2c_read (unsigned addr, unsigned char *data, unsigned len)
{
	if (s_pBridgeKernel == 0)
	{
		return -1;
	}

	int nResult = s_pBridgeKernel->I2cRead ((u8) addr, data, len);
	return nResult == (int) len ? nResult : -1;
}

int plat_i2c_write_read (unsigned addr, const unsigned char *wdata,
			 unsigned wlen, unsigned char *rdata,
			 unsigned rlen)
{
	if (s_pBridgeKernel == 0)
	{
		return -1;
	}

	int nResult = s_pBridgeKernel->I2cWriteRead ((u8) addr, wdata,
						     wlen, rdata, rlen);
	return nResult == (int) rlen ? 0 : -1;
}

void plat_uart_set_baud (unsigned baud)
{
	if (s_pBridgeKernel != 0)
	{
		s_pBridgeKernel->GroveUartSetBaud (baud);
	}
}

int plat_uart_read (void)
{
	if (s_pBridgeKernel == 0)
	{
		return -1;
	}

	return s_pBridgeKernel->GroveUartRead ();
}

void plat_uart_write (unsigned char c)
{
	if (s_pBridgeKernel != 0)
	{
		s_pBridgeKernel->GroveUartWrite (c);
	}
}

int plat_sd_prepare (void)
{
	return s_pBridgeKernel != 0 && s_pBridgeKernel->SdEnsureMounted () ? 1 : 0;
}

int plat_sd_load (int slot, void *data, unsigned maxsize)
{
	if (s_pBridgeKernel == 0)
	{
		return -1;
	}

	return s_pBridgeKernel->SdReadSlot (slot, data, maxsize);
}

int plat_sd_save (int slot, const void *data, unsigned size)
{
	if (s_pBridgeKernel == 0)
	{
		return 1;
	}

	return s_pBridgeKernel->SdWriteSlot (slot, data, size) ? 0 : 1;
}

// Stage 32 (chibi engine): read a raw model file from the boot
// card. nRead bytes, or -1 on a missing file / card error.
int plat_sd_read_file (const char *pPath, void *pData, unsigned nMaxSize)
{
	if (s_pBridgeKernel == 0)
	{
		return -1;
	}

	return s_pBridgeKernel->SdReadFile (pPath, pData, nMaxSize);
}

int plat_kbd_config_load (void)
{
	if (s_pBridgeKernel == 0)
	{
		return -1;
	}

	return s_pBridgeKernel->SdReadKbdConfig ();
}

int plat_kbd_config_save (int mode)
{
	if (s_pBridgeKernel == 0)
	{
		return 1;
	}

	return s_pBridgeKernel->SdWriteKbdConfig (mode) ? 0 : 1;
}

int plat_battery_percent (void)
{
	if (s_pBridgeKernel == 0)
	{
		return -1;
	}

	return s_pBridgeKernel->BatteryPercent ();
}
