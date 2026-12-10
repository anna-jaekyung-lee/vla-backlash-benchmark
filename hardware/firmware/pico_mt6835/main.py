# MT6835 angle reader for Raspberry Pi Pico / Pico 2 (MicroPython).
#
# The PC sends one byte; the Pico answers with one text line.
#   'a' -> "<b0><b1><b2><b3> <ticks_us>\n"   four hex bytes from an SPI burst read of
#          registers 0x003-0x006 (ANGLE[20:13], ANGLE[12:5], ANGLE[4:0]+STATUS[2:0], CRC)
#          and the Pico's microsecond tick at the moment of the read
#   'i' -> "MT6835-reader v1\n"
# Decoding and the CRC check happen on the PC (hardware/scripts/rig_io.py).
#
# Wiring (Pico pin number in brackets):
#   encoder VCC/3V3 -> 3V3(OUT) [36]     encoder GND  -> GND [38]
#   encoder SCK/CLK -> GP18     [24]     encoder MOSI/SDI/DI -> GP19 [25]
#   encoder MISO/SDO/DO -> GP16 [21]     encoder CSN/CS      -> GP17 [22]
#
# Install: hold BOOTSEL while plugging the Pico in, drag the MicroPython .uf2 onto the
# RPI-RP2 drive, then copy this file to the Pico as main.py (Thonny, or `mpremote cp main.py :main.py`).
import sys
import time
from machine import Pin, SPI

SPI_HZ = 1_000_000           # datasheet allows ~15 MHz; 1 MHz is plenty and robust on jumper wires

spi = SPI(0, baudrate=SPI_HZ, polarity=1, phase=1, bits=8, firstbit=SPI.MSB,
          sck=Pin(18), mosi=Pin(19), miso=Pin(16))          # MT6835 uses SPI mode 3
cs = Pin(17, Pin.OUT, value=1)
try:
    led = Pin("LED", Pin.OUT)
except (TypeError, ValueError):
    led = Pin(25, Pin.OUT)

CMD = bytearray(b"\xA0\x03")  # command 1010 (burst read angle) + register address 0x003
buf = bytearray(4)


def burst_read():
    cs.value(0)
    spi.write(CMD)
    spi.readinto(buf, 0x00)
    cs.value(1)
    return buf


time.sleep_ms(100)            # MT6835 power-up time is 64 ms
stdin = sys.stdin.buffer if hasattr(sys.stdin, "buffer") else sys.stdin
n = 0
while True:
    c = stdin.read(1)
    if not c:
        continue
    c = c[0] if isinstance(c, (bytes, bytearray)) else ord(c)
    if c == 0x61:             # 'a'
        t = time.ticks_us()
        b = burst_read()
        sys.stdout.write("%02x%02x%02x%02x %d\n" % (b[0], b[1], b[2], b[3], t))
        n += 1
        if n % 50 == 0:
            led.toggle()      # blinks while the PC is reading
    elif c == 0x69:           # 'i'
        sys.stdout.write("MT6835-reader v1\n")
