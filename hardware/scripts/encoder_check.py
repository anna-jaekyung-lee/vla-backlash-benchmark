"""Check the MT6835 + Pico before using the rig.

Usage: python encoder_check.py --port /dev/tty.usbmodemXXXX   (Linux: /dev/ttyACM0, Windows: COM5)

1. Reads 300 samples with the rotor still: noise, read rate, status bits (weak field means the
   magnet is too far or off-axis), and which CRC initial value matches.
2. Then shows the live angle for 15 s: turn the rotor by hand and check that it follows smoothly
   and that one full turn reads 360 degrees.
"""
import argparse
import time

import numpy as np

from rig_io import Encoder, crc8, describe_enc_status

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--live-seconds", type=float, default=15)
a = ap.parse_args()

enc = Encoder(a.port)
print("connected:", enc.ident)
deg, status, crc0, crcF = [], [], 0, 0
t0 = time.perf_counter()
for _ in range(300):
    e = enc.read()
    b = bytes.fromhex(e["enc_bytes"])
    crc0 += b[3] == crc8(b[:3], 0x00)
    crcF += b[3] == crc8(b[:3], 0xFF)
    deg.append(e["enc_deg"]); status.append(e["enc_status"])
dt = (time.perf_counter() - t0) / 300
deg = np.degrees(np.unwrap(np.radians(deg)))
st = np.bitwise_or.reduce(np.array(status))
print(f"read time {dt * 1e3:.2f} ms per sample ({1 / dt:.0f} Hz)")
print(f"angle {deg.mean() % 360:.4f} deg, noise SD {deg.std() * 3600:.1f} arcsec ({deg.std():.5f} deg)")
print(f"status bits seen: {st:03b} -> {', '.join(describe_enc_status(st))}")
print(f"CRC matches: init 0x00 {crc0}/300, init 0xFF {crcF}/300"
      + ("  (neither matches: check wiring / SPI mode)" if max(crc0, crcF) < 290 else ""))
if st & 0b010:
    print("WEAK FIELD: lower the air gap (thinner spacers) or check the magnet is diametrically magnetized "
          "and centred under the chip.")

print(f"\nlive angle for {a.live_seconds:.0f} s: turn the rotor by hand (Ctrl+C to stop)")
start = None
total = 0.0
prev = None
try:
    t_end = time.perf_counter() + a.live_seconds
    while time.perf_counter() < t_end:
        e = enc.read()
        if prev is not None:
            d = (e["enc_deg"] - prev + 180) % 360 - 180
            total += d
        prev = e["enc_deg"]
        print(f"\r  angle {e['enc_deg']:8.3f} deg   turned {total:9.2f} deg   status {e['enc_status']:03b}   ", end="")
        time.sleep(0.02)
except KeyboardInterrupt:
    pass
print()
enc.close()
