"""Print voltage, temperature, position, current and hardware-error flags.
Usage: python dxl_read_status.py --port /dev/ttyUSB0 --ids 1 2 3

Check this before every session. XL330 is rated 3.7-6.0 V; feed it 5 V.
A 12 V supply trips the 'input voltage' hardware error immediately (bit 0)
and risks damaging the servo."""
import argparse
from dxl_common import open_port, read, decode_hw_error

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--baud", type=int, default=57600)
ap.add_argument("--ids", type=int, nargs="+", default=[1])
a = ap.parse_args()

ph, pk = open_port(a.port, a.baud)
for i in a.ids:
    try:
        v, _ = read(ph, pk, i, "present_input_voltage")
        t, _ = read(ph, pk, i, "present_temperature")
        pos, _ = read(ph, pk, i, "present_position")
        cur, _ = read(ph, pk, i, "present_current")
        hw, _ = read(ph, pk, i, "hardware_error")
    except IOError as e:
        print(f"id {i}: {e}"); continue
    warn = "  <-- OUTSIDE 3.7-6.0 V" if not 3.7 <= v / 10 <= 6.0 else ""
    print(f"id {i}: {v/10:.1f} V{warn} | {t} C | pos {pos} ({pos*360/4096:.1f} deg) | "
          f"current {cur} mA | hw_error {hw:#010b} -> {', '.join(decode_hw_error(hw))}")
ph.closePort()
