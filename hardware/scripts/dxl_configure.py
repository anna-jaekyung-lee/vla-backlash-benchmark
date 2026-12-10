"""One-time setup of a servo for the rig: extended-position mode, no return delay, 1 Mbps.
Connect ONE servo. Run once per servo (settings are stored in the servo's EEPROM).

Usage: python dxl_configure.py --port /dev/ttyUSB0 --id 1 [--from-baud 57600]

What it sets
  operating mode 4 (extended position): goal positions are not limited to one turn,
                                       so trials never wrap at 0/360 degrees
  return delay time 0:                 the servo answers immediately (default waits 500 us)
  baud rate 1 Mbps:                    ~20x faster than the 57600 default; needed for 100 Hz logging
"""
import argparse, time
from dxl_common import open_port, read, write, BAUD_CODES, OPERATING_MODES, COMM_SUCCESS

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--id", type=int, required=True)
ap.add_argument("--from-baud", type=int, default=57600, help="the servo's current baud rate")
ap.add_argument("--to-baud-code", type=int, default=3, choices=sorted(BAUD_CODES), help="3 = 1 Mbps")
a = ap.parse_args()

ph, pk = open_port(a.port, a.from_baud)
_, res, _ = pk.ping(ph, a.id)
if res != COMM_SUCCESS:
    raise SystemExit(f"ID {a.id} does not answer at {a.from_baud} baud. Run dxl_scan.py --all-bauds first.")

write(ph, pk, a.id, "torque_enable", 0)
write(ph, pk, a.id, "operating_mode", 4)
write(ph, pk, a.id, "return_delay_time", 0)
mode, _ = read(ph, pk, a.id, "operating_mode")
rdt, _ = read(ph, pk, a.id, "return_delay_time")
print(f"operating mode -> {mode} ({OPERATING_MODES.get(mode)}), return delay -> {rdt}")

write(ph, pk, a.id, "baud_rate", a.to_baud_code)        # the servo switches baud right after this
ph.closePort()
time.sleep(0.2)
new_baud = BAUD_CODES[a.to_baud_code]
ph, pk = open_port(a.port, new_baud)
_, res, _ = pk.ping(ph, a.id)
print(f"ID {a.id} answers at {new_baud} baud" if res == COMM_SUCCESS
      else f"ID {a.id} does not answer at {new_baud} yet; run dxl_scan.py --all-bauds")
ph.closePort()
print("Use --baud", new_baud, "in every other script from now on.")
