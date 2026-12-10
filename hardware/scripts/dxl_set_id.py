"""Change one servo's ID. Connect ONLY that servo (all new XL330s ship as ID 1).
Usage: python dxl_set_id.py --port /dev/ttyUSB0 --old 1 --new 2

The servo may not answer the write with a status packet ("There is no status packet!")
because it switches to the new ID mid-transaction. Re-run dxl_scan.py to confirm."""
import argparse, time
from dxl_common import open_port, write, COMM_SUCCESS

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--baud", type=int, default=57600)
ap.add_argument("--old", type=int, required=True)
ap.add_argument("--new", type=int, required=True)
a = ap.parse_args()

ph, pk = open_port(a.port, a.baud)
write(ph, pk, a.old, "torque_enable", 0)          # EEPROM is write-protected while torque is on
res, err = write(ph, pk, a.old, "id", a.new)
print("write:", pk.getTxRxResult(res) if res != COMM_SUCCESS else "ok", f"(error byte {err:#04x})" if err else "")
time.sleep(0.1)
_, res, _ = pk.ping(ph, a.new)
print(f"ID {a.new} responds" if res == COMM_SUCCESS else f"ID {a.new} not responding yet -> run dxl_scan.py")
ph.closePort()
