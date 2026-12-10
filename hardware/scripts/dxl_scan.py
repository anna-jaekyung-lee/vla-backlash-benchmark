"""Find every DYNAMIXEL on the bus.
Usage: python dxl_scan.py --port /dev/ttyUSB0            (tries 57600 only, the factory default)
       python dxl_scan.py --port /dev/ttyUSB0 --all-bauds
If nothing is found at any baud, check wiring before anything else: a single loose
JST connector in the daisy chain hides every servo after it."""
import argparse
from dxl_common import open_port, BAUD_CODES, COMM_SUCCESS

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--baud", type=int, default=57600)
ap.add_argument("--all-bauds", action="store_true")
a = ap.parse_args()

bauds = list(BAUD_CODES.values()) if a.all_bauds else [a.baud]
found = 0
for baud in bauds:
    ph, pk = open_port(a.port, baud)
    for dxl_id in range(0, 253):
        model, res, err = pk.ping(ph, dxl_id)
        if res == COMM_SUCCESS:
            found += 1
            print(f"baud {baud:>8}  id {dxl_id:>3}  model {model}" + (f"  (error byte {err:#04x})" if err else ""))
    ph.closePort()
print(f"{found} servo(s) found")
