"""Find every DYNAMIXEL on the bus.
Usage: python dxl_scan.py --port /dev/ttyUSB0            (tries 57600 only, the factory default)
       python dxl_scan.py --port /dev/ttyUSB0 --all-bauds  (every baud; takes about a minute)
       python dxl_scan.py --port /dev/ttyUSB0 --all-bauds --max-id 10   (quick: IDs 0-10 only)
If nothing is found at any baud, check wiring before anything else: a single loose
JST connector in the daisy chain hides every servo after it."""
import argparse
from dxl_common import open_port, BAUD_CODES, COMM_SUCCESS

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--baud", type=int, default=57600)
ap.add_argument("--all-bauds", action="store_true")
ap.add_argument("--max-id", type=int, default=252, help="highest ID to ping (lower = faster)")
a = ap.parse_args()

bauds = list(BAUD_CODES.values()) if a.all_bauds else [a.baud]
found = 0
for baud in bauds:
    print(f"baud {baud:>8}: pinging IDs 0-{a.max_id} ...", flush=True)
    ph, pk = open_port(a.port, baud)
    for dxl_id in range(0, a.max_id + 1):
        model, res, err = pk.ping(ph, dxl_id)
        if res == COMM_SUCCESS:
            found += 1
            print(f"   found: baud {baud:>8}  id {dxl_id:>3}  model {model}" + (f"  (error byte {err:#04x})" if err else ""))
    ph.closePort()
print(f"{found} servo(s) found")
if not found:
    print("nothing answered. Check: 5 V supply on the power hub (each servo's LED blinks once at power-on), "
          "servo cable in the U2D2's 3-pin TTL port, every connector in the chain fully seated.")
