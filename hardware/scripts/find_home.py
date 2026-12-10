"""Record the servo position where a driver dog points at the home mark on the collar.

Do this with the rotor OFF, after the driver is screwed to the horn, once per servo
(and again whenever the driver is re-screwed to the horn).

Usage: python find_home.py --port /dev/ttyUSB0 --id 1 [--baud 1000000]

The torque is switched off. Turn the horn by hand until one dog is centred on the small
notch in the collar rim (+x side), then press Enter. The position is saved to
hardware/data/rig_config.json and used as "0 degrees" by every trial.
"""
import argparse
import json
import os
import sys
import threading

from dxl_common import open_port, read, write

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "..", "data", "rig_config.json")

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--id", type=int, required=True)
ap.add_argument("--baud", type=int, default=1_000_000)
a = ap.parse_args()

ph, pk = open_port(a.port, a.baud)
mode, _ = read(ph, pk, a.id, "operating_mode")
if mode != 4:
    sys.exit(f"servo {a.id} is in mode {mode}; run dxl_configure.py first")
write(ph, pk, a.id, "torque_enable", 0)

done = threading.Event()
threading.Thread(target=lambda: (input(), done.set()), daemon=True).start()
print("Torque is off. Turn the horn until a dog is centred on the collar notch, then press Enter.")
pos = 0
while not done.is_set():
    pos, _ = read(ph, pk, a.id, "present_position")
    print(f"\r  position {pos:7d} counts ({pos * 360 / 4096:8.2f} deg)   ", end="", flush=True)
    done.wait(0.05)
print()
ph.closePort()

cfg = {"home_counts": {}}
if os.path.exists(CONFIG):
    with open(CONFIG) as f:
        cfg = json.load(f)
cfg.setdefault("home_counts", {})[str(a.id)] = pos
os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
with open(CONFIG, "w") as f:
    json.dump(cfg, f, indent=2)
print(f"saved home for servo {a.id}: {pos} counts -> {os.path.relpath(CONFIG)}")
