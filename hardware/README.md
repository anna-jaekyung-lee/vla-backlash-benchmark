# Hardware: single-joint backlash rig (v2)

A printed rig that puts **known, swappable backlash** between a DYNAMIXEL XL330 servo and a
load disk of known inertia, and measures the load side with an independent magnetic encoder.
It is built to run the pre-registered experiments in [`protocols.md`](protocols.md):

- **H1**: does the rig produce the backlash it was designed for, repeatably, on every servo?
- **H3**: at fixed backlash and matched motion vigor, does the number of direction reversals
  on its own degrade transmission fidelity? (The simulation could not separate the two.)
- **H2** ([`protocol-h2.md`](protocol-h2.md)): does the simulation's transmission model, with or
  without friction, predict the rig? Tested on chirps, fast triangles and recorded policy motion.

> **Status (Dec 2026): designed and tested in simulation; not yet printed.**
> Every script runs against a simulated rig (`--sim`) and the analysis recovers known backlash
> from simulated trials (`pytest hardware/tests`). Nothing has been printed or measured yet.

![assembly preview](cad/assembly_preview.png)

## How it works

The servo stands horn-up in a printed base. A **driver** with two 20° dogs is screwed to the
horn. A **rotor** sits over it in a printed collar; underneath it has four pairs of notches,
each wider than the dogs by a different amount. That extra width is the backlash: the driver
turns through it before it picks up the rotor in either direction. One rotor gives four levels:
lift it, turn it 45°, drop it back.

| Level | Dots on rotor | Target free play | Simulation equivalent |
|---|---|---|---|
| L0 | 1 | 0.4° | tight reference |
| L1 | 2 | 1.15° | 0.02 rad |
| L2 | 3 | 2.86° | 0.05 rad |
| L3 | 4 | 5.73° | 0.10 rad |

Printed parts are only accurate to a few tenths of a degree here, so these are targets. H1
measures the real free play of every level on every servo, and that measured value is what
gets reported.

The rotor's outer disk has eight pockets for **M8 nuts**: with them the load inertia roughly
doubles, without them it's the bare printed disk. A **magnet cap** on the rotor's axis carries
the encoder magnet. The **MT6835 encoder** board hangs chip-down from a **deck** on four columns,
reads the rotor angle, and a **Raspberry Pi Pico** passes the reading to the PC over USB. The
servo's own encoder reads the horn side, so the difference between the two is the motion lost
in the coupling.

## Shopping list

Full list with prices and search terms: [`BOM.csv`](BOM.csv). What you still need to buy:

| Item | Qty | Notes |
|---|---|---|
| Raspberry Pi Pico **H** (headers soldered) | 1 | ~8,000-10,000 won; Pico 2 H or Pico W also work |
| Micro-USB **data** cable | 1 | charge-only cables don't show up as a port |
| Jumper wires, female-female, 20 cm | 10 | 6 used |
| M3 bolt + nut assortment (pan head, 6-20 mm) | 1 kit | 4× M3×10 (clamp plate), 4× M3×12 (deck), 4× M3×16 + 4 nuts (encoder board) |
| M2×5 self-tapping screws | 4 more | 8 in total: 4 driver→horn, 4 Pico→base |
| M8 hex nuts (steel, 13 mm across flats) | 8 | hardware store; ~5 g each |
| Instant glue (CA) | 1 | magnet into cap, cap into rotor |
| Pin header strip | 1 | only if your encoder board has bare pads |

Borrow from school: digital calipers, a multimeter, a soldering iron (only for headers), and a
0.1 g scale (a kitchen scale works).

## Step 0: software, before anything arrives

```bash
pip install -r requirements.txt         # from the repo root; includes dynamixel-sdk and pyserial
pytest hardware/tests                    # 9 tests, all against the simulated rig
cd hardware/scripts
python run_plan.py h1 --servo-id 1 --session S1 --sim     # a full H1 session, simulated
python ../analysis/analyze_rig.py ../data/sim_dryrun ../data/sim_dryrun/results
```

The last command writes a report with tables and plots. Real runs produce exactly the same
files, from `hardware/data/raw/`. Simulated runs go to `hardware/data/sim_dryrun/` so they never
mix with real data (that folder is ignored by git).

## Step 1: measure, then print the coupons

When the encoder board arrives, measure these with calipers and change the values at the top of
[`cad/make_rig.py`](cad/make_rig.py) if they differ. Or send them to me and I'll regenerate the files.

| What | Default | Parameter |
|---|---|---|
| magnet diameter × thickness | 6 × 2.5 mm | `MAG_D`, `MAG_T` |
| encoder board thickness | 1.6 mm | `PCB_T` |
| encoder board mounting hole diameter and spacing | (M3 slots fit most) | board screws in the BOM |
| horn: raised centre / screw head under the driver | ⌀9 × 2 mm | `HUB_D`, `HUB_H` |

Then print **`0_fit_coupons.stl`** (about 40 minutes, ~20 g) and check:

1. **Servo slice**: the servo slides in with light resistance and doesn't rattle. Too tight or
   loose → change `FIT` (0.25 mm per side) by ±0.1.
2. **Driver slice**: sits flat on the horn, and the four holes line up with the horn's holes.
   If it rocks, the hub relief is too small → raise `HUB_D` / `HUB_H`.
3. **Collar ring + rotor ring**: the small ring turns freely inside the big one without visible
   wobble.
4. **Magnet block and cap**: the magnet presses into its pocket; the cap's peg fits the socket
   snugly.
5. **Pilot holes**: drive an M3 screw into the 1-, 2- and 3-dot holes. Use the smallest one that
   doesn't crack the plastic or need force → `M3_PILOT` (2.6 mm is the 2-dot hole). Same for M2.
6. **Notch gauge**: push the tab into the slots, from 1 dot (no extra clearance) to 5 dots
   (+0.20 mm per side). Find the first slot it drops into without force. Set `NOTCH_COMP` to that
   slot's clearance (1 dot = 0.00, 2 = 0.05, 3 = 0.10, 4 = 0.15, 5 = 0.20 mm). This matters most for
   L0: if slots print narrow, the tight level won't fit at all.

Regenerate and check the geometry:

```bash
cd hardware/cad
pip install manifold3d trimesh
python make_rig.py          # rewrites stl/ and prints a self-check; it must end with PASSED
python render_preview.py    # optional: new assembly_preview.png
```

## Step 2: print the parts

PLA, 0.2 mm layers, no supports for any part.

| File | Orientation on the bed | Settings | Time (rough) |
|---|---|---|---|
| `1_base.stl` | as is (columns up) | 3 walls, 25% infill | 5-6 h |
| `2_clamp_plate.stl` | as is (collar up) | 3 walls, 30% | 40 min |
| `3_driver.stl` | upside down (screw counterbores on the bed) | **100% infill** | 15 min |
| `4_rotor_load.stl` | upside down (nut-pocket face on the bed) | 5 walls, 40% | 2 h |
| `5_magnet_cap.stl` | head down (magnet pocket on the bed) | 100% | 10 min |
| `6_encoder_deck.stl` | as is | 3 walls, 30% | 1 h |
| `7_spacers.stl` | as is | 100% | 15 min |

The driver's dogs and the rotor's notch walls are the contact surfaces whose clearance *is* the
experiment, so those two parts get solid walls. Remove any brim or elephant's foot from the
notch edges and dog faces (a light pass with a file), but don't sand the notch flanks
themselves.

## Step 3: assemble

1. **Servo.** Plug its cable in first (the connectors are on the sides near the bottom), then
   drop the servo into the base horn-up, cables out the open sides.
2. **Clamp plate.** 4× M3×10 into the cradle. Snug, not tight: PLA threads strip easily.
3. **Driver.** 4× M2×5 self-tapping into the horn. Never longer than 5 mm: the horn holes are 3 mm deep.
4. **Magnet.** Glue the magnet into the cap (a small drop of CA; diametric magnets work in any
   rotation). Glue the cap into the rotor's centre socket; press it straight on a flat surface
   while the glue sets.
5. **Nuts.** Drop the 8 M8 nuts into the disk pockets. They sit by gravity, so don't glue them:
   the unloaded condition takes them out.
6. **Encoder board.**
   - Find the chip's centre (measure from two board edges on the chip side) and draw a small
     crosshair at the same spot on the **back** of the board.
   - Mount the board chip-down under the deck. Each M3×16 goes in from the chip side, so the
     head sits under the board: through the board, a 4 mm spacer, the deck slot, and a nut on
     top of the deck. Heads below the board stay 4 mm clear of the spinning disk.
   - After mounting, turn the rotor by hand. Nothing may touch.
   - Look down through the deck's centre hole and slide the board until the crosshair is
     centred; the grooves on top of the deck help. Then tighten.
   - The magnet should sit within 0.3 mm of the chip's axis (datasheet).
7. **Pico.** 4× M2×5 onto the pads at the front edge of the base.
8. **Rotor and deck** go on at step 4 of the bring-up below, after the home position is set.

Air gap: with the 4 mm spacers the magnet-to-chip gap is 2.0 mm (datasheet range 1.0-3.0 mm).
A thicker spacer lowers the board: 4.5 mm gives a 1.5 mm gap and 5 mm gives 1.0 mm, if the encoder
reports a weak field. 3.5 and 3 mm give 2.5 and 3.0 mm. Never use anything thicker than 5 mm.

## Step 4: wiring

| Encoder board pin | Pico pin (physical number) |
|---|---|
| VCC / 3V3 | 3V3(OUT) (36) |
| GND | GND (38) |
| SCK / CLK | GP18 (24) |
| MOSI / SDI / DI | GP19 (25) |
| MISO / SDO / DO | GP16 (21) |
| CSN / CS | GP17 (22) |

The MT6835 runs on 3.3-5 V; take power from the Pico's 3V3(OUT), not from the servo supply.
Servo bus: U2D2 → power hub → XL330, with the **5 V** adapter on the hub. Check the adapter with a
multimeter before connecting anything.

## Step 5: bring-up checklist

Each check must pass before the next. Ports look like `/dev/tty.usbserial-…` (U2D2) and
`/dev/tty.usbmodem…` (Pico) on a Mac, `/dev/ttyUSB0` / `/dev/ttyACM0` on Linux, and `COM…`
on Windows (Device Manager).

1. **Pico firmware.** Hold BOOTSEL while plugging the Pico in. Drag the MicroPython `.uf2` for your
   board (micropython.org → Raspberry Pi Pico / Pico 2) onto the drive that appears. Copy
   [`firmware/pico_mt6835/main.py`](firmware/pico_mt6835/main.py) to the Pico as `main.py`
   (Thonny: File → Save as → Raspberry Pi Pico; or `pip install mpremote` and
   `mpremote cp main.py :main.py`). Unplug and replug it. Close Thonny afterwards, because it
   holds the port.
2. **Encoder.** `python encoder_check.py --port <pico port>`. Pass: noise SD below 0.01°,
   no weak-field bit, CRC matching 300/300 with one of the two initial values, and one full turn
   of the rotor by hand reads 360° ± 1°.
3. **Servo.**
   - `python dxl_scan.py --port <u2d2 port>`.
   - `python dxl_configure.py --port <u2d2 port> --id 1` (extended-position mode, 1 Mbps; once per
     servo).
   - `python dxl_read_status.py --port <u2d2 port> --baud 1000000 --ids 1`. Pass: 4.8-5.2 V,
     `hw_error` 0.
4. **Home.** Rotor off: `python find_home.py --port <u2d2 port> --id 1`, then turn the horn until a
   dog is centred on the notch in the collar rim and press Enter. Then put the rotor on with the
   level's dots at that notch, and the deck on its columns (4× M3×12).
5. **First trial.**
   ```bash
   python run_trial.py --servo-port <u2d2> --encoder-port <pico> --servo-id 1 --level L3 \
       --session S0 --profile char --note "bring-up"
   python ../analysis/analyze_rig.py
   ```
   Pass:
   - The encoder/servo scale is 0.95-1.05 (no warning in the report).
   - L3 free play comes out somewhere near 5-7°.
   - The loop median printed by `run_trial` is at most ~12 ms.
   
   If the loop is slow, lower the U2D2 latency timer:
   - **Windows:** Device Manager → the U2D2's COM port → Port Settings → Advanced → Latency Timer = 1.
   - **Linux:** the script prints the command to run.
   - **macOS:** if it stays slow, run with `--rate 50`.

   Session `S0` is for bring-up only; the analysis keeps it apart.

## Step 6: run the experiments

Follow [`protocols.md`](protocols.md). It was pushed to GitHub before any data was collected;
the commit timestamp is the pre-registration. `run_plan.py` runs each block in the
pre-registered randomized order, tells you when to change the level, and resumes where it
stopped if interrupted.

```bash
# H1: each servo, two assembly sessions (take everything apart between S1 and S2)
python run_plan.py h1 --servo-id 1 --session S1 --servo-port <u2d2> --encoder-port <pico>
python run_plan.py h1 --servo-id 1 --session S2 --servo-port <u2d2> --encoder-port <pico>
#   ... same for servo 2 and 3 (move the driver to the next servo's horn, re-run find_home)

# H3: each servo, level L2, 8 nuts, 30 trials, randomized
python run_plan.py h3 --servo-id 1 --session S1 --servo-port <u2d2> --encoder-port <pico>

python ../analysis/analyze_rig.py          # -> hardware/data/results/report.md + plots
```

Time: H1 is about 10 minutes of trials per session plus level changes; H3 is about 20 minutes per
servo. Everything lands in `hardware/data/raw/` as one CSV (every sample) and one JSON
(settings, pre-checks, loop timing, git commit) per trial. Commit and push the raw data as you go.

## Lessons learned so far

- DYNAMIXEL horns are series-specific: HNX430-N102 is for XL430/XC430; the XL330 needs HNX330-N102.
- The servos were first powered from a 12 V adapter. `dxl_read_status.py` showed 11.9-12.0 V and
  hardware-error bit 0 (input voltage) on all three; they were moved to 5 V before any damage.
- "0 servos found" at every baud rate was one connector not fully seated.
- The FPX330-H101 "hinge frame" set rotates with the horn; it is not a body mount. An earlier
  design put backlash in drilled FPX330 frames; the printed rotor replaced it (four levels, no drilling).
- v1 of this rig had no defined load and its encoder bridge sat where a load disk would need to
  turn; v2 moved the bridge outside the disk.

## Files

```
cad/make_rig.py          parametric CAD (all dimensions at the top) + geometry self-check
cad/stl/                 printable parts, regenerated by make_rig.py
cad/render_preview.py    assembly_preview.png
firmware/pico_mt6835/    main.py for the Pico (MicroPython)
scripts/                 dxl_scan / dxl_set_id / dxl_read_status / dxl_configure / find_home
                         encoder_check / run_trial / run_plan / rig_io (hardware + simulated rig) / profiles
                         replay (H2: recorded policy joint motion -> rig profiles)
analysis/analyze_rig.py  free play (H1), encoder linearity, H3 metrics and models, plots
analysis/fit_h2.py       H2a: the simulation's transmission model (with and without friction) against the rig
profiles/replay/         H2 policy replay profiles and their recorded sources
tests/                   pytest suite against the simulated rig
data/                    raw trials, rig_config.json (home positions), results/
protocols.md             pre-registered experiments (H1, H3)
protocol-h2.md           pre-registered H2: the simulation's transmission model against the rig
BOM.csv                  everything to buy or borrow
```

ROBOTIS drawings are not redistributed here. Servo dimensions are from the
[XL330-M288-T e-manual](https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/); encoder
parameters (SPI mode 3, burst read of registers 0x003-0x006, CRC-8 x⁸+x²+x+1, 1-3 mm air gap,
0.3 mm maximum off-axis offset) are from the MagnTek MT6835 datasheet.
