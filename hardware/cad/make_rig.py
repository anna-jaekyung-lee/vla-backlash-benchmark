"""Printed single-joint backlash rig v2 for DYNAMIXEL XL330 + MT6835 encoder.

Run:      python3 make_rig.py        -> STLs in ./stl/, plus a geometry self-check
Requires: pip install manifold3d trimesh numpy
Units:    mm. z = horn axis (vertical). Origin: centre of the servo's back face,
          which stands on the base plate top (z = 0). Servo body:
          x in [-10, 10], y in [-24.5, 9.5] (horn axis 9.5 mm from the top edge), z in [0, 23].

Parts
  0_fit_coupons      print FIRST (~40 min): servo pocket, horn fit, collar/rotor fit,
                     magnet pocket, screw pilot holes. Adjust parameters below if needed.
  1_base             base plate + servo cradle + 4 bridge columns + Pico pads
  2_clamp_plate      holds the servo down; its collar is the rotor's bearing
  3_driver           screws to the horn (4x M2), two 20-degree dogs
  4_rotor_load       rotor with 4 backlash notch pairs and a load disk (8 pockets for M8 nuts)
  5_magnet_cap       carries the encoder magnet on the axis; glued into the rotor
  6_encoder_deck     holds the MT6835 board chip-down above the magnet
  7_spacers          board spacers, 4 each of 3/3.5/4/4.5/5 mm. Thicker spacer = board lower =
                     smaller air gap: 3.0/2.5/2.0/1.5/1.0 mm. Never thicker than 5 mm.

v2 changes from v1: load disk with removable steel nuts (known, adjustable inertia),
4-column bridge outside the disk so the rotor can turn freely, deck that lifts off on
locating bosses (repeatable air gap), separate magnet cap, Pico mounting pads,
air gap default 2.0 mm (MT6835 datasheet range 1.0-3.0 mm).
"""
import os, math
import numpy as np
import trimesh
from manifold3d import Manifold, CrossSection

# ======================= parameters to check / change =======================
FIT        = 0.25          # clearance per side around the servo body
MAG_D      = 6.0           # encoder magnet diameter  (MEASURE yours; datasheet recommends 10)
MAG_T      = 2.5           # encoder magnet thickness (MEASURE)
AIR_GAP    = 2.0           # magnet top -> chip surface (datasheet: 1.0-3.0 mm)
CHIP_H     = 1.2           # MT6835 TSSOP-16 package height (datasheet: 1.2 max)
PCB_T      = 1.6           # encoder board thickness (MEASURE)
SPACER     = 4.0           # spacer in the nominal stack (3-5 mm are printed; see 7_spacers)
HUB_D, HUB_H = 9.0, 2.0    # relief under the driver for the horn's raised centre / screw head
HORN_H     = 3.0           # horn top above the servo body (ROBOTIS drawing: 3). Preview only.
DOG_DEG    = 20.0          # angular width of each driver dog
LEVELS_DEG = [0.4, 1.15, 2.86, 5.73]   # designed free play: tight ref, 0.02, 0.05, 0.10 rad
NUT_AF, NUT_T = 13.0, 6.8  # M8 hex nut, ISO 4032 (across flats, thickness)
NOTCH_COMP = 0.05          # extra clearance per notch flank, mm: compensates slots printing narrow.
                           # Set from coupon (f): the smallest slot the tab drops into, in mm per side.
M3_PILOT, M2_PILOT = 2.6, 1.6   # self-tapping pilot hole diameters (tune with the coupon)
M3_CLEAR   = 3.4
# ============================================================================
SEG = 128
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "stl")
os.makedirs(OUT, exist_ok=True)


def cyl(r, h, z=0, x=0, y=0, seg=SEG):
    return Manifold.cylinder(h, r, r, seg).translate([x, y, z])


def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def wedge(r0, r1, a_mid, a_w, z0, z1, n=48):
    a = np.radians(np.linspace(a_mid - a_w / 2, a_mid + a_w / 2, n))
    pts = [(r1 * math.cos(t), r1 * math.sin(t)) for t in a] + \
          [(r0 * math.cos(t), r0 * math.sin(t)) for t in a[::-1]]
    return CrossSection([pts]).extrude(z1 - z0).translate([0, 0, z0])


def slot(r0, r1, ang, w, z0, z1):
    s = box(r0, r1, -w / 2, w / 2, z0, z1) + cyl(w / 2, z1 - z0, z0, r0) + cyl(w / 2, z1 - z0, z0, r1)
    return s.rotate([0, 0, ang])


def hexagon(af, h, z=0, x=0, y=0, rot=0):
    r = af / math.sqrt(3)                       # circumradius
    pts = [(r * math.cos(math.radians(60 * k + rot)), r * math.sin(math.radians(60 * k + rot))) for k in range(6)]
    return CrossSection([pts]).extrude(h).translate([x, y, z])


def to_trimesh(m):
    me = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(me.vert_properties)[:, :3], faces=np.asarray(me.tri_verts))


def save(m, name):
    t = to_trimesh(m)
    assert t.is_watertight, name
    t.export(os.path.join(OUT, name + ".stl"))
    print(f"  {name:18s} size {np.round(t.extents, 1)} mm   volume {t.volume / 1000:5.1f} cm3")
    return t


# ---------------------------- key heights ----------------------------------
SX, SY0, SY1, SZ = 10.0, -24.5, 9.5, 23.0          # servo envelope
WALL_H = SZ - 0.3                                   # cradle walls stop 0.3 below the servo top
WX = 24.0
YT0, YT1 = SY1 + FIT, 31.0
YB0, YB1 = -34.75, SY0 - FIT
PLATE_T = 2.4
ZP = SZ + PLATE_T                                   # clamp plate top = rotor seat
PLATE_SCREWS = [(20, 14), (-20, 14), (20, -29.75), (-20, -29.75)]

ROT_R, ROT_H, CAV_H, BORE_R = 18.0, 17.0, 10.0, 10.0
FL_R, FL_Z0 = 42.0, 8.0                             # load disk radius, its bottom above rotor seat
NUT_RING_R, N_NUTS, NUT_POCKET_D = 32.0, 8, 7.0
SOCKET_D, SOCKET_H = 8.2, 4.0                       # magnet-cap socket in the rotor top
CAP_HEAD_D, CAP_HEAD_H, CAP_PEG_D = 14.0, 4.0, 8.0
COL_IR, COL_OR, COL_H = ROT_R + 0.25, ROT_R + 2.25, 5.0

Z_ROT_TOP = ZP + ROT_H
Z_MAG_TOP = Z_ROT_TOP + CAP_HEAD_H
Z_CHIP = Z_MAG_TOP + AIR_GAP
Z_BOARD_BOT = Z_CHIP + CHIP_H
Z_DECK = Z_BOARD_BOT + PCB_T + SPACER                # deck underside = column top
DECK_T = 4.0
COLUMNS = [(50, 50), (-50, 50), (-50, -50), (50, -50)]
COL_W, BOSS_D, BOSS_H = 10.0, 6.0, 2.5
PICO_C = (0.0, -46.5)                               # Raspberry Pi Pico centre
PICO_HOLES = [(sx * 23.5, PICO_C[1] + sy * 5.7) for sx in (-1, 1) for sy in (-1, 1)]
BASE_HOLES = [(40, 55), (-40, 55), (40, -55), (-40, -55)]

print("building rig v2 ...")

# ---- 1. base: plate + cradle + columns + Pico pads -------------------------
base = box(-60, 60, -60, 60, -5, 0)
base += box(-WX, WX, YT0, YT1, 0, WALL_H) + box(-WX, WX, YB0, YB1, 0, WALL_H)
for s in (-1, 1):
    x0, x1 = sorted([s * (SX + FIT), s * WX])
    base += box(x0, x1, YT0 - 6, YT0, 0, WALL_H) + box(x0, x1, YB1, YB1 + 5, 0, WALL_H)
for x, y in COLUMNS:
    base += box(x - COL_W / 2, x + COL_W / 2, y - COL_W / 2, y + COL_W / 2, 0, Z_DECK)
    base += cyl(BOSS_D / 2, BOSS_H, Z_DECK, x, y)
    base -= cyl(M3_PILOT / 2, 14, Z_DECK + BOSS_H - 14, x, y)
for x, y in PICO_HOLES:
    base += cyl(2.6, 4, 0, x, y)
    base -= cyl(M2_PILOT / 2, 7, -3, x, y)
for x, y in PLATE_SCREWS:
    base -= cyl(M3_PILOT / 2, 14, WALL_H - 14, x, y)
base -= cyl(6, 6, -5.5)                              # relief for the servo's rear boss
for x, y in BASE_HOLES:
    base -= cyl(2.25, 7, -6, x, y)                    # optional M4 screws to a bench / 2020 extrusion
T_base = save(base, "1_base")

# ---- 2. clamp plate + rotor collar -----------------------------------------
plate = box(-WX, WX, YB0, YT1, 0, PLATE_T) + (cyl(COL_OR, COL_H, PLATE_T) - cyl(COL_IR, COL_H + 1, PLATE_T))
plate -= cyl(9.5, PLATE_T + 2, -1)                   # horn passes through
for x, y in PLATE_SCREWS:
    plate -= cyl(M3_CLEAR / 2, PLATE_T + 2, -1, x, y)
for sx in (-1, 1):                                    # reliefs for the servo's case-screw heads
    x0, x1 = sorted([sx * 3.5, sx * 10.6])
    plate -= box(x0, x1, 1.0, 8.5, -1, 1.2) + box(x0, x1, -23.5, -16.0, -1, 1.2)
plate -= box(COL_IR - 0.5, COL_OR + 0.5, -0.6, 0.6, PLATE_T + COL_H - 1.2, PLATE_T + COL_H + 1)  # home mark (+x)
T_plate = save(plate, "2_clamp_plate")

# ---- 3. driver --------------------------------------------------------------
DRV_H = 5.0


def make_driver():
    d = cyl(9.2, DRV_H)
    for a in (0, 180):
        d += wedge(7, 14, a, DOG_DEG, 1.0, DRV_H)
    d -= cyl(HUB_D / 2, HUB_H, -0.01) + cyl(2.5, DRV_H + 2, -1)
    for k in range(4):
        a = math.radians(45 + 90 * k)
        x, y = 6 * math.cos(a), 6 * math.sin(a)
        d -= cyl(1.15, DRV_H + 2, -1, x, y) + cyl(2.2, 3, DRV_H - 2.5, x, y)   # M2: 2.5 mm under head
    return d


drv = make_driver()
T_drv = save(drv, "3_driver")

# ---- 4. rotor with load disk -----------------------------------------------
rot = cyl(ROT_R, ROT_H) + cyl(FL_R, ROT_H - FL_Z0, FL_Z0)
rot -= cyl(BORE_R, CAV_H + 0.01, -0.01)
for i, b in enumerate(LEVELS_DEG):
    comp_deg = 2 * math.degrees(NOTCH_COMP / 12.0)    # linear compensation expressed at r = 12 mm
    for a in (45 * i, 45 * i + 180):
        rot -= wedge(9.5, 14.6, a, DOG_DEG + b + comp_deg, -0.01, CAV_H)
    for j in range(i + 1):                            # i+1 dots on top = level L{i}
        rot -= cyl(0.8, 1, ROT_H - 0.6).translate([16.2, 0, 0]).rotate([0, 0, 45 * i + (j - i / 2) * 6])
for k in range(N_NUTS):
    a = 360 / N_NUTS * k + 22.5
    x, y = NUT_RING_R * math.cos(math.radians(a)), NUT_RING_R * math.sin(math.radians(a))
    rot -= hexagon(NUT_AF + 0.25, NUT_POCKET_D + 0.01, ROT_H - NUT_POCKET_D, x, y, rot=a + 30)
rot -= cyl(SOCKET_D / 2, SOCKET_H + 0.01, ROT_H - SOCKET_H)
T_rot = save(rot, "4_rotor_load")

# ---- 5. magnet cap ------------------------------------------------------------
cap = cyl(CAP_PEG_D / 2, SOCKET_H - 0.2, -(SOCKET_H - 0.2)) + cyl(CAP_HEAD_D / 2, CAP_HEAD_H)
cap -= cyl(MAG_D / 2 + 0.15, MAG_T + 0.1 + 0.01, CAP_HEAD_H - MAG_T - 0.1)
T_cap = save(cap.translate([0, 0, SOCKET_H - 0.2]), "5_magnet_cap")

# ---- 6. encoder deck ------------------------------------------------------------
deck = cyl(22, DECK_T)
for x, y in COLUMNS:
    L = math.hypot(x, y)
    ang = math.degrees(math.atan2(y, x))
    deck += box(0, L, -6, 6, 0, DECK_T).rotate([0, 0, ang])
    deck += cyl(7, DECK_T, 0, x, y)
for x, y in COLUMNS:
    deck -= cyl((BOSS_D + 0.4) / 2, BOSS_H + 0.3, -0.01, x, y)      # locating socket from below
    deck -= cyl(M3_CLEAR / 2, DECK_T + 2, -1, x, y)
for k in range(8):                                    # radial slots for the board screws
    deck -= slot(6, 18, 45 * k, M3_CLEAR, -1, DECK_T + 1)
deck -= cyl(3.0, DECK_T + 2, -1)                      # sight hole on the axis (centre the chip by eye)
for ang in (0, 90):                                   # crosshair grooves on top, to centre the chip
    deck -= box(-21, 21, -0.4, 0.4, DECK_T - 0.6, DECK_T + 1).rotate([0, 0, ang])
T_deck = save(deck, "6_encoder_deck")

# ---- 7. spacers -------------------------------------------------------------------
sp = Manifold()
SPACER_SET = [3.0, 3.5, 4.0, 4.5, 5.0]
for row, h in enumerate(SPACER_SET):
    for i in range(4):
        sp += (cyl(3.5, h) - cyl(M3_CLEAR / 2, h + 2, -1)).translate([10 * i, 10 * row, 0])
save(sp, "7_spacers")

# ---- 0. fit coupons -------------------------------------------------------------
cp = Manifold()
# (a) servo pocket slice: 4 mm of the cradle on a thin floor with a window
a = box(-WX, WX, YB0, YT1, 0, 1.2) - box(-SX + 2, SX - 2, SY0 + 2, SY1 - 2, -1, 3)
a += box(-WX, WX, YT0, YT1, 0, 4) + box(-WX, WX, YB0, YB1, 0, 4)
for s in (-1, 1):
    x0, x1 = sorted([s * (SX + FIT), s * WX])
    a += box(x0, x1, YT0 - 6, YT0, 0, 4) + box(x0, x1, YB1, YB1 + 5, 0, 4)
cp += a.translate([-28, 10, 0])
# (b) driver bottom slice on the horn: screw holes + hub relief
b = cyl(9.2, 2.5)
b -= cyl(HUB_D / 2, HUB_H, -0.01) + cyl(2.5, 4, -1)
for k in range(4):
    ang = math.radians(45 + 90 * k)
    b -= cyl(1.15, 4, -1, 6 * math.cos(ang), 6 * math.sin(ang))
cp += b.translate([22, 48, 0])
# (c) collar ring and rotor ring: must turn freely with little wobble
c1 = cyl(COL_OR, 1.2) + (cyl(COL_OR, 5) - cyl(COL_IR, 6, -0.5))
c2 = cyl(ROT_R, 5) - cyl(ROT_R - 4, 6, -0.5)
cp += c1.translate([22, 14, 0]) + c2.translate([22, -31, 0])
# (d) magnet pocket and cap socket, in one block
d = box(-9, 9, -6, 6, 0, 6)
d -= cyl(MAG_D / 2 + 0.15, MAG_T + 0.1 + 0.01, 6 - MAG_T - 0.1, x=-4)
d -= cyl(SOCKET_D / 2, SOCKET_H + 0.01, 6 - SOCKET_H, x=4.5)
cp += d.translate([-8, -52, 0])
# (e) pilot holes: one dot = smaller, two = nominal, three = larger
e = box(-15, 15, -7, 7, 0, 8)
for i, dia in enumerate([M3_PILOT - 0.2, M3_PILOT, M3_PILOT + 0.2]):
    e -= cyl(dia / 2, 9, -0.5, x=-10 + 10 * i, y=2.5)
    for j in range(i + 1):
        e -= cyl(0.6, 1, 7.6, x=-10 + 10 * i + (j - i / 2) * 2, y=-4)
for i, dia in enumerate([M2_PILOT - 0.2, M2_PILOT, M2_PILOT + 0.2]):
    e -= cyl(dia / 2, 9, -0.5, x=-10 + 10 * i, y=-1)
cp += e.translate([-36, -52, 0])
cp += cap.translate([0, 0, SOCKET_H - 0.2]).translate([-36, -34, 0])   # the real cap: test magnet + socket fit
# (f) notch gauge: a 4.00 mm tab (printed like a dog) and slots 4.00 + 2c for c = 0, .05, .10, .15, .20 mm
f = box(-17, 17, -5, 5, 0, 5)
for i, c in enumerate([0.0, 0.05, 0.10, 0.15, 0.20]):
    x = -13.6 + 6.8 * i
    f -= box(x - 2 - c, x + 2 + c, -6, 2.5, 1.2, 6)
    for j in range(i + 1):
        f -= cyl(0.5, 1, 4.6, x=x + (j - i / 2) * 1.2, y=3.8)
f += box(20, 24, -5, 5, 0, 5) + box(24, 30, -5, 5, 0, 1.6)            # the tab, with a handle
cp += f.translate([-24, 52, 0])
T_cp = save(cp, "0_fit_coupons")

# ============================ self-check =====================================
print("\ngeometry self-check")
deg = math.degrees
drv_asm = make_driver().translate([0, 0, SZ + HORN_H])
rot_asm = rot.translate([0, 0, ZP])
problems = 0


def vol(m):
    return m.volume() if hasattr(m, "volume") else m.get_volume()


for i, b in enumerate(LEVELS_DEG):
    centre = 45 * i
    free = vol(drv_asm.rotate([0, 0, centre]) ^ rot_asm)
    plus = vol(drv_asm.rotate([0, 0, centre + b / 2 + 0.25]) ^ rot_asm)
    minus = vol(drv_asm.rotate([0, 0, centre - b / 2 - 0.25]) ^ rot_asm)
    comp = 2 * math.degrees(NOTCH_COMP / 12.0)
    near = max(0.0, (b + comp) / 2 - 0.15)
    clear_near = vol(drv_asm.rotate([0, 0, centre + near]) ^ rot_asm) < 1e-3 and \
        vol(drv_asm.rotate([0, 0, centre - near]) ^ rot_asm) < 1e-3
    plus = vol(drv_asm.rotate([0, 0, centre + (b + comp) / 2 + 0.15]) ^ rot_asm)
    minus = vol(drv_asm.rotate([0, 0, centre - (b + comp) / 2 - 0.15]) ^ rot_asm)
    ok = free < 1e-3 and clear_near and plus > 1e-3 and minus > 1e-3
    problems += not ok
    print(f"  L{i}: target free play {b:4.2f} deg ({math.radians(b):.3f} rad), CAD incl. compensation "
          f"{b + comp:4.2f} deg; CAD free play confirmed within +/-0.3 deg: {ok}")

checks = {
    "load disk clears collar top (mm)": (ZP + FL_Z0) - (ZP + COL_H),
    "load disk clears columns (mm)": (math.hypot(50 - COL_W / 2, 50 - COL_W / 2)) - FL_R,
    "board underside above disk top (mm)": Z_BOARD_BOT - Z_ROT_TOP,
    "driver below rotor cavity roof (mm)": (ZP + CAV_H) - (SZ + HORN_H + DRV_H),
    "Pico clears cradle (mm)": (YB0) - (PICO_C[1] + 10.5),
    "air gap with thickest spacer (mm)": AIR_GAP - (max(SPACER_SET) - SPACER),
    "board-screw heads above disk, 5 mm spacer (mm)": (Z_BOARD_BOT - (max(SPACER_SET) - SPACER) - 2.0) - Z_ROT_TOP,
}
for k, v in checks.items():
    ok = v > 0.5
    problems += not ok
    print(f"  {k:38s} {v:6.2f}  {'ok' if ok else 'PROBLEM'}")

# nominal inertia of the load (PLA at 100% infill; weigh your print for the real value)
rho_pla, rho_steel = 1.24e-6, 7.85e-6                # kg/mm^3
rot_tm = to_trimesh(rot)
I_rot = rot_tm.moment_inertia[2, 2] * rho_pla * 1e-6 / 1.0   # trimesh assumes density 1 -> mm^5
nut_vol = 6 * (NUT_AF / math.sqrt(3)) ** 2 * math.sqrt(3) / 4 * NUT_T - math.pi * 4 ** 2 * NUT_T
m_nut = nut_vol * rho_steel
I_nuts = N_NUTS * m_nut * (NUT_RING_R * 1e-3) ** 2
print(f"\n  rotor mass at 100% infill ~{rot_tm.volume * rho_pla * 1e3:.0f} g, inertia ~{I_rot:.2e} kg m^2")
print(f"  each M8 nut ~{m_nut * 1e3:.1f} g; 8 nuts add ~{I_nuts:.2e} kg m^2")
print(f"\n  heights above base: servo top {SZ}, rotor seat {ZP}, rotor top {Z_ROT_TOP}, magnet top {Z_MAG_TOP},"
      f" chip surface {Z_CHIP:.1f}, deck underside {Z_DECK:.1f}")
print("  self-check:", "PASSED" if problems == 0 else f"{problems} PROBLEM(S)")
