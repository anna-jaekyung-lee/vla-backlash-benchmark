"""Render assembled and exploded previews of rig v2 from the STLs in ./stl/.
Run after make_rig.py:  python3 render_preview.py  -> assembly_preview.png
Requires: pip install trimesh matplotlib numpy
Servo, horn, nuts, encoder board and Pico are drawn as simple stand-ins."""
import os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
L = lambda n: trimesh.load(os.path.join(HERE, "stl", n + ".stl"))
# heights must match make_rig.py
SZ, PLATE_T, HORN_H = 23.0, 2.4, 3.0
ZP = SZ + PLATE_T
Z_ROT_TOP = ZP + 17.0
Z_DECK = 55.2


def box(ext, c):
    b = trimesh.creation.box(extents=ext); b.apply_translation(c); return b


servo = box([20, 34, 23], [0, -7.5, 11.5])
horn = trimesh.creation.cylinder(radius=8, height=HORN_H); horn.apply_translation([0, 0, SZ + HORN_H / 2])
board = box([24, 24, 1.6], [0, 0, Z_DECK - 4.0 - 0.8])
pico = box([51, 21, 1.0], [0, -46.5, 4.5])
nuts = []
for k in range(8):
    a = math.radians(45 * k + 22.5)
    n = trimesh.creation.cylinder(radius=7.5, height=6.8, sections=6)
    n.apply_translation([32 * math.cos(a), 32 * math.sin(a), Z_ROT_TOP - 3.4 - 0.2])
    nuts.append(n)
nuts = trimesh.util.concatenate(nuts)

parts = [  # mesh, z offset, colour, explode gap
    (L("1_base"), 0, "#9aa7b4", 0),
    (servo, 0, "#2b2b2b", 0), (horn, 0, "#555555", 0), (pico, 0, "#2e8b57", 0),
    (L("2_clamp_plate"), SZ, "#e0a458", 18),
    (L("3_driver"), SZ + HORN_H, "#c8553d", 36),
    (L("4_rotor_load"), ZP, "#4f9d8f", 56), (nuts, 0, "#666666", 56),
    (L("5_magnet_cap"), Z_ROT_TOP - 3.8, "#d4b000", 76),
    (board, 0, "#1f5fbf", 96),
    (L("6_encoder_deck"), Z_DECK, "#8e7cc3", 104),
]
light = np.array([0.4, -0.5, 0.75]); light /= np.linalg.norm(light)
fig = plt.figure(figsize=(16, 8.5))
for k, (explode, title) in enumerate([(False, "assembled (deck and disk drawn see-through)"), (True, "exploded")]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d"); ax.set_title(title)
    for m, dz, c, gap in parts:
        mm = m.copy(); mm.apply_translation([0, 0, dz + (gap if explode else 0)])
        shade = 0.45 + 0.55 * np.clip(mm.face_normals @ light, 0, 1)
        rgb = np.array(matplotlib.colors.to_rgb(c))
        see_through = (not explode) and c in ("#8e7cc3", "#4f9d8f", "#e0a458")
        ax.add_collection3d(Poly3DCollection(mm.triangles, facecolors=np.clip(shade[:, None] * rgb, 0, 1),
                                             edgecolors="none", alpha=0.45 if see_through else 1))
    zmax = 70 + (105 if explode else 0)
    ax.set_xlim(-62, 62); ax.set_ylim(-62, 62); ax.set_zlim(-6, zmax)
    ax.set_box_aspect((124, 124, zmax + 6)); ax.view_init(24, -58); ax.set_axis_off()
plt.tight_layout(); plt.savefig(os.path.join(HERE, "assembly_preview.png"), dpi=100)
print("wrote assembly_preview.png")
