"""Write AlohaMini2 URDF variants with tall rubber finger pads on the right gripper jaws.
Pads are boxes whose inner faces sit on the jaws' effective contact faces (found empirically: fixed jaw x=-0.202 at
y=-0.361 with arm q=0; moving jaw face 5.7 cm from it at gripper q=0.38). They extend 4 cm along the finger from the
tip and H mm vertically, centred on the grasp height. Usage: make_pads.py 25 35 45"""
import sys, os; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as Rot
from balni_env import FIXED_URDF, write_fixed_urdf
import spray
write_fixed_urdf(); spray.LIFT = 0.0
ep = spray.SprayEpisode(0, render=False)
# measured with jaw_profile.py (dense samples of the jaw hulls): fixed face x=-0.180 (straight); the moving face is
# tapered ~26 deg, at g=0.38 it is x=-0.231 at 2 cm depth. Pads: 2 mm proud of the fixed face; a wedge on the moving
# jaw whose face is parallel to the fixed pad (so the pinch no longer squeezes the object out toward the tip).
TIP_Y, ZC = -0.3807, 0.7367
FIX_FACE, MOV_FACE, G_REF = -0.182, -0.231, 0.38
LEN = 0.040

def local(link, g, center_w):
    q = ep.q0.copy(); q[ep.gi] = g; ep.pm.compute_forward_kinematics(q)
    T = ep.pm.get_link_pose(ep.L[link]).to_transformation_matrix(); Ti = np.linalg.inv(T)
    c = (Ti @ np.r_[center_w, 1])[:3]; R = Ti[:3, :3]          # world-aligned box expressed in the link frame
    return c, Rot.from_matrix(R).as_euler("xyz")

for H in [int(h) for h in sys.argv[1:]]:
    root = ET.parse(FIXED_URDF).getroot()
    yc = TIP_Y + 0.005 + LEN / 2
    pads = {"right_Fixed_Jaw": (0.0, np.array([FIX_FACE + 0.006, yc, ZC]), 0.012),        # face at FIX_FACE, body toward +x
            "right_Moving_Jaw": (G_REF, np.array([MOV_FACE - 0.010, yc, ZC]), 0.020)}      # face at MOV_FACE, body toward -x
    for link in root.findall("link"):
        if link.get("name") not in pads: continue
        g, cw, THK = pads[link.get("name")]; c, rpy = local(link.get("name"), g, cw)
        for tag in ("collision", "visual"):
            el = ET.SubElement(link, tag, name=f"pad_{tag}")
            ET.SubElement(el, "origin", xyz=" ".join(f"{v:.5f}" for v in c), rpy=" ".join(f"{v:.5f}" for v in rpy))
            geo = ET.SubElement(el, "geometry"); ET.SubElement(geo, "box", size=f"{THK:.4f} {LEN:.4f} {H / 1000:.4f}")
            if tag == "visual":
                m = ET.SubElement(el, "material", name="pad_rubber"); ET.SubElement(m, "color", rgba="0.15 0.15 0.15 1")
        print(H, link.get("name"), "pad centre (link frame)", np.round(c, 4), "rpy", np.round(rpy, 3), flush=True)
    out = FIXED_URDF.replace(".urdf", f"_pads{H}.urdf"); ET.ElementTree(root).write(out); print("wrote", out)
