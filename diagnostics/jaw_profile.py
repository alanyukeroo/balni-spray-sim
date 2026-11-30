"""Inner-face profile of both right jaws (dense surface samples of the collision hulls), world frame at arm q=0.
For depth bins along the finger (distance from the fixed-jaw tip) print the fixed jaw's inner face x (min x) and the
moving jaw's inner face x (max x) at several gripper angles, plus each jaw's z-range in that bin."""
import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, trimesh
import spray
from spray_env import write_fixed_urdf
write_fixed_urdf(); spray.LIFT = 0.0
ep = spray.SprayEpisode(0, render=False)
def samples(link):
    pts = []
    for s in link.get_collision_shapes():
        if not hasattr(s, "get_vertices"): continue
        v = s.get_vertices() * s.get_scale()
        try: m = trimesh.convex.convex_hull(v); p = m.sample(4000)
        except Exception: p = v
        M = s.get_local_pose().to_transformation_matrix(); pts.append(p @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(pts)
SF, SM = samples(ep.links[ep.L["right_Fixed_Jaw"]]), samples(ep.links[ep.L["right_Moving_Jaw"]])
def world(name, P, g):
    q = ep.q0.copy(); q[ep.gi] = g; ep.pm.compute_forward_kinematics(q); T = ep.pm.get_link_pose(ep.L[name]).to_transformation_matrix()
    return P @ T[:3, :3].T + T[:3, 3]
F = world("right_Fixed_Jaw", SF, 0.0); tip = F[:, 1].min(); print("fixed tip y", round(tip, 4))
zc = 0.7367
for d0 in np.arange(0, 0.05, 0.005):
    sel = (F[:, 1] >= tip + d0) & (F[:, 1] < tip + d0 + 0.005) & (np.abs(F[:, 2] - zc) < 0.03)
    if not sel.any(): continue
    fx = F[sel, 0]; fz = F[sel, 2]
    row = f"depth {d0*100:4.1f}-{(d0+0.005)*100:4.1f}cm fixed face x={fx.min():+.4f} z[{fz.min():.3f},{fz.max():.3f}]"
    for g in (0.2, 0.38, 0.6):
        M = world("right_Moving_Jaw", SM, g); sm = (M[:, 1] >= tip + d0) & (M[:, 1] < tip + d0 + 0.005) & (np.abs(M[:, 2] - zc) < 0.03)
        row += f" | g={g}: mov face x={M[sm, 0].max():+.4f} z[{M[sm,2].min():.3f},{M[sm,2].max():.3f}]" if sm.any() else f" | g={g}: -"
    print(row, flush=True)
