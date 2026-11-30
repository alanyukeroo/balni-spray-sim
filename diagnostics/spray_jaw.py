"""Jaw geometry in world frame at arm q=0: x-extent of fixed and moving jaw in fingertip bands (y from tip) vs gripper angle."""
import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
import spray
from spray_env import write_fixed_urdf
write_fixed_urdf(); spray.LIFT = 0.0
ep = spray.SprayEpisode(0, render=False)
def verts(link):
    out = []
    for s in link.get_collision_shapes():
        v = s.get_vertices() * s.get_scale(); M = s.get_local_pose().to_transformation_matrix(); out.append(v @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(out)
VF, VM = verts(ep.links[ep.L["right_Fixed_Jaw"]]), verts(ep.links[ep.L["right_Moving_Jaw"]])
def world(name, V, g):
    q = ep.q0.copy(); q[ep.gi] = g; ep.pm.compute_forward_kinematics(q); T = ep.pm.get_link_pose(ep.L[name]).to_transformation_matrix()
    return V @ T[:3, :3].T + T[:3, 3]
F = world("right_Fixed_Jaw", VF, 0.0); tip = F[:, 1].min()
print("TCP0 used", spray.TCP0_WORLD, " fixed tip y", round(tip, 4))
for band in ((0, 0.01), (0.01, 0.02), (0.02, 0.03), (0.03, 0.045)):
    fb = F[(F[:, 1] >= tip + band[0]) & (F[:, 1] < tip + band[1])]
    print(f"fixed band {band}: x[{fb[:,0].min():.4f},{fb[:,0].max():.4f}] z[{fb[:,2].min():.4f},{fb[:,2].max():.4f}]")
for g in (-0.3, -0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
    M = world("right_Moving_Jaw", VM, g)
    row = []
    for band in ((0, 0.015), (0.015, 0.03)):
        mb = M[(M[:, 1] >= tip + band[0]) & (M[:, 1] < tip + band[1])]
        row.append("none" if len(mb) == 0 else f"x[{mb[:,0].min():.4f},{mb[:,0].max():.4f}] z[{mb[:,2].min():.3f},{mb[:,2].max():.3f}]")
    print(f"g={g:+.1f} moving tip0-1.5cm {row[0]} | 1.5-3cm {row[1]}")
