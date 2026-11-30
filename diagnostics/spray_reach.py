"""Reach map for the neck grasp (free finger pitch) over torso height and bottle position; also lift +6 cm."""
import sys, os, itertools; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
import spray
from spray_env import write_fixed_urdf, TABLE_TOP
write_fixed_urdf()
for lift in (-0.12, -0.06, 0.0):
    spray.LIFT = lift; ep = spray.SprayEpisode(0, render=False); g = ep.g
    out = []
    for bx, by in itertools.product((-0.28, -0.24, -0.20, -0.16), (-0.44, -0.40, -0.36, -0.32)):
        for dyaw in (0.0, 0.3):
            yaw = np.pi + dyaw; Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            grasp = np.array([bx, by, TABLE_TOP]) + Rz @ g["grasp"]; nz = Rz @ [1.0, 0, 0]
            close = -nz; fwd = np.cross([0, 0, 1.0], nz); fwd = fwd if fwd[1] < 0 else -fwd
            xg, eg = ep.ik_grasp(grasp, fwd, close, np.zeros(6))
            xl, el = ep.ik_grasp(grasp + [0, 0, 0.06], fwd, close, xg)
            _, R = ep.tcp(xg); f = R @ ep.fwd_l
            out.append((eg, el)); print(f"lift={lift:+.2f} bx={bx:+.2f} by={by:+.2f} dyaw={dyaw:+.1f} grasp={eg*1000:5.1f}mm lift6={el*1000:5.1f}mm pitch={np.degrees(np.arcsin(-f[2])):5.1f}", flush=True)
    o = np.array(out); print(f"== lift {lift:+.2f}: grasp<6mm {np.mean(o[:,0]<0.006):.2f}  both<6mm {np.mean((o[:,0]<0.006)&(o[:,1]<0.006)):.2f}", flush=True)
