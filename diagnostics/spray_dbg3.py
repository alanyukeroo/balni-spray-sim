import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
import spray
from spray_env import write_fixed_urdf
write_fixed_urdf(); spray.LIFT = 0.0
tgt = np.array([0, -1.096, 0, 0, 0, 0])
ep = spray.SprayEpisode(0, render=False); ep.latency = 0
print("sleep threshold", ep.rob.get_sleep_threshold())
for t in range(120):
    ep.apply(np.r_[tgt * min(1, t / 60), -0.1])
q = ep.rob.get_qpos()
for i, j in enumerate(ep.rob.get_active_joints()):
    print(f"{i:2d} {j.name:26s} q={q[i]:+.3f} target={float(np.ravel(j.get_drive_target())[0]):+.3f}")
xg = np.array([-0.155, -1.096, 0.515, -0.18, 0.314, 0.13])
for t in range(120): ep.apply(np.r_[xg, -0.1])
print("xg tracking err", np.round(ep.rob.get_qpos()[ep.ai] - xg, 3))
