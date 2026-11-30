import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
import spray
from spray_env import write_fixed_urdf
write_fixed_urdf(); spray.LIFT = 0.0
xg = np.array([-0.155, -1.096, 0.515, -0.18, 0.314, 0.13])
for name, tgt in [("lift only", np.array([0, -1.096, 0, 0, 0, 0])), ("pan only", np.array([-0.155, 0, 0, 0, 0, 0])), ("full xg", xg)]:
    ep = spray.SprayEpisode(0, render=False)
    for t in range(150):
        a = np.r_[tgt * min(1, t / 60), -0.1]; ep.apply(a)
        if t % 30 == 29:
            q = ep.rob.get_qpos()[ep.ai]
            cs = set()
            for c in ep.scene.get_contacts():
                n0, n1 = c.bodies[0].entity.name, c.bodies[1].entity.name
                if n0.startswith("right") or n1.startswith("right"): cs.add(f"{n0}|{n1}")
            print(name, t, "q", np.round(q, 3), "contacts", sorted(cs), flush=True)
