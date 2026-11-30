import sys; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
from scipy.optimize import least_squares
import spray
from spray_env import write_fixed_urdf
write_fixed_urdf()
ep = spray.SprayEpisode(0, render=False)
p0, _ = ep.tcp(np.zeros(6)); print("p0", p0.round(4), "lim", ep.lim)
for i in range(6):
    for v in (0.2, -0.2):
        x = np.zeros(6); x[i] = v; print(i, v, (ep.tcp(x)[0] - p0).round(4))
x = np.zeros(6); print("repeat q0 tcp", ep.tcp(x)[0].round(4), ep.tcp(x)[0].round(4))
t = p0 + [0, 0, -0.05]
s = least_squares(lambda x: ep.tcp(x)[0] - t, np.zeros(6), bounds=(-ep.lim, ep.lim), verbose=1)
print("status", s.status, s.nfev, "x", s.x.round(3), "err", np.linalg.norm(ep.tcp(s.x)[0] - t))
s = least_squares(lambda x: ep.tcp(x)[0] - t, np.zeros(6), verbose=1)
print("unbounded", s.status, s.x.round(3), "err", np.linalg.norm(ep.tcp(s.x)[0] - t))
