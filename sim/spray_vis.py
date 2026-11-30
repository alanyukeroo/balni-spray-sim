"""Is the red target visible in the policy's head camera? Count target-coloured pixels at t=0 for eval seeds."""
import sys, os; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, imageio
from spray_env import write_fixed_urdf
from spray import SprayEpisode
write_fixed_urdf(); rows = []
for seed in range(40000, 40000 + int(sys.argv[1])):
    ep = SprayEpisode(seed); im = ep.images(); f = im["front"].astype(int)
    red = (f[..., 0] > 150) & (f[..., 1] < 90) & (f[..., 2] < 90)
    blue = (f[..., 2] > 170) & (f[..., 0] < 190) & (f[..., 2] > f[..., 0] + 30)
    ys, xs = np.nonzero(red)
    print(seed, "target_xy", np.round(ep.params["target_xy"], 3), "red px", int(red.sum()), "at", (int(xs.mean()), int(ys.mean())) if red.any() else None, "bottle px", int(blue.sum()), "target_px", getattr(ep, "target_px", None), "state dim", len(ep.state()), flush=True)
    if seed < 40004: rows.append(np.concatenate([im["front"], im["debug"]], 1))
imageio.imwrite(f"/home/gixadmin/balni_sim/broom/spray_vis_{os.environ.get('TAG', 'x')}.png", np.concatenate(rows, 0))
