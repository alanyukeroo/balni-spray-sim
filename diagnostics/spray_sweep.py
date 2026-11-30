"""Sweep an expert parameter (env var) over values and seeds; report max lift, max trigger, held, sprays, success."""
import sys, os, itertools, subprocess, json
var, vals, seeds = sys.argv[1], sys.argv[2].split(","), [int(s) for s in sys.argv[3].split(",")]
code = r'''
import sys, os; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, spray
from spray_env import write_fixed_urdf, TABLE_TOP
seed = int(sys.argv[1]); ep = spray.SprayEpisode(seed, render=False); bz = 0; mt = 0
for a in ep.expert():
    ep.apply(a); bz = max(bz, ep.bottle.get_root_pose().p[2] - TABLE_TOP); mt = max(mt, ep.trigger())
print("RES", seed, f"lift={bz*100:.0f}cm trig={mt*1000:.1f}mm held={int(ep.held())} dist={[None if s['dist'] is None else round(s['dist']*100,1) for s in ep.sprays]} tilt={[round(s['tilt_deg']) for s in ep.sprays]} ok={int(ep.success())} aim={ep.plan_err.get('aim_deg',-1):.0f}")
'''
for v in vals:
    env = dict(os.environ, **{var: v}); res = []
    for s in seeds:
        out = subprocess.run([sys.executable, "-c", code, str(s)], env=env, capture_output=True, text=True).stdout
        line = [l for l in out.splitlines() if l.startswith("RES")]; res.append(line[0][4:] if line else "ERR")
    print(f"{var}={v}: " + " | ".join(res), flush=True)
