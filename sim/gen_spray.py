"""Generate spray-bottle demos from the closed-loop scripted expert; keep only successes.
Usage: gen_spray.py N_KEEP START_SEED OUTDIR   (env: SPRAY_PAD, SPRAY_FILL_LO/HI)"""
import sys, os, time; sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np
from spray_env import write_fixed_urdf
from spray import SprayEpisode
n_keep, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
os.makedirs(out, exist_ok=True); kept = len([f for f in os.listdir(out) if f.endswith(".npz")]); tried = 0
while kept < n_keep:
    t0 = time.time(); ep = SprayEpisode(seed); S, A, H, W = [], [], [], []
    if getattr(ep, "target_px", 999) < 60: print(f"seed {seed} skipped: target hidden from head cam", flush=True); seed += 1; continue
    for a in ep.expert():
        im = ep.images(); S.append(ep.state()); H.append(im["front"]); W.append(im["wrist"]); A.append(np.asarray(a, np.float32)); ep.apply(a)
    ok = ep.success(); tried += 1
    if ok:
        np.savez_compressed(f"{out}/ep_{kept:03d}.npz", state=np.array(S), action=np.array(A), head=np.array(H), wrist=np.array(W), seed=seed,
                            params=str(ep.params), latency=ep.latency, sprays=str(ep.sprays))
        kept += 1
    print(f"seed {seed} success {ok} kept {kept}/{tried} steps {len(A)} ({time.time()-t0:.1f}s)", flush=True); seed += 1
print("DONE", kept, tried, flush=True)
