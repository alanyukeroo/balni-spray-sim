"""Roll out a trained ACT policy on the spray-bottle task (unseen seeds). Usage: eval_spray.py CK N  (env OUT, SPRAY_*)"""
import sys, os, json
sys.path.append("/home/gixadmin/balni_sim/.venv/lib/python3.12/site-packages")   # sapien etc. AFTER container torch
sys.path.insert(0, "/home/gixadmin/balni_sim/broom")
import numpy as np, torch, imageio
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from spray import SprayEpisode
CK, N = sys.argv[1], int(sys.argv[2]); T = int(os.environ.get("EVAL_STEPS", "560")); SEED0 = int(os.environ.get("EVAL_SEED0", "40000"))
OUT = os.environ.get("OUT", "/home/gixadmin/balni_sim/broom/eval_spray"); os.makedirs(OUT, exist_ok=True)
TASK = "pick up the spray bottle and spray the red target"
policy = ACTPolicy.from_pretrained(CK).to("cuda").eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=CK)
def img(x): return torch.from_numpy(x).permute(2, 0, 1).float().div(255)
results = []
for k in range(N):
    seed = SEED0 + k; ep = SprayEpisode(seed); policy.reset(); frames = []; peak = 0.0
    for t in range(T):
        im = ep.images()
        obs = {"observation.state": torch.from_numpy(ep.state()), "observation.images.head": img(im["front"]),
               "observation.images.wrist": img(im["wrist"]), "task": TASK}
        with torch.inference_mode(): a = post(policy.select_action(pre(obs)))
        ep.apply(a.squeeze(0).cpu().numpy()); peak = max(peak, float(ep.bottle.get_root_pose().p[2]))
        if t % 2 == 0: frames.append(np.concatenate([im["debug"], im["front"], im["wrist"]], 1))
    ok = bool(ep.success()); hits = [s["dist"] for s in ep.sprays]
    results.append(dict(seed=seed, success=ok, held=bool(ep.held()), peak_lift=peak - 0.45, sprays=ep.sprays, latency=ep.latency,
                        **{k2: float(np.round(v, 3)) for k2, v in ep.params.items() if np.isscalar(v)}))
    print(seed, "SUCCESS" if ok else "fail", "held", ep.held(), "lift", round(peak - 0.45, 3), "spray dists", hits, flush=True)
    if k < 4 or not ok: imageio.mimsave(f"{OUT}/seed{seed}_{'ok' if ok else 'fail'}.mp4", frames, fps=25)
sr = float(np.mean([r["success"] for r in results]))
print(f"success rate {sr:.0%} ({sum(r['success'] for r in results)}/{N})")
json.dump(dict(success_rate=sr, results=results), open(f"{OUT}/results.json", "w"), indent=1, default=str)
