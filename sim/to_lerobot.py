"""Convert broom demos (npz) to a LeRobot v3 dataset. Runs inside the lerobot-train container."""
import glob, shutil, os, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ROOT = os.environ.get("DS_ROOT", "/work/broom/lerobot_broom"); shutil.rmtree(ROOT, ignore_errors=True)
J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
img = {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channels"]}
files = sorted(sum([glob.glob(p) for p in os.environ.get("DS_GLOB", "/work/broom/demos/ep_*.npz").split(",")], []))
NS = np.load(files[0])["state"].shape[1]; JS = J + ["gripper_load"][:NS - 7]
features = {"observation.state": {"dtype": "float32", "shape": (NS,), "names": JS},
            "action": {"dtype": "float32", "shape": (7,), "names": J},
            "observation.images.head": img, "observation.images.wrist": img}
kw = dict(streaming_encoding=True, encoder_threads=4) if os.environ.get("DS_STREAM") else {}
ds = LeRobotDataset.create(os.environ.get("DS_REPO", "local/balni_broom"), fps=50, features=features, root=ROOT, robot_type="alohamini2_right_arm", use_videos=True, **kw)
for f in files:
    d = np.load(f)
    for t in range(len(d["action"])):
        ds.add_frame({"observation.state": d["state"][t], "action": d["action"][t],
                      "observation.images.head": d["head"][t], "observation.images.wrist": d["wrist"][t],
                      "task": os.environ.get("DS_TASK", "pick up the broom handle")})
    ds.save_episode(); print("saved", f, flush=True)
ds.finalize(); print("DONE", len(files), "episodes", ds.num_frames, "frames")
