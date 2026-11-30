"""Merge per-worker LeRobot shards into one dataset. Usage: agg.py OUT_ROOT OUT_REPO SHARD_ROOT..."""
import sys, pathlib
from lerobot.datasets.aggregate import aggregate_datasets
out, repo, shards = sys.argv[1], sys.argv[2], sys.argv[3:]
aggregate_datasets(repo_ids=[f"local/shard{i}" for i in range(len(shards))], aggr_repo_id=repo,
                   roots=[pathlib.Path(s) for s in shards], aggr_root=pathlib.Path(out))
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(repo, root=out); print("AGG", ds.num_episodes, "episodes", ds.num_frames, "frames", flush=True)
