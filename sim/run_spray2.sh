#!/bin/bash
# Spray v2: target visible to the head cam, gripper load in the state, 300 demos, parallel conversion. Log: broom/run_spray2.log
set -x
cd /home/gixadmin/balni_sim; export XDG_RUNTIME_DIR=/run/user/1000
B=/home/gixadmin/balni_sim/broom
export SPRAY_PAD=30 SPRAY_FILL_LO=0.1 SPRAY_FILL_HI=0.35 SPRAY_VIS_TARGET=1 SPRAY_LOAD=1
TASK="pick up the spray bottle and spray the red target"
NW=12; PER=25
echo "== demos $(date)"
rm -rf $B/demos_spray2 $B/lerobot_spray2*
for i in $(seq 0 $((NW - 1))); do
  .venv/bin/python $B/gen_spray.py $PER $((50000 + i * 1000)) $B/demos_spray2/w$i > $B/demos_spray2_w$i.log 2>&1 &
done
wait
grep -h DONE $B/demos_spray2_w*.log
echo "== convert $(date)"
for i in $(seq 0 $((NW - 1))); do
  podman run --rm -e HF_HOME=/work/hf -e DS_ROOT=/work/broom/lerobot_spray2_s$i -e DS_REPO=local/shard$i -e "DS_TASK=$TASK" \
    -e DS_GLOB="/work/broom/demos_spray2/w$i/ep_*.npz" -v $PWD:/work localhost/lerobot-train:latest python3 /work/broom/to_lerobot.py > $B/conv2_s$i.log 2>&1 &
done
wait
grep -h DONE $B/conv2_s*.log
SH=""; for i in $(seq 0 $((NW - 1))); do SH="$SH /work/broom/lerobot_spray2_s$i"; done
podman run --rm -e HF_HOME=/work/hf -v $PWD:/work localhost/lerobot-train:latest python3 /work/broom/agg.py /work/broom/lerobot_spray2 local/balni_spray2 $SH 2>&1 | grep -E "AGG|Error|error" | tail -5
echo "== train $(date)"
rm -rf $B/runs/act_spray2
podman run --rm --name act_spray2 --device nvidia.com/gpu=all --shm-size=16g -e HF_HOME=/work/hf -e WANDB_MODE=disabled -v $PWD:/work localhost/lerobot-train:latest \
  lerobot-train --policy.type=act --dataset.repo_id=local/balni_spray2 --dataset.root=/work/broom/lerobot_spray2 --dataset.video_backend=pyav \
  --steps=100000 --batch_size=8 --num_workers=6 --save_freq=25000 --log_freq=1000 --output_dir=/work/broom/runs/act_spray2 \
  --policy.push_to_hub=false --policy.device=cuda > $B/train_spray2.log 2>&1
tail -c 300 $B/train_spray2.log
CK=$B/runs/act_spray2/checkpoints/last/pretrained_model
echo "== eval $(date)"
podman run --rm --device nvidia.com/gpu=all -e NVIDIA_DRIVER_CAPABILITIES=all -e HF_HOME=/home/gixadmin/balni_sim/hf \
  -e SPRAY_PAD -e SPRAY_FILL_LO -e SPRAY_FILL_HI -e SPRAY_VIS_TARGET -e SPRAY_LOAD -e OUT=$B/eval_spray2 \
  -v /home/gixadmin:/home/gixadmin -w $B localhost/lerobot-train:latest python3 eval_spray.py $CK 30 2>&1 | grep -E "SUCC|fail|rate|Error" | tail -35
echo "== ALL DONE $(date)"
