#!/bin/bash
# Spray-bottle pipeline (30 mm finger pads, 10-35% fill): demos -> LeRobot dataset -> ACT -> eval. Log: broom/run_spray.log
set -x
cd /home/gixadmin/balni_sim; export XDG_RUNTIME_DIR=/run/user/1000
B=/home/gixadmin/balni_sim/broom
export SPRAY_PAD=30 SPRAY_FILL_LO=0.1 SPRAY_FILL_HI=0.35
TASK="pick up the spray bottle and spray the red target"
echo "== demos $(date)"
for i in 0 1 2 3 4 5; do
  .venv/bin/python $B/gen_spray.py 20 $((20000 + i * 1000)) $B/demos_spray/w$i > $B/demos_spray_w$i.log 2>&1 &
done
wait
grep -h DONE $B/demos_spray_w*.log
echo "== convert $(date)"
podman run --rm -e HF_HOME=/work/hf -e DS_STREAM=1 -e DS_ROOT=/work/broom/lerobot_spray -e DS_REPO=local/balni_spray -e "DS_TASK=$TASK" \
  -e DS_GLOB="/work/broom/demos_spray/*/ep_*.npz" -v $PWD:/work localhost/lerobot-train:latest python3 /work/broom/to_lerobot.py 2>&1 | grep -v "^saved" | tail -5
echo "== train $(date)"
rm -rf $B/runs/act_spray
podman run --rm --name act_spray --device nvidia.com/gpu=all --shm-size=16g -e HF_HOME=/work/hf -e WANDB_MODE=disabled -v $PWD:/work localhost/lerobot-train:latest \
  lerobot-train --policy.type=act --dataset.repo_id=local/balni_spray --dataset.root=/work/broom/lerobot_spray --dataset.video_backend=pyav \
  --steps=80000 --batch_size=8 --num_workers=4 --save_freq=20000 --log_freq=1000 --output_dir=/work/broom/runs/act_spray \
  --policy.push_to_hub=false --policy.device=cuda > $B/train_spray.log 2>&1
tail -c 300 $B/train_spray.log
CK=$B/runs/act_spray/checkpoints/last/pretrained_model
echo "== eval $(date)"
podman run --rm --device nvidia.com/gpu=all -e NVIDIA_DRIVER_CAPABILITIES=all -e HF_HOME=/home/gixadmin/balni_sim/hf \
  -e SPRAY_PAD -e SPRAY_FILL_LO -e SPRAY_FILL_HI -e OUT=$B/eval_spray \
  -v /home/gixadmin:/home/gixadmin -w $B localhost/lerobot-train:latest python3 eval_spray.py $CK 30 2>&1 | grep -E "SUCC|fail|rate|Error" | tail -35
echo "== ALL DONE $(date)"
