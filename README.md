# Balni spray bottle: sim-first ACT policy

Simulation study for **Balni**, an AlohaMini2-based mobile manipulator with AM-ARM200 arms. The task: grasp a trigger spray bottle at the neck (fixed jaw behind the neck, moving jaw on the trigger), lift it, aim the nozzle at a red target on the table, and squeeze the trigger.

Same loop as the [broom study](https://github.com/alanyukeroo/balni-broom-sim): **scripted closed-loop expert → domain-randomized demos → LeRobot dataset → ACT → evaluation**. SAPIEN 3, `lerobot 0.7` container, one RTX 5090.

<p align="center">
  <img src="media/v2_seed40001_ok.gif" width="840"><br>
  <em>v2 policy, success (seed 40001, 4.5 cm from target). Panels: debug view, head camera, wrist camera.</em>
</p>

> Work in progress. This README is the progress log; the status table is updated after each run.

## Status

| Version | Change | Demos kept / tried | Policy success (30 unseen seeds) | Held | Sprayed |
|---|---|---|---|---|---|
| v1 | 30 mm pads, 10–35% fill, 120 demos, ACT | 120 / 189 (63%) | **13%** (4/30) | 23/30 | 12/30 |
| v2 | target visible to head cam at t=0, gripper load in state, 300 demos, 100k steps | 300 / 757 (40%) | **13%** (4/30) | 23/30 | 21/30 |

v2 fires the trigger far more often (21/30 vs 12/30) and lands closer: 9 of 30 sprays within 10 cm, 5 more just outside the 4.5 cm hit radius (4.97, 5.2, 6.7, 8.3, 9.5 cm). Success is unchanged, so the bottleneck has moved from *grasp and squeeze* to *aim precision*.

A success means the bottle is held, at least one spray was fired, and the spray landed within the hit radius of the target.

## v1 → v2: what was wrong

- **The target was invisible to the policy.** In 10 of 12 sampled seeds the red target had 0 visible pixels in the head camera: it sat behind the bottle and arm along the camera ray. The policy could pick up and squeeze, but it had to guess where to aim. Its hits landed 0.6–2.5 cm away, its misses 7–32 cm.
  - Fix: resample the target until at least 60 head-camera pixels change when it is hidden (`_visible_target` in `sim/spray.py`). Seeds that are still hidden are skipped during demo generation.
  - Caveat: this also shifts targets toward the robot's side, so v1 and v2 are not evaluated on identical target distributions.
- **No trigger feedback.** v2 adds `gripper_load` to the state (8-dim). It is the normalized PD effort of the gripper servo, which the real STS servos can report.
- **More data:** 300 demos (12 parallel workers). Dataset conversion is sharded into 12 non-streaming jobs and merged with `aggregate_datasets` (`sim/agg.py`). This is about 3× faster than streaming encoding.

## v2 finding: the target is visible at t=0, then the arm covers it

<table><tr>
<td><img src="media/v2_seed40000_t0.png" width="410"><br><em>t = 0: red target visible in the head camera (middle panel)</em></td>
<td><img src="media/v2_seed40000_t1s.png" width="410"><br><em>t = 1 s: the reaching arm hides it</em></td>
</tr></table>

ACT sees only the current frame (`n_obs_steps=1`), so once the arm occludes the target the policy aims from memory it does not have. Candidate fixes for v3:

1. Detect the target in the first frame and append its table xy to the state. This is cheap and realistic: a detector run once before the reach.
2. Move or raise the head camera so the reach does not occlude the target.
3. Give the policy observation history.

## Media

<table><tr>
<td><img src="media/expert_seed2.gif" width="410"><br><em>Scripted expert</em></td>
<td><img src="media/v1_seed40000_fail.gif" width="410"><br><em>v1 policy failure (seed 40000): holds the bottle but never fires the trigger</em></td>
</tr></table>


| | |
|---|---|
| Scripted expert | [`media/expert_seed2.mp4`](media/expert_seed2.mp4) |
| v2 policy, success | [`media/v2_seed40001_ok.mp4`](media/v2_seed40001_ok.mp4) |
| v2 policy, failures | [`media/v2_seed40000_fail.mp4`](media/v2_seed40000_fail.mp4) (sprays 5.0 cm off), [`media/v2_seed40004_fail.mp4`](media/v2_seed40004_fail.mp4) (drops the bottle, never sprays) |
| v1 policy, success | [`media/v1_seed40003_ok.mp4`](media/v1_seed40003_ok.mp4) |
| v1 policy, failures | [`media/v1_seed40000_fail.mp4`](media/v1_seed40000_fail.mp4), [`media/v1_seed40013_fail.mp4`](media/v1_seed40013_fail.mp4) |
| v2 target visibility check | [`media/v2_target_visibility.png`](media/v2_target_visibility.png) |

Video panels, left to right: debug view, head camera (policy input), wrist camera (policy input).

## Roadmap

Sim, before hardware:
- [x] v1: baseline ACT (13%)
- [x] v2: visible target at t=0, gripper load in state (13%; more sprays, closer misses)
- [ ] v3: detect the target in the first frame and append its table xy to the state
- [ ] Per-frame camera jitter and table-height randomization
- [ ] Recovery demos: perturb the expert mid-episode
- [ ] Imperfect-motor stress test (`sim/motors.py`), as done for the broom
- [ ] Eval on 50+ seeds with confidence intervals
- [ ] Safety wrapper between policy and robot (joint, velocity and workspace limits, watchdog); count safe vs unsafe failures

When hardware is ready:
- [ ] Calibrate; fit the motor model from commanded-vs-read servo logs
- [ ] Measure trigger force and spring stiffness; update the sim
- [ ] Zero-shot test of the sim policy; log failure types
- [ ] Teleop about 50–100 real demos; compare real-only, sim+real, and sim-pretrain → real fine-tune

## Layout

- `sim/spray_env.py`: bottle model. The trigger is a prismatic slide with a pre-loaded spring; squeezing past `SPRAY_FRAC` of its travel fires one spray.
- `sim/spray.py`: episode, randomization, closed-loop expert, spray-event model.
- `sim/motors.py`: imperfect servo model (offset, backlash, jitter, drift, late packets, encoder quantization). It is optional and off by default here.
- `sim/gen_spray.py`, `sim/to_lerobot.py`, `sim/agg.py`, `sim/eval_spray.py`: the pipeline steps.
- `sim/run_spray.sh`, `sim/run_spray2.sh`: the end-to-end v1 and v2 runs.
- `diagnostics/`: scripts used to tune the grasp, the jaw pads and the reach.
- `results/`: raw per-episode eval JSON.

## Known limitations

- Trigger force and spring stiffness are guesses; they are not yet measured on the real bottle.
- Paths assume the lab workstation layout (`/home/gixadmin/balni_sim/broom`).
- `balni_env.py` still has the base–table collision quirk noted in the broom repo.
