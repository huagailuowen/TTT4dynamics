# TTT4dynamics

**Test-Time-Learnable Execution Memory for Dynamic Vision-Language-Action Control**

## Introduction

TTT4dynamics studies a concrete weakness of current streaming VLA policies in dynamic manipulation: they can react quickly to new observations, but they often do not maintain a stable sense of what they have already executed, how the local environment is changing, and how the next action chunk should continue the ongoing motion.

DynamicVLA is an important baseline for this problem. It reduces inference latency, overlaps action execution with model inference, and streams new action chunks into the robot control loop. This makes the robot more responsive to moving objects and changing observations. However, faster reaction alone does not solve temporal consistency. If each chunk is generated mainly from the latest observation, the robot can repeatedly re-align to a target, overwrite its previous intent, stall near an intermediate phase, or fail to adapt when the local motion pattern changes during execution.

Our current view is that the missing component is not a large explicit world model, a hand-designed object-centric state channel, or online finetuning of the whole VLA. The missing component is a lightweight execution memory that can be updated while the robot acts.

TTT4dynamics therefore uses three core ideas:

1. **Fast-WAM backbone**

   The first implementation uses Fast-WAM as the backbone instead of treating WAM/VLA choices as open. The backbone handles visual-language-action alignment, nominal action chunk generation, Fast-WAM-style video prediction, and low-latency control.

2. **Fast-WAM video prediction as world prediction**

   We do not introduce a new explicit `world-prediction token segment` in the first version. World prediction is represented through Fast-WAM-style video prediction and future-video latents. In other words, the model's expectation about future scene motion comes from video/future-latent modeling inside the backbone, not from a manually specified object-centric prediction interface.

3. **TTT-QKV SHE Adapter as execution memory**

   We add a small test-time-learnable memory component called the SHE Adapter, where `SHE` means `State / History / Execution`. In the first implementation this is not a new input interface. We keep Fast-WAM's original input `x` unchanged and insert a TTT layer inside the Transformer path as a gated residual module. The memory is updated through the TTT layer's fast weights, then read by the same hidden-state stream before the action head.

The central hypothesis is:

> A streaming VLA becomes more reliable in dynamic manipulation when Fast-WAM-style video/future latents provide an implicit world-prediction representation, while a small TTT-QKV execution memory is updated from recent transitions and conditions the next action chunk.

This design targets failure modes such as:

- repeated re-alignment caused by chunk overwriting;
- delayed inference changing when the next chunk should actually begin;
- objects sliding or drifting during approach or grasp;
- motion patterns that are exploitable within one environment but not known beforehand;
- mid-execution velocity or motion-pattern changes that require fast adaptation.

The project is intentionally scoped. TTT4dynamics is not trying to solve full symbolic replanning, full physical reasoning, tactile-heavy manipulation, semantic long-term memory, or full-backbone online adaptation. The first target is narrower: make a streaming dynamic manipulation policy more temporally coherent and more adaptive within an episode or short adaptation stream.

## Method

TTT4dynamics follows a lightweight training-centered architecture.

```text
Fast-WAM original inputs
        -> Fast-WAM backbone
        -> video backbone hidden state x_video
             -> gated TTT-QKV layer
             -> video/future latents as world-prediction representation
        -> action backbone hidden state x_action
             -> gated TTT-QKV layer
             -> action head
        -> next action chunk
```

### Backbone

The base model is temporarily fixed to Fast-WAM. We use its video prediction / future-latent path as the current world-prediction representation. The first TTT version inserts the layer into both sides of the model:

- the video backbone, where the TTT layer operates on the existing video hidden state `x_video`;
- the action backbone, where the TTT layer operates on the existing action hidden state `x_action`.

At inference time, the policy does not predict future video frames for control. It keeps the observation-side clean latent and uses the action pathway for low-latency control, while both backbones can still carry their own TTT fast-weight state.

### First Insertion Rule

The first version should not redesign the Fast-WAM input features.

`x_video` and `x_action` mean the existing hidden states produced by Fast-WAM at the insertion points. We do not initially concatenate hand-written fields such as previous chunks, elapsed time, executed prefixes, or object-motion summaries into either hidden state. Those signals can be introduced later only if ablations show the inserted TTT layers are insufficient.

The immediate implementation target is:

- keep Fast-WAM tokenizer, observation inputs, language inputs, robot-state inputs, and action-head interface unchanged;
- insert a gated TTT layer into the video backbone;
- insert a gated TTT layer into the action backbone;
- initialize the residual gate close to zero so the starting model behaves like the original Fast-WAM;
- update only the small TTT fast weights at test time;
- train or finetune the TTT projections and gate conservatively while keeping the backbone frozen or mostly frozen.

### TTT-QKV Layer

The memory mechanism follows the TTT Layers / One-Minute Video Generation style:

```text
train_view = theta_K x_branch
label_view = theta_V x_branch
L_inner = || f(train_view; W) - label_view ||^2
test_view = theta_Q x_branch
output = f(test_view; W_updated)
```

In TTT4dynamics, `x_branch` is not a newly engineered input vector. It is the existing Fast-WAM hidden state at the TTT insertion point, with one branch-specific instance for `x_video` and one for `x_action`. `W` is the fast memory learner inside that branch's SHE Adapter. In the first version, the outer loop mainly learns the branch-specific Q/K/V projections that define the internal self-supervised TTT task: `theta_K`, `theta_V`, and `theta_Q`. Residual gates and initialization can be trained conservatively if needed, but the Fast-WAM backbone remains frozen or mostly frozen. During inner-loop updates, only the small TTT learner / fast weights are updated.

The TTT layer should not be treated as a normal external MLP attached after the action head. It is inserted into the Transformer backbone as a gated residual sub-layer, following the TTT Layers style.

First implementation:

- insert one gated TTT-QKV branch into the video backbone;
- insert one gated TTT-QKV branch into the action backbone;
- keep video/action TTT fast weights separate at first, so each branch learns memory in its own representation space;
- initialize residual gates close to zero;
- train primarily the Q/K/V projections that define the inner self-supervised task; keep gates / initialization conservative if they are trained at all;
- keep the backbone frozen or mostly frozen for stability.

Cross-branch extension:

- insert a `video expert` TTT branch to write observation-transition, video-latent, future-latent, and motion evidence;
- insert an `action expert` TTT branch so action tokens and execution tokens read the updated SHE memory before generating the next action chunk.

### Training

The model should be trained in the same style in which it will be used: update while acting.

Stage 0: start from a Fast-WAM backbone trained with behavior cloning and Fast-WAM-style video prediction.

Stage 1: insert TTT-QKV SHE layers into both the video backbone and action backbone with conservative gated residual initialization.

Stage 2: run simulated inner loops along dynamic trajectories. At each step, the model predicts an action chunk, observes the next real transition, updates the TTT learner with a self-supervised transition loss, and uses the updated memory for the next action. Because inference does not predict future video frames, the inner-loop self-supervised loss should not include video future-frame prediction. The inner loop should use real observations, robot state, executed actions, and the action-expert side of the model.

Stage 3: optimize a minimal first-version outer objective:

```text
L = L_action
  + lambda_video * L_video_prediction
```

`L_action` trains post-update action generation. `L_video_prediction` preserves Fast-WAM's world-prediction representation as a training-time signal. The parameters optimized by this outer loop are primarily the Q/K/V projections and the small components defining the internal TTT self-supervised task, not the whole Fast-WAM backbone. Motion consistency, recovery preference, and rollout rewards are later extensions, not first-version losses.

### Trajectory Organization

Training trajectories do not have to be single independent episodes. They should follow the dynamic data types we construct.

- **Single episode**: tests local execution continuity and repair-like behavior.
- **Repeated short episodes under the same motion regime**: allows memory carry-over so the model can exploit reusable environment dynamics.
- **Mid-stream velocity or pattern change**: memory should not be immediately reset; the TTT learner must overwrite stale evidence.
- **Unrelated scene or task switch**: fast weights should be reset, or a boundary/reset token should tell the model not to carry memory.

This reset/carry rule is part of the training design. It should not be hard-coded as “reset after every episode.”

## Released Simulation Datasets

These are the simulation datasets behind the released world-model checkpoints: the T2-z simulation main table plus the two rebuttal models. Each full dataset is archived on ModelScope as `huagailuowen/T2-z-ckpt/dataset/<checkpoint>.tar.zst`; `dataset/SOURCES.tsv` there records the original path, file count and SHA256. All datasets are LeRobot v2.1.

| Checkpoint | Task | Dataset | Episodes | Simulator / env code | Collector and config |
| --- | --- | --- | ---: | --- | --- |
| `sim_pushbox_friction` | Push-box friction (Event80) | `libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine` | 800 | LIBERO + `ttt4dynamics/push_box_libero.py` | `scripts/collect_libero_push_box_event_tap_segmented80_10action_lerobot_2026-07-05_hai-machine.py`; `configs/libero_push_box_70fric_9action_fixed_scene_highforce_2026-07-02_hai-machine.json` |
| `sim_gravity` | Gravity platform | `change_gravity_lerobot_v21` | 800 | LIBERO / MuJoCo (gravity set per episode, hidden from video and task text) | `scripts/collect_libero_change_gravity_segmented80_10speed_lerobot_v21_2026-07-10_hai-machine.py` |
| `sim_mass_collision` | Two-box collision, 30 masses | `libero_two_box_collision_9speed_30mass_linear_theory_distance_noleak_270eps_lerobot_2026-08-27_hai-machine` | 270 | LIBERO + `ttt4dynamics/push_box_libero.py` | `scripts/collect_libero_two_box_mass_linear_theory_30mass_noleak_lerobot_2026-08-27_hai-machine.py` (reuses `..._20mass_linear_theory_distance_lerobot_2026-07-17_hai-machine.py`); `configs/libero_two_box_mass_linear_theory_30mass_noleak_2026-08-27_hai-machine.json` |
| `sim_light_switch` | Light switch, independent controls | `robomme_light_switch_independent_controls_random8_fixed_close_buttons_no_pause_random_initial_absolute_eef_200eps_hai-machine_lerobot` | 200 | RoboMME (ManiSkill 3.0.0b21, SAPIEN 3.0.2); **not in this repo** | [`huagailuowen/RoboMME`](https://github.com/huagailuowen/RoboMME) `scripts/collect_causal_light_switch_independent_controls_random8_lerobot_hai_machine.py` (commit `85e7367`) |
| `sim_mass_balance` | Mass balance beam, 30 ratios | `libero_mass_balance_workspace_random_30ratio_15support_450eps_combined_train20_test10_nominal_z_absolute_eef_lerobot_2026-09-02_hai-machine` | 450 | LIBERO + `ttt4dynamics/push_box_libero.py` + generated beam XML/BDDL | `scripts/collect_libero_mass_balance_30ratio_combined_split_lerobot_2026-09-02_hai-machine.py --config configs/mass_balance_workspace_random_30ratio_15support_450eps_combined_split_2026-09-02_hai-machine.json` |
| `sim_mass_friction` | Two-box mass x friction, 100 envs | `libero_two_box_mass_friction_balanced100env_9action_900eps_lerobot_2026-07-18_hai-machine` | 900 | LIBERO + `ttt4dynamics/push_box_libero.py` | `scripts/collect_libero_two_box_mass_friction_balanced100env_9action_lerobot_2026-07-18_hai-machine.py` (reuses `..._boundary_3mass_3friction_9action_...py`); `configs/libero_two_box_mass_friction_balanced100env_9action_2026-07-18_hai-machine.json` |
| `sim_multi_background` | Push-box friction, 5 random backgrounds | `libero_plus_push_box_event80_matched_physics_5randombackground_30friction_10action_1500eps_adaptive_end_2026-08-19_hai-machine` | 1500 | LIBERO-plus scenes + `assets/libero_plus_event80_overlay/` | `scripts/collect_libero_plus_push_box_event80_matched_physics_5randombackground_30friction_10action_1500eps_adaptive_end_lerobot_2026-08-19_hai-machine.sh`, which runs `..._adaptive_end_lerobot_2026-08-19_hai-machine.py` through `run_libero_plus_without_optional_magickwand_2026-08-05_hai-machine.py`; config of the same name in `configs/` |
| `rebuttal_friction_main120` | Push-box friction, fixed actions, 120 frames | `libero_push_box_fixed_actions_segmented80_10action_hidden_main120_mjpeg_lerobot_2026-11-08_hai-machine` | 800 | LIBERO + the Event80 collector | `scripts/collect_libero_event80_main120_mjpeg_parallel4_2026-11-08_hai-machine.py` (4 workers), which runs `collect_libero_event80_fixed_actions_main120_mjpeg_2026-11-08_hai-machine.py` (builds on `..._ffv1_preview_...py` and the 2026-07-05 Event80 collector); configs `libero_event80_main120_mjpeg_parallel4_...json`, `libero_event80_fixed_actions_main120_mjpeg_...json` |
| `rebuttal_mass_friction_canonical` | Two-box mass x friction, canonical initial state, framewise | `libero_two_box_canonical_framewise_900eps_lerobot` | 900 | LIBERO + the 2026-07-18 mass x friction collector | `scripts/collect_libero_two_box_mass_friction_canonical_framewise_lerobot_2026-10-21_hai-machine.py` + `scripts/libero_two_box_canonical_initial_state_2026-10-21_hai-machine.py`; `configs/libero_two_box_mass_friction_canonical_framewise_2026-10-21_hai-machine.json` |

Environment code versions used for collection:

- LIBERO: `Lifelong-Robot-Learning/LIBERO` at `8f1084e`, with robosuite 1.4.0 and MuJoCo 2.3.7. The runtime config is `configs/libero_runtime_2026-07-18_hai-machine/config.yaml` (passed through `LIBERO_CONFIG_PATH`).
- LIBERO-plus (multi-background only): `sylvestf/LIBERO-plus` at `4976dc3`.
- RoboMME (light switch only): `huagailuowen/RoboMME` at `85e7367`, with ManiSkill 3.0.0b21 and SAPIEN 3.0.2.
- LeRobot writer: the vendored LeRobot dataset code in FastWAM (`huagailuowen/FastWAM-TTT` at `8c7371d`).

Collectors write absolute output paths from the original machine into their metadata. To regenerate a dataset, set `--output-root` (or `--output` for mass balance). The rebuttal friction launcher instead reads `output_root` from its config and is driven with `--launch`, `--status` and `--merge`.

## Contributions

- Uses Fast-WAM-style video prediction / future-video latents as the initial world-prediction representation for dynamic VLA control.
- Introduces a small Transformer-inserted TTT-QKV SHE Adapter as test-time-learnable execution memory.
- Trains the policy with update-while-acting inner loops and post-update outer losses, instead of treating behavior cloning as isolated action-chunk prediction.
- Defines dynamic trajectory streams that force the model to preserve intent, adapt to exploitable motion patterns, and overwrite stale memory when dynamics change.

## Experiments

### LIBERO Push-Box Friction Adaptation

The push-box friction environment is the first test case for physical-property adaptation. It uses a real LIBERO / MuJoCo simulation instead of applying a synthetic force to the object. The robot closes the gripper, moves the end effector to the side of a box, performs a short forward push, then retreats while the box slides freely on the table.

The implementation lives in:

- `ttt4dynamics/push_box_libero.py`: LIBERO environment wrapper and scripted pusher controller.
- `scripts/generate_libero_push_box_adaptation_dataset.py`: generates BDDL files, builds source/adaptation friction groups, calibrates push settings, and writes a case config.
- `scripts/render_libero_push_box_friction_cases.py`: renders configured cases into per-case videos plus a comparison video and `metadata.json`.

The physical friction is set through MuJoCo geom friction on the box and table collision geoms. The generated task varies `friction_mu`, object start position, and target position while keeping the push stroke fixed and short. This makes the task depend on physical properties rather than on a long deterministic robot sweep.

Important control rule: do not use a large global controller output scale as the main adaptation variable. Large controller scaling can make the OSC / IK solver unstable and produce joint-angle jumps, especially after the push when the arm retreats or settles. The fixed-control version keeps global controller output scaling disabled by default and uses a short one-shot impulse push:

- fixed short push stroke;
- positive x-only impulse during the push phase, with no x-axis feedback chase;
- weak y/z hold to maintain contact alignment;
- bounded action caps and bounded per-step action deltas;
- calibration over `pusher_push_steps`, `pusher_push_controller_scale`, and `pusher_push_action_end`;
- `controller_output_scale = 1.0` and `enable_controller_output_scaling = false` by default.

The detailed generation recipe and currently selected high-friction cases are documented in `dataset.md`.

Example generation command:

```bash
MUJOCO_GL=egl \
PYTHONPATH=/path/to/LIBERO:/path/to/TTT4dynamics \
/path/to/FastWAM/.venv/bin/python \
  scripts/generate_libero_push_box_adaptation_dataset.py \
  --output configs/libero_push_box_adaptation_dataset_fixed_control.json \
  --bddl-dir generated_bddl/push_box_adaptation_dataset_fixed_control \
  --source-friction 0.006 \
  --source-count 4 \
  --adapt-count-per-group 4 \
  --adapt-frictions 0.005 0.0075 0.01 \
  --push-distance-x 0.10 \
  --target-radius 0.025 \
  --max-steps 260 \
  --camera-resolution 256 \
  --calibration-resolution 32 \
  --successes-before-stop 2 \
  --max-calibration-trials 80 \
  --allow-unsolved
```

Example rendering command:

```bash
MUJOCO_GL=egl \
PYTHONPATH=/path/to/LIBERO:/path/to/TTT4dynamics \
/path/to/FastWAM/.venv/bin/python \
  scripts/render_libero_push_box_friction_cases.py \
  --cases configs/libero_push_box_adaptation_dataset_fixed_control.json \
  --output-dir outputs/libero_push_box_fixed_control_adaptation_compare \
  --camera both \
  --comparison-cols 4 \
  --fps 20
```

When a friction / geometry pair cannot be solved with the short-stroke stable controller, keep it as a near miss or narrow the friction range. Do not recover success by increasing global controller scale to a large value, because that produces demonstrations that are physically misleading and hard for the policy to learn.
