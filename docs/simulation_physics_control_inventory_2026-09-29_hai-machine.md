# Simulation physics, control, and decision checkpoints

Date: 2026-09-29. Machine: hai-machine.

Scope: the seven simulation tasks, their physical setup, executed controllers,
and the simulator states at which action selection should begin. Checkpoints,
latent groups, training splits, cluster paths, and real-robot experiments are out
of scope. Existing collectors and datasets were not changed.

Evidence: previously inspected local generation sources and configurations,
state-restoration APIs, and one raw Parquet episode per task. No simulator
rollout or deterministic branch-restoration test was run for this inventory.

## 1. Decision checkpoints

Frame numbers below are zero-based, relative to the recorded episode. They are
not necessarily environment step counters or physics-substep counters.

The decision checkpoint is the state corresponding to the FIRST observation in
the Query, not the collision, peak velocity, or first visibly moving object.
Pause by not advancing the simulator. Sending zero actions while a model thinks
is NOT a pause: it advances time and changes the physical state.

| Task | Requested Query observations | Decision state | Subsequent execution |
| --- | --- | --- | --- |
| Friction | 65..105 inclusive, stride 1, 41 observations | Recorded observation 65, before action 65 | Finish descent; push begins at action 70; event-triggered stop; object slides |
| Multi Background | 65..105 inclusive, stride 1, 41 observations | Recorded observation 65, before action 65 | Same event80 sequence; preserve the selected background and canonical physics |
| Gravity | 0..60 inclusive, stride 1, 61 observations | Initial MuJoCo state at recorded observation 0 | Wait until the launch time, inject the selected initial velocity, follow the guide, release, then fall and land |
| Mass Collision | 0..60 inclusive, stride 1, 61 observations | Prepared contact state at recorded observation 0, before launch action 0 | Launch projectile, brake the robot, collide with target, and observe target motion |
| Mass x Friction | 0..60 inclusive, stride 1, 61 observations | Prepared contact state at recorded observation 0, before launch action 0 | Same launch sequence with the selected mass and target-contact friction |
| Mass Balance | 40,42,...,120, 41 observations | Recorded observation 40, before action 40 | Finish approach, insert under beam, lift and develop tilt |
| Light Switch | k..k+32, stride 1, 33 observations | State producing recorded observation k; k is specific to the selected press and Query | Continue approach, press, process the lamp event, then continue motion |

For the LIBERO collectors above, observations are recorded before the associated
action is executed. The Light Switch recording wrapper uses post-step
observations instead; its row action produced that observation. A replay
adapter must preserve this distinction.

### 1.1 Friction and Multi Background

The preparation schedule is approach 0..34 and descend 35..69. Thus observation
65 is still in descent, with five original control actions remaining before the
push begins at action 70. Do not initialize the decision state directly at 70.

The event-stop frame is rollout-dependent. The nominal push duration and the
contact-trigger logic both matter; an approximate end frame must not replace
the actual trigger. For each branch preserve the event loop's contact frame,
forced-stop flag, initial object x, and controller/script caches.

The first raw episode of each task confirms:

| Row | Friction dx | Multi Background dx |
| --- | --- | --- |
| 65 | -0.07828543 | -0.07828543 |
| 69 | -0.06405460 | -0.06405460 |
| 70 | 0.04000000 | 0.04000000 |
| 71 | 0.08000000 | 0.08000000 |
| 79 | 0.08000000 | 0.08000000 |
| 85 | 0 | 0 |
| 105 | 0 | 0 |

These are normalized controller commands, not physical velocities. This sample
locates the approach-to-push boundary; it does not assert identical outcomes
for every background or action.

### 1.2 Gravity: launch is not guide release

The launch is scheduled at 0.40 s, nominal frame 8 at 20 FPS. The recorded first
episode has vx approximately zero at observation 8 and vx=0.20 m/s at observation
9. Velocity injection occurs during the interval after the observation at
0.40 s, before the next recorded observation.

The later guide-release event is position-based: cube x reaches 0.027 m. The
cube starts at x=-0.16 m, so the guided travel is 0.187 m and its duration depends
on the selected launch speed. Free fall does not begin at a universal frame 8.

At decision state 0 the candidate action is a launch-speed parameter. Keep the
original pre-roll and launch scheduler instead of assigning the candidate
velocity immediately at time zero.

### 1.3 Double-box tasks: prepared state and terminal observation

Recorded observation 0 is AFTER the unrecorded setup: reset, mass/contact setup,
exact placement, robot-projectile contact establishment, and final placement.
It is not a bare environment reset. Freeze before the first launch action.

Both inspected raw episodes contain 60 rows, indexed 0..59. Their first action
is dx=0.266 (=0.7*0.38), the next is dx=0.38, and action 6 begins the brake with
dx=-0.8. There is no stored observation row 60 in these files.

A live rollout can legitimately produce 61 states from 60 transitions:
S0, action0, S1, ..., action59, S60. To evaluate a genuine 0..60 Query, capture
the terminal S60 after action59. Do not invent stored row 60, silently duplicate
row 59, or execute an extra action60 to obtain that terminal observation.

The supplied expected collision timing of roughly frames 3..6 is not a fixed
decision point. The inspected Parquet rows do not contain the full box state or
contact trace, so that timing was not independently measured in this audit.
Monitor the original collector's object/contact signals during live execution.

### 1.4 Mass Balance: preserve the full-rate controller

| Phase | Original recorded action indices |
| --- | --- |
| Approach | 0..43 |
| Insert under beam | 44..81 |
| Lift | 82..125 |
| Hold | 126..149 |

Raw actions change their insertion target at row 44 and lift target at row 82.
Observation 40 therefore precedes insertion by four original control steps.
The Query ends at 120, during lift, not during the final hold phase.

The 20 pregrip settling steps are not recorded as episode frames. Do not set an
environment counter to 40 merely because the recorded frame is 40; preserve the
counter obtained by replaying the original initialization and prefix.

Stride 2 means sample every second observation while keeping the original
20 Hz controller and all intervening physics steps. For observations 40..120,
execute the 80 original transitions 40..119 and sample 41 states. An absolute
EEF goal held across two steps still requires feedback-to-delta conversion on
each step, using the updated actual EEF position.

### 1.5 Light Switch: event-specific start and post-step alignment

There is no single global pause frame for all presses. Let e be the event's
recorded observation index and p its position inside the Query. Then k=e-p.
The supplied p range of 11..22 does not identify one unique k; preserve the
actual Query start for each selected event.

In the inspected first episode, the first lamp toggle is visible at row 71.
The red-button depth is 0.00398267 m at row 70 and 0.00996194 m at row 71; the
lamp changes from on to off at row 71. If p=16 were selected, the corresponding
Query would be rows 55..87. This is an example, not an assertion about the
formal evaluator's chosen event offset.

Snapshot after the step producing post-step observation k. The original next
action is row k+1, not row k again. Preserve the button press/release latch and
lamp state, including state from earlier presses in the same episode.

The recorder labels observations at 30 FPS. The installed ManiSkill
[SimConfig defaults](/home/yininghong/chenyuan/TTT-physics/repos/robomme_benchmark/.venv/lib/python3.11/site-packages/mani_skill/utils/structs/types.py:76)
are sim_freq=100 and control_freq=20. Recorder FPS alone is not evidence of the
effective physical control rate. A live adapter must read the instantiated
environment's effective control frequency; do not change it to 30 merely to
match the saved video timestamps.

### 1.6 States, actions, and Query endpoints

For a pre-step recording, row i contains (Si, ui), and ui advances Si to Si+1.
A Query of N consecutive STATES contains N-1 transitions. A Query of N
(pre-observation, action) PAIRS contains N actions and ends one state later.
The evaluator must declare which contract it uses. These are different even
when the arrays have the same apparent temporal length.

The decision-state locations above do not depend on this endpoint choice, but
the final predicted/observed frame does. In particular, 41 states at 65..105
require actions 65..104, and 61 states at 0..60 require actions 0..59.

## 2. Shared LIBERO execution controller

Execution chain:
[LiberoPushBoxEnv](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/ttt4dynamics/push_box_libero.py:190)
-> [OffScreenRenderEnv](/home/yininghong/chenyuan/TTT-physics/repos/LIBERO/libero/libero/envs/env_wrapper.py:152)
-> robosuite OSC_POSE -> Panda joint torques -> MuJoCo.

The inspected
[OSC configuration](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/.venv/lib/python3.10/site-packages/robosuite/controllers/config/osc_pose.json)
has input limits +/-1, translation output limits +/-0.05 m, orientation output
limits +/-0.5 rad, kp=150, damping_ratio=1, fixed impedance, control_delta=true,
uncoupled position/orientation, and no interpolator. The
[OSC implementation](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/.venv/lib/python3.10/site-packages/robosuite/controllers/osc.py:202)
scales commands, creates pose goals, and computes joint torques.

The LIBERO cases use a 20 Hz policy step. Task-specific translation output
scales are applied on top of the base mapping. Thus dx is a normalized command;
A is not a force in newtons or a velocity in m/s. Actual motion depends on the
closed-loop controller, contacts, and rigid-body dynamics.

The common saved delta-action order is [dx,dy,dz,dax,day,daz,gripper_open].
The collector's gripper mapping is saved_open=(1-native_gripper)/2. Zero
rotation commands mean no commanded rotation increment, not a zero observed
quaternion.

## 3. Physical configurations and task-specific control

### 3.1 Friction

Sources: [collector](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_push_box_event_tap_segmented80_10action_lerobot_2026-07-05_hai-machine.py),
[base configuration](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/configs/libero_push_box_70fric_9action_fixed_scene_highforce_2026-07-02_hai-machine.json),
and [fixed-scene pulse implementation](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_push_box_70fric_9action_fixed_scene_hidden_lerobot_hai-machine.py:74).

- Native Panda gripper and cream_cheese_1 target; no rigid pushing board.
- BDDL nominal initial xy=(-0.245,-0.035) m; use the original placement/reset code rather than treating this nominal region center as a complete compiled free-joint pose.
- Sliding mu grid: linspace(0.002,0.05,30,endpoint=false), linspace(0.05,0.15,40,endpoint=false), linspace(0.15,0.20,10,endpoint=true).
- The shared contact setter changes both target and table geoms to friction=[mu,0.004,0.0001].
- Preparation: 35 approach steps, 35 descend steps; configured gain=7, command cap=0.70, action-change cap=0.14. Preserve the shared non-push compensation and action limiting, not just these raw configured numbers.
- Collector overrides the contact offset to -0.160 m and the action table to the values below.

| Action ID | A | Nominal push steps |
| --- | --- | --- |
| 0 | 0.08 | 16 |
| 1 | 0.11 | 12 |
| 2 | 0.14 | 10 |
| 3 | 0.17 | 10 |
| 4 | 0.21 | 10 |
| 5 | 0.26 | 10 |
| 6 | 0.32 | 10 |
| 7 | 0.34 | 10 |
| 8 | 0.36 | 10 |
| 9 | 0.50 | 10 |

Pulse profile: [0.5] + [1]*(n-3) + [0.5,0]. X command is A times this profile;
y/z use clipped positional feedback. The imported fixed-scene module overrides
the shared environment's original sine impulse function.

Translation controller scale ramps to 10 over two push steps: 5.5 on the first,
10 on the second. Contact is detected by forward displacement >0.001 m or
abs(vx)>0.03 m/s. Stop is triggered when abs(vx)>=max(0.03,2.2*A), or three
recorded steps have elapsed since contact. The next action has zero Cartesian
and rotation commands and retains the gripper command. Collisions remain enabled.

### 3.2 Gravity

Sources: [collector and guide override](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_change_gravity_segmented80_10speed_lerobot_v21_2026-07-10_hai-machine.py),
[MJCF scene template](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/render_libero_gravity_platform_demos_hai-machine.py:59).

- Native MuJoCo scene, not a LIBERO robot task; simulation timestep 0.002 s and RK4 integration.
- Cube side 0.05 m, mass 0.20 kg; platform top z=0.225 m, tabletop z=0, cube center initially (-0.16,0,0.25) m.
- 80 gravity values spanning 0.25..50 m/s^2, uniformly spaced in 1/sqrt(g).
- Ten launch speeds linearly spaced from 0.20 to 1.40 m/s.
- Platform/cube friction is [0.00001,0.000005,0.000005]; landing table extends to x=2.25 m.
- Pre-roll 0.40 s; launch injects cube qvel_x once. The guide manually advances the horizontal state and preserves z/orientation until x=0.027 m, then normal MuJoCo stepping resumes.
- Saved action is [selected_launch_speed,0,0,0,0,0,0], constant within the episode; this is a scheduler parameter, not a per-frame EEF command.
- Record at 20 FPS and end shortly after first table contact, retaining six post-contact frames.

### 3.3 Mass Collision

Sources: [30-mass collector](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_two_box_mass_linear_theory_30mass_noleak_lerobot_2026-08-27_hai-machine.py),
[configuration](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/configs/libero_two_box_mass_linear_theory_30mass_noleak_2026-08-27_hai-machine.json),
[base launch collector](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_two_box_collision_9speed_20mass_linear_theory_distance_lerobot_2026-07-17_hai-machine.py:140),
and [object/contact/controller helpers](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/render_libero_two_box_collision_mass_demo_2026-07-16_hai-machine.py).

- Projectile mass 0.25 kg; target masses span 0.01..2 kg, using 20 configured masses plus ten stratified samples in q=1/(target_mass+0.25)^2 with seed 20260827.
- Projectile initial xy=(-0.30,0) m; target xy=(-0.12,0) m; center gap 0.18 m.
- Sliding friction 0.01; object geom priority 10 and table priority 0 in the 30-mass contact override.
- The 30-mass placement override fixes orientation to [1,0,0,0] in wxyz and uses the configured canonical height plus tiny mass-independent action-height offsets. Use that override, not only the base collector's placement.
- Mass updates scale both body mass and body inertia. Preserve the real contact-establishment prefix before recording.
- Translation controller scale is 4. Recorded rollout length is 60 control steps.

Shared double-box launch table:

| Action ID | A | Push steps |
| --- | --- | --- |
| 0 | 0.38 | 6 |
| 1 | 0.42 | 6 |
| 2 | 0.46 | 6 |
| 3 | 0.56 | 5 |
| 4 | 0.60 | 4 |
| 5 | 0.68 | 4 |
| 6 | 0.85 | 3 |
| 7 | 0.90 | 3 |
| 8 | 1.00 | 3 |

Launch envelope: [0.7] + [1]*(n-2) + [0.7]. Then x brake commands
[-0.8,-0.8,-0.4,0,0], followed by the collector's remaining explicit commands.
Replay all seven action components; the stored gripper component can change
between launch and later zero-command phases.

### 3.4 Mass Balance

Sources: [combined collector](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_mass_balance_30ratio_combined_split_lerobot_2026-09-02_hai-machine.py),
[workspace-random configuration](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/configs/mass_balance_workspace_random_30ratio_15support_450eps_combined_split_2026-09-02_hai-machine.json),
and [lifting rod XML](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/assets/short_lifting_rod_2026-07-21_hai-machine.xml).

- Thirty configured right/left end-mass ratios span 0.125..8; the exact values are in the linked configuration.
- Crossbar mass 0.024 kg, combined end masses 0.18 kg, total beam mass 0.204 kg. For ratio r, left_mass=0.18/(1+r) and right_mass=0.18*r/(1+r). End masses are at +/-0.15 m.
- Separately compiled XML objects retain the common visible geometry while changing end masses.
- Rod dimensions 0.18 x 0.04 x 0.024 m, mass 0.045 kg, XML friction=[1.40,0.010,0.001]. The task's configured beam/table sliding mu is 0.45.
- Beam nominal xy=(-0.05,0) m; x jitter +/-0.025 m and y jitter +/-0.06 m; nominal beam z=0.9 m.
- Fifteen support bins span -0.104..0.104 m; support and placement seeds are 2026072101 and 2026072102. Follow this collector's per-episode sampling, not another collector's reused support templates.
- Initialize a physically gripped rod, then settle for 20 unrecorded steps. No weld or suction attachment is used during the rollout.
- Staging backoff 0.115 m, gripper-to-support lever 0.045 m; under-beam rod-center z offset 0.026 m and lifted offset 0.105 m.

Saved action: [absolute_target_x,absolute_target_y,absolute_target_z,0,0,0,0].
Executed action: translation=clip(4*(absolute_target-actual_eef), +/-phase_cap),
rotation=0, native gripper=1. Caps are 1.0,0.24,0.16,0.16 for the 44,38,44,24
step phases. The saved zero rotation fields are placeholders; execution keeps
zero rotation increments. The adapter must not pass absolute xyz directly to OSC.

Nominal rod-minus-EEF z is -0.011161432256048931 m. Preserve this nominal-height
target construction. The workspace-random config must be explicitly selected
because the collector's default config is a different fixed-pose setup.

### 3.5 Mass x Friction

Sources: [balanced-environment collector](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_two_box_mass_friction_balanced100env_9action_lerobot_2026-07-18_hai-machine.py),
[configuration](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/configs/libero_two_box_mass_friction_balanced100env_9action_2026-07-18_hai-machine.json),
and [target friction router](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_two_box_mass_friction_boundary_3mass_3friction_9action_lerobot_2026-07-18_hai-machine.py:171).

- Same projectile mass, nominal xy positions, nine launch profiles, brake sequence, controller scale 4, and 60-step recording as the base double-box task.
- Twenty configured target masses span 0.01..2 kg.
- Target sliding mu values: 0.002,0.003,0.0045,0.006,0.008,0.01,0.013,0.017,0.022,0.028,0.035,0.043,0.052,0.062,0.073,0.085,0.098,0.113,0.131,0.15.
- Projectile and tabletop sliding mu remain 0.01. Target geom priority=10, projectile priority=9, table priority=0.
- Target priority also affects tangential target-projectile contact friction, not only target-table contact.
- The 100 physical parameter pairs are five disjoint 20-element matchings, using identity, reverse, and three random permutations with seed 20260718. They are not the full 20x20 grid.
- Do not silently import the separate 30-mass initialization override into this older joint-parameter collector.

### 3.6 Light Switch

Sources: [independent-controls collector](/home/yininghong/chenyuan/TTT-physics/repos/robomme_benchmark/scripts/collect_causal_light_switch_independent_controls_random8_lerobot_hai_machine.py),
[physical/causal environment](/home/yininghong/chenyuan/TTT-physics/repos/robomme_benchmark/src/robomme/robomme_env/CausalLightSwitchDIYHaiMachine.py:23),
[button subgoal motion](/home/yininghong/chenyuan/TTT-physics/repos/robomme_benchmark/src/robomme/robomme_env/utils/subgoal_planner_func.py:1675),
and [planner failure wrapper](/home/yininghong/chenyuan/TTT-physics/repos/robomme_benchmark/src/robomme/robomme_env/utils/planner_fail_safe.py).

- ManiSkill/SAPIEN environment with panda_wristcam, no initial joint-position noise.
- Fixed-close red button xy=(-0.12,-0.055) m and blue xy=(-0.12,0.055) m; separation 0.11 m.
- Buttons are physical spring-loaded joints. The inspected button construction uses scale 1.25, travel 0.012 m, stiffness 800, damping 40.
- Press threshold 0.005 m and release threshold 0.002 m provide event hysteresis.
- Independently select whether red and blue control the lamp; initial lamp state is randomized. A latched valid press toggles the lamp only for a controlling button. The lamp behavior is explicit task logic coupled to physical press detection.
- Eight random presses per episode; the no-pause option removes explicit waiting and repeated-close segments, not physics integration.
- Approach above a button at z=0.15 m, close the gripper, press, and return above it. Motion uses screw planning with RRTStar fallback.

Executed control is absolute joint targets under pd_joint_pos, not absolute EEF.
The collector's AbsoluteEEFActionTransform uses FK to save
[x,y,z,roll,pitch,yaw,gripper] in the robot-base frame, with metres and XYZ Euler
radians; angles are temporally unwrapped and gripper is -1 closed/+1 open.
Reproducing execution requires the original joint/planner path or an explicitly
validated EEF-to-controller adapter, not merely relabeling the controller.

The installed joint controller is
[PDJointPosController](/home/yininghong/chenyuan/TTT-physics/repos/robomme_benchmark/.venv/lib/python3.11/site-packages/mani_skill/agents/controllers/pd_joint_pos.py:15),
with the robot's
[controller configuration](/home/yininghong/chenyuan/TTT-physics/repos/robomme_benchmark/.venv/lib/python3.11/site-packages/mani_skill/agents/robots/panda/panda.py:77).

### 3.7 Multi Background

Sources: [five-background launcher](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_plus_push_box_event80_matched_physics_5randombackground_30friction_10action_1500eps_adaptive_end_lerobot_2026-08-19_hai-machine.sh),
[configuration](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/configs/libero_plus_push_box_event80_matched_physics_5randombackground_30friction_10action_1500eps_adaptive_end_2026-08-19_hai-machine.json),
[adaptive-end collector](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_plus_push_box_event80_matched_physics_adaptive_end_lerobot_2026-08-19_hai-machine.py),
and [matched-physics environment factory](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_plus_push_box_segmented40_3env_matched_physics_lerobot_2026-07-27_hai-machine.py:982).

- Fixed background IDs 13,15,17,19,29 from the available pool. Arena XML, wall/floor/table textures, lighting, and object appearance come from the linked config/presets.
- Thirty mu values use the event80 interval boundaries with 11,15,4 samples in the three segments, respectively. The ten action profiles and event-stop controller are the Friction profiles above.
- Restore the canonical collision body, body mass/inertia, free-joint pose, and Panda joint state. The canonical target mass is 0.006193808164454399 kg; box local half-size is [0.008936,0.021336,0.040608] m. Full canonical pose/inertia/joint arrays remain authoritative in the config.
- Butter, cream-cheese, and chocolate-pudding visual carriers do not introduce different physical target collision geometries. Visual overlay collisions are disabled and the overlay is synchronized to the physical target.
- The native gripper is used, with no pushing board. Refresh the initial-box cache after canonical placement so approach remains aligned with the actual collision body.
- Preserve the same physical environment when branching; only the candidate action may change.
- Adaptive end changes recording duration after the scene and EEF are stable, not the preceding push dynamics.

The
[native Plus setup](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/scripts/collect_libero_plus_push_box_native_gripper_preview_lerobot_2026-07-18_hai-machine.py:25)
pins the libero namespace to the independent LIBERO-plus source tree before
transitive imports. It shares dependencies with the LIBERO environment; do not
replace this namespace setup with an ordinary vanilla LIBERO import.

## 4. State required for pause, candidate branching, and execution

Existing collectors run continuous loops. Locating the decision frame does not
by itself provide a complete branch-safe checkpoint interface.

For each decision record preserve:

- Physical setup/config reference, case construction, seed, static scene/model parameters, and the exact initialization/prefix already executed.
- Recorded observation index, pre-step/post-step convention, policy-step counter, physics time, and Query stride/endpoints.
- Full simulator integration state, including positions, velocities, actuator/drive state, applied controls/forces, and relevant solver state; do not reset velocities at a mid-episode decision.
- Controller goals, scales, drive targets, script phase, action-smoothing caches, and any interpolation state.
- Task-local scheduler/event state: contact and forced-stop state, gravity launch/release scheduler, or button latches/lamp state and prior press history.
- RNG state and selected visual background when needed to regenerate the identical scene and observation.

The installed robosuite
[MjSim.get_state/set_state](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/.venv/lib/python3.10/site-packages/robosuite/utils/binding_utils.py:1140)
only save/restore time, qpos, and qvel. Its flattened state is NOT a complete
snapshot of the controller, applied controls, task-local flags, or solver state.
After restoration, derived controller observations also need synchronization;
the shared controller's
[update(force=True)](/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics/.venv/lib/python3.10/site-packages/robosuite/controllers/base_controller.py:125)
recomputes them but does not restore a lost goal or phase.

ManiSkill
[get_state_dict](/home/yininghong/chenyuan/TTT-physics/repos/robomme_benchmark/.venv/lib/python3.11/site-packages/mani_skill/envs/sapien_env.py:1265)
can include controller state, but this installed BaseEnv's set_state_dict path
only restores scene state. Explicitly restore controller state through
[agent.set_controller_state](/home/yininghong/chenyuan/TTT-physics/repos/robomme_benchmark/.venv/lib/python3.11/site-packages/mani_skill/agents/base_agent.py:343)
or the appropriate agent state API, plus the task-local lamp/latch/event fields.
The
[scene-state API](/home/yininghong/chenyuan/TTT-physics/repos/robomme_benchmark/.venv/lib/python3.11/site-packages/mani_skill/envs/scene.py:852)
does not include static actors, so scene reconstruction must retain the same
static layout and materials.

For an initial implementation, replaying the identical initialization and common
prefix independently for each candidate avoids relying on an incomplete generic
snapshot. This still needs a real replay-consistency check before use.

After candidate prediction/selection, restore the unchanged decision state and
execute only the selected candidate through the task's ORIGINAL control path.
Never continue from the terminal state of a hypothetical candidate branch.

## 5. Confirmation status

- Fixed decision locations are identified for Friction, Multi Background, Gravity, Mass Collision, Mass x Friction, and Mass Balance.
- Light Switch is event-specific: record the actual Query start k; the range 11..22 alone does not uniquely select it.
- Raw episodes confirm push onset 70, insertion onset 44, lift onset 82, the Gravity frame-8/frame-9 observation boundary, and the double-box 60-row endpoint issue.
- Control and state-restoration paths are source-identified. Complete deterministic pause/restore/candidate-branch execution has not been implemented or behaviorally validated by this inventory.

