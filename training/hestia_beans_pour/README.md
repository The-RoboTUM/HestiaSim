# hestia_beans_pour

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The registered tasks are:
- `HestiaBeansPour-Franka-Pour` — Franka Panda pours rigid beans from one cup into another (Isaac Sim PhysX)
- `HestiaBeansPour-Franka-Kitchen-Pour` — the same Franka pours beans from a container on the wooden board of the
  Hestia kitchen's left table into the mixer's chute (see [Kitchen beans pour](#kitchen-beans-pour))
- `HestiaBeansPour-Balance-Cartpole`
- `HestiaBeansPour-Balance-Cartpole-Direct`
- `HestiaBeansPour-Balance-Marl-Cartpole-Direct`

## Franka beans pour

`HestiaBeansPour-Franka-Pour` (in `src/hestia_beans_pour/tasks/pour`) is a rigid-body port of Isaac Lab's
`IsaacContrib-Franka-Pour`. It keeps the same scene: Franka Panda, SeattleLab table, and the source and receiver cups
from the published `franka_pour_cups.usda`. It also keeps the same actions, observations, terminal-sparse reward, and
adaptive reset-dataset curriculum. The differences are:

- **Physics:** Isaac Sim PhysX (`PhysxCfg`, 240 Hz physics, 30 Hz control) instead of Newton MJWarp + MPM.
- **Media:** the granular MPM fluid is replaced by individual rigid beans (one PhysX rigid body each), grouped in a
  `RigidObjectCollection`. With the defaults, 54 spheres of 5 mm radius fill 70% of the source cup.
- **Cup colliders:** the cups USD was authored for Newton (solid grasp proxy, particle-only meshes). At spawn time
  those colliders are replaced by hollow five-box colliders, so beans rest inside both cups. The outer envelope is
  unchanged, so grasp states in the reset dataset still apply.
- **Robot:** the PhysX payload of the same Franka USD with convex-hull colliders. MuJoCo gravity compensation is
  replaced by disabling gravity on the robot links.
- **Reset dataset:** the published 20,000-row Franka Pour reset artifact is reused for its rigid robot and cup states.
  Only those contract fields are validated. Beans are placed on a lattice in the restored source-cup frame.

The task needs Isaac Sim, so always pass the `isaacsim` extra:

```bash
uv sync --extra isaacsim

# Smoke test
uv run --extra isaacsim isaaclab random_agent --task HestiaBeansPour-Franka-Pour --num_envs 16

# Train (rsl_rl) and play
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task HestiaBeansPour-Franka-Pour \
  --num_envs 1024 --max_iterations 3000
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task HestiaBeansPour-Franka-Pour \
  --checkpoint latest --num_envs 1 --visualizer kit
```

The beans are configurable from the command line. The bean collection is rebuilt from these values when the
environment is created:

```bash
# 30 elongated capsule beans, 60% of them must reach the receiver
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task HestiaBeansPour-Franka-Pour \
  env.bean_shape=capsule env.bean_radius=0.004 env.bean_length=0.004 env.num_beans=30 env.pour_target_frac=0.6
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `env.bean_shape` | `sphere` | `sphere` or `capsule` |
| `env.bean_radius` / `env.bean_length` | `0.005` / `0.004` m | radius; capsule cylinder length |
| `env.bean_mass` | `0.0006` kg | mass of one bean |
| `env.bean_friction` / `env.bean_restitution` | `0.5` / `0.05` | contact material |
| `env.bean_fill_level` | `0.70` | lattice fill height as a fraction of the cup cavity |
| `env.num_beans` | `None` | exact bean count (`None` fills up to `bean_fill_level`) |
| `env.pour_target_frac` | `0.70` | fraction of beans that must be in the receiver for success |
| `env.max_spill_fraction` | `0.10` | spilled fraction that terminates the episode |

Each bean is a separate rigid body, so the cost grows with `num_envs × num_beans`. On an RTX 5090, 1024 envs with 54
beans run at about 9,000 env-steps/s.

## Kitchen beans pour

`HestiaBeansPour-Franka-Kitchen-Pour` (in `src/hestia_beans_pour/tasks/kitchen_pour`) puts the pour task's robot and
the real bean container (`components/container02`) into the Hestia kitchen of `scenes/u_table_layout`, with the wooden
board, the mixer and the container on the left table as in the scene. It is simulated
with **Isaac Sim's PhysX** (`isaaclab_physx.physics.PhysxCfg`, 240 Hz physics, 30 Hz control), so it needs the
`isaacsim` extra like the pour task:

- **Looks vs. physics (read this before changing geometry):** what you **see** are the components' own STL files
  from the repository, 1:1 (tables per version of layout v3: side tables `alu_table_no_brace_v1`, bottom table
  `alu_table_no_brace_v3`; board `wooden_board_v1_nov26`, adapter
  `panda_adapter_v1`, container `container02_v2`, gripper02 `gripper02_v2`, mixer `mum8_chute_v2.usda`). They are **visual only**, with no
  collision. What **collides** are **simplified boxes** generated in `layout.py` (`kitchen_statics_usda`,
  `container_collider_boxes`, `MIXER_COLLIDER_BOXES`); they are invisible while the meshes are shown. Keep it that
  way: PhysX needs convex shapes for moving bodies, and a convex hull or decomposition of the container or the mixer
  would close the cavity and the chute; the boxes follow the real walls to the millimetre and stay cheap with
  200 beans × 1024 envs. `visual_meshes.py` converts each STL (mm) to a USD in metres once (cached under
  `/tmp/hestia_kitchen_pour`) and the scene references it as an instanceable prim, so all environments share one
  copy. `env.visual_meshes=false` shows the collider boxes instead (to check the collisions). If a component's STL
  changes, update the path in `visual_meshes.VISUAL_PARTS`; if its shape changes, update the boxes in `layout.py`
  too.
- **Scene:** the three tables of the U in **layout v3** (`scenes/u_table_layout/u_layout_v3.py`; main read v2 from
  2026-12-19, before that v1): the bottom table is `aluprofil_table` v3 (v2: 15 mm wooden board on its top, top at
  695 mm, no back sheet; plus a mast with a cantilever, draft, above the arm's reach, no colliders), the two side
  tables are v1 (top at 680 mm) and reach 345 mm along the bottom table's ends from its front edge. The Panda stands on its adapter plate on the left table in the scene's mounting pose
  (x 1.131, y 0.304, z 0.69 m, facing +135°), the wooden board (575 × 763 × 19 mm, centre x 1.3415, y 1.035 m) lies on
  the left table, and the mixer (v2, Mana) on the board (x 1.417, y 1.035 m, bottom at z 0.699 m). All poses are read
  from `u_layout_v3.py` at start-up; the board, mixer and container come from the mixer station's module files
  (`scene.yaml` + `module/mixer_station/`), as the kitchen preview places them. The tables (per version: the bottom table's wooden board is one more box, it has
  no back sheet box), the board and the adapter collide as boxes generated from the same layout. The mixer's colliders are boxes too, so the chute hole stays open (the USD's convex
  decomposition closes it). The bowl and lid are part of one kinematic body.
- **Robot:** the pour task's Franka (`pour_env_cfg._robot_cfg()`: same USD, collision proxies, gains, gravity off)
  with the **gripper02 finger extensions** (Track 3, `components/gripper`) on both fingers: box colliders measured on
  the STL plus the STL as visual (`finger_extension.py`, placed as in `components/franka_panda/franka_cfg.py`
  `FINGER_EXTENSION`; the finger poses in the Isaac USD are not checked yet). The TCP moves to 5 mm above the
  extensions' tips, 0.175 m below the hand (standard fingers: 0.107). It starts in `ROBOT_SCENE_POSE` of the layout
  (sim draft: the pregrasp pose of the horizontal handle grasp). The actions are the same: filtered relative joint
  deltas plus a binary gripper; "close" drives the fingers to 0. The tip pads touch the handle at a finger joint sum
  of ~23 mm, so the fingers are pressed ~11.5 mm each into the finger drive of 3500 N/m (the USD's 350 N/m let the
  container twist out of the hand). The drive's effort limit sets the **grasp force: 20 N per finger**, as the real
  robot's force-controlled `grasp(force=20 N)` (teleop bridge, `grasp_force_n`). **Assumption, not measured:** the
  20 N is the normal force of each finger on the object (libfranka does not say per finger or total). In the sim
  only `panda_finger_joint1` has a drive and joint2 follows it, so the drive's limit is 40 N for 20 N on each finger
  (`kitchen_env_cfg._FINGER_GRASP_FORCE`, `_kitchen_robot_cfg`). ~70 N is the hand's maximum continuous grasp force,
  not the force used. Whether 20 N holds the full container while pouring is not tested on the real robot.
- **Container:** container02 v2 of `components/container02` (box 200 × 100 × 80 mm outside, 194 × 94 × 76 mm
  cavity, 3 mm walls, 4 mm floor, plus a solid dovetail handle that sticks out 35 mm on one side; 235 × 100 mm
  footprint in all). It collides as 8 boxes in a generated USD (`layout.write_container_usda`; the handle as three
  pieces), measured from the STL, and shows the container02_v2 mesh. Mass 0.30 kg **estimated** from the CAD volume
  (not weighed; container01 weighed 0.16 kg), friction 0.5 (plain PLA print). It holds **200** Ø10 mm beans
  (~0.12 kg): one full layer of 17 × 8 and 64 on top (`env.num_beans`; 408 = three layers, about half full).
  The finger pads carry a high-friction material (static/dynamic 3.0, combine mode `max`, only on the two pad
  colliders; `kitchen_env_cfg.spawn_kitchen_franka`), standing in for high-friction tape on the real fingers. The
  container hangs ~11.5 cm beyond the pads and only the pads' friction keeps it from twisting about the finger axis:
  with 1.5 the loaded container swung to ~30° while lifting, with 3.0 it stays within ~5°. (Torsional patch friction,
  `layout.HANDLE_TORSIONAL_PATCH_RADIUS`, is also set on the handle and the pads but has no measurable effect.)
  It stands on the board in front of the mixer (x 1.0337, y 1.0175 m, z 0.699 m), its sides parallel to the board's
  edges and the handle on the side facing the robot (yaw −90°).
  The gripper (72.6 mm between the extensions' tips when open) cannot span the box, so the robot **grasps the handle
  with the gripper horizontal**, pointing along the handle into the container like the real robot, the tip pads on
  the handle where it is 15.6 mm wide, 20 mm below the rim (`layout.HANDLE_GRASP_POINT`, `HANDLE_GRASP_TCP_QUAT`).
  (Until 2026-12-18: container01 v2, grasped from above.)
- **Goal:** at least 85 % of the beans end up in the mixer (in the chute or the bowl). It fails if more than 15 % are
  spilled or the container falls off or tips over.
- **No cameras:** the actor sees only arm joint positions and velocities, finger positions, its gripper command, its
  last action and the time left. All of these are measured on the real robot. The critic also gets the privileged
  scene state (container pose, beans, task stage); it is only used in training.
- **Learning without a reset dataset:** the pour task's reset dataset was made for its own lab scene, so it does not
  fit the kitchen. Here episodes start at home (20 s; the scripted expert needs ~13 s). Learning is driven by the change of one bounded staged potential
  (approach the handle → grasp → lift → pouring lip above the chute → tilt). The *pouring lip* is the lowest point of
  the rim (the centre of the opening while upright), because the opening is much wider than the chute. Holding a state
  therefore earns nothing. On top come the change in delivered and spilled beans, a success bonus and a failure
  penalty.
- **Noise for deployment:** each reset moves the container by ±5 mm and ±3°, the mixer by ±5 mm and ±2°, and the arm's
  start pose by ±0.03 rad. The actor's observations get uniform sensor noise. The applied joint deltas get Gaussian
  actuation noise (σ 0.0003 rad; the delta acts as a joint velocity of ~stiffness/damping × delta, 50–150×, so this is
  ~0.5–1.5 mrad per control step; the former 0.002 rad made the hand wander by centimetres). All ranges are env-cfg fields (`cup_pos_noise`, `mixer_pos_noise`, …). The grasp
  point is 11.5 cm from the container's origin, so ±3° moves it by up to ±6 mm (plus the ±5 mm shift), mostly along
  the fingers' closing direction (~±2.8 cm of play around the 15.6 mm handle in the 72.6 mm opening).

### Where the container stands (for the real kitchen)

On the wooden board on the left table, in front of the mixer, **sides parallel to the board's edges, handle on the
side facing the robot** (yaw −90° in the env frame: the handle points across the board, towards the robot's
corner). Env frame: x 1.0337 m, y 1.0175 m, on the board top at z 0.699 m.

| | distance |
| --- | --- |
| centre of the 200 × 100 mm body's bottom → board edge at the table front | 7.4 cm |
| centre → the board's two long (763 mm) edges | 30.5 / 27.0 cm |
| closest footprint corner → board edge at the table front | 2.4 cm |
| box back wall → mixer's base plate | 17.2 cm |

The robot grasps the handle at x 1.0337 m, y 0.9025 m, z 0.759 m (env frame), 0.606 m from its joint-1 axis. The
numbers come from `layout.placement_report()` and `layout.real_setup_report()`; the spot is the container item in
`module/mixer_station/mixer_station.state.yaml` (read through `scenes/u_table_layout/u_layout_v3.py`). The ±5 mm / ±3° placement noise keeps it on the board and clear of the
mixer.

### Setting up the real kitchen (sim-to-real)

Set the real scene up like this, so it matches what the policy was trained on. All distances are in mm on the
**left table** (the robot's table). They are measured from two reference edges of its top: the **front edge**
(the edge facing the inside of the U) and the **near end** (the end touching the bottom table). The numbers come
from `layout.real_setup_report()`, which reads the same poses as the simulation. Re-run it after any layout change:

```bash
~/IsaacLab/.venv/bin/python -c "import hestia_beans_pour.tasks.kitchen_pour.layout as l; print(l.real_setup_report())"
```

| Object | What to measure | mm |
| --- | --- | --- |
| **Robot** (Panda on the Ø350 × 10 mm adapter plate) | plate edge → near end / → front edge | 0 (flush) / 50 |
| | joint-1 axis → near end / → front edge | 169 / 231 |
| | base height (table top 680 + plate 10) | 690 |
| | facing: turned 45° from "along the table, away from the near end" towards "straight out over the front edge" (diagonally into the U) | — |
| | start pose (rad): −0.106, 0.600, −0.158, −2.761, −2.589, 1.436, 0.974 (sim draft, pregrasp of the horizontal grasp); gripper open | — |
| **Wooden board** (575 × 763 × 19 mm, 763 side across the table) | front edge → table front edge | 60 |
| | back edge → back edge of the 840 mm deep top | 17 |
| | side edges → near end (centred on the table's length) | 612 / 1188 |
| **Mixer** (on the board, bowl / chute side towards the front edge) | base plate (457 × 223 mm) front edge → table front edge | 356 |
| | base plate front edge → board front edge | 296 |
| | base plate sides → near end (centred on the board) | 788 / 1011 |
| | chute hole centre → near end / → front edge | 900 / 421 |
| **Container** (container02, 200 beans; sides parallel to the board's edges, handle towards the near end = the robot) | box front wall → table front edge | 84 |
| | box front wall → board front edge | 24 |
| | box back wall → mixer base plate | 172 |
| | box walls → near end (handle side / far side) | 782 / 982 |
| | handle tip → near end (= 135 from the board's side edge) | 748 |
| | handle centre line → table front edge | 134 |

Tolerances the policy was trained with: container ±5 mm / ±3°, mixer ±5 mm / ±2°, robot start joints ±0.03 rad.
Place things more precisely than that. The robot's base had **no** noise in training, so mount the adapter and the
robot exactly. The 690 mm base height assumes the real left table's top is at 680 mm; check it, because every height
in the policy (grasp, lift, chute) is measured from it. (The bottom table, with its wooden board, is at 695 mm.)

### Training in two phases (motions first, then beans)

Two tasks share the same robot, scene, observations, actions and networks; they differ only in the beans:

| Task | Beans | Success | Use |
| --- | --- | --- | --- |
| `HestiaBeansPour-Franka-Kitchen-Motion` | none (`env.beans_enabled=false`) | the staged potential's `pour` quality (grasp × pouring point over the chute × clearance × tilt) ≥ 0.9 for 0.5 s | phase 1: learn grasp, lift, carry, tilt, much faster |
| `HestiaBeansPour-Franka-Kitchen-Pour` | 200 | ≥ 85 % of the beans in the mixer | phase 2: fine-tune phase 1; or the full task from scratch |

Without beans the critic's `bean_fractions` input is a constant (1, 0, 0) (all in the container), so the checkpoint
loads unchanged into phase 2. Both write to `logs/rsl_rl/franka_kitchen_pour/` (runs `<date>_motion` and
`<date>_from_home`).

```bash
# with this project installed into Isaac Lab's own venv (once, from this folder):
#   uv pip install --python ~/IsaacLab/.venv/bin/python --no-deps -e .
# (or use `uv run --extra isaacsim isaaclab` with this project's own environment)
IL=~/IsaacLab/.venv/bin/isaaclab
# phase 1: motions, no beans
$IL train --rl_library rsl_rl --task HestiaBeansPour-Franka-Kitchen-Motion --num_envs 1024 --max_iterations 1500
# phase 2: fine-tune with beans, starting from phase 1's final checkpoint
$IL train --rl_library rsl_rl --task HestiaBeansPour-Franka-Kitchen-Pour --num_envs 1024 --max_iterations 1000 \
  --checkpoint logs/rsl_rl/franka_kitchen_pour/<date>_motion/model_100pct.pt
# watch / play
$IL zero_agent --task HestiaBeansPour-Franka-Kitchen-Pour --num_envs 1 --visualizer kit
$IL play --rl_library rsl_rl --task HestiaBeansPour-Franka-Kitchen-Pour --checkpoint latest --num_envs 1 --visualizer kit
```

### Scripted expert (is the task solvable?)

`expert.py` drives the robot through the task's own action space with differential IK and privileged state: grasp the
handle, lift, raise above the mixer, carry, lower, tilt towards the mixer over the -x/+y corner, hold.
`scripts/kitchen_pour_expert.py` runs it and reports how the episodes ended:

```bash
PY=~/IsaacLab/.venv/bin/python
$PY scripts/kitchen_pour_expert.py --num_envs 8                                        # with beans
$PY scripts/kitchen_pour_expert.py --task HestiaBeansPour-Franka-Kitchen-Motion        # no beans
$PY scripts/kitchen_pour_expert.py --num_envs 1 --visualizer kit --debug               # watch it, per-env errors
```

The script also reports every contact with the mixer (contact sensors `robot_mixer_contact` /
`cup_mixer_contact`): phase, part (robot link or container), duration and peak force.

Status (2026-12-06, with container01 grasped from above and the mixer of layout v1/v2; not re-run with container02,
the horizontal grasp and layout v3): **not solved yet.**

* Collisions: the expert now raises the container above the mixer, turns it so the handle points to the mixer's front
  (the hand stays in front of the mixer's head, which overhangs 2 cm behind the chute), tilts it sideways over its long
  side (the tilt axis runs front to back, so the hand swings over the lid, not into the head) and keeps the robot's
  spare joint freedom near the home posture and away from the joint limits. Mixer contacts went from seconds of up to
  ~2000 N (hand, wrist, container) to brief touches (≤ 0.2 s, < 90 N).
* Reach: that collision-free pour pose is at the edge of the Franka's reach from its mount: the chute is 0.66 m from
  the robot's axis, and tipping the far side down puts the wrist beyond the container. The elbow straightens and the
  pouring point stays 7–14 cm short of the chute (at 50–75° tilt). Moving the mixer (or the robot) 10–15 cm closer
  together, or turning the mixer so the chute faces the robot side, would likely fix this; it is a layout decision.
* Grasp: solved in the sim with pad friction 3.0 (see the container bullet above): with the weighed 0.16 kg container
  and 200 beans (~0.28 kg) the expert lifts, carries and tilts it level. On the real robot this needs grippy pads
  (tape) and a firm grasp (~70 N).
* Result with beans (8 envs): all reach the tilt over the chute, but because of the reach limit the pouring point is
  13–15 cm short and the beans land beside the chute (0 % delivered, ~12 % spilled).

Training penalizes touching the mixer: `mixer_contact` (weight −2, per second of full contact,
`min(1, force / 20 N)`; beans touching it do not count).

### Pour subtask (from the pour start)

`HestiaBeansPour-Franka-Kitchen-PourFromStart` (`kitchen_pour/pour_start_env_cfg.py`) trains only the pour: every
episode starts at `ROBOT_POUR_START` (±0.02 rad per joint), the hand closed on the handle with the nominal handle
grasp, the container with 200 beans in the hand (`FrankaKitchenPourEnv.reset_pour_start_scene`), the mixer with its
placement noise. Same observations and actions as the full task; the gripper cannot open (both of its commands are the
closed position). 10 s episodes, no success termination.

Rewards are level rewards per second (`mdp/pour_start.py`) on Jakub's stage qualities and the bean fractions: hold
(0.5), pouring lip at the target above the chute (1), lip over the chute and tilted (3, pour radius 15 cm instead of
6 cm), delivered fraction (6), spilled fraction (−3), plus the failure penalty, mixer contact and regularizers. Two
earlier runs (2026-12-20) did not pour: Jakub's difference rewards unchanged held still until the timeout (0 beans in
100 iterations); with level rewards and the 6 cm radius the pour term never paid, because at the pour start the lip is
12–16 cm from the chute centre.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/isaaclab train --rl_library rsl_rl --task HestiaBeansPour-Franka-Kitchen-PourFromStart \
  --num_envs 1024 --max_iterations 1500   # ~31 s per iteration on an RTX 5090 (1024 x 200 beans)
# watch a checkpoint, the start pose shown for 10 s before each episode
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/play_with_pause.py \
  --checkpoint logs/rsl_rl/franka_kitchen_pour_from_start/<run>/model_10pct.pt --visualizer kit
```

### Grasp, then cuRobo to the pour start

`scripts/grasp_to_pour_start.py` chains the subtasks in Isaac Sim: the RL grasp policy (`HestiaBeansPour-Franka-Kitchen-Grasp`)
lifts the container, then [cuRobo](https://github.com/NVlabs/curobo) v0.9.0 plans to the pour start around the kitchen and
mixer boxes with the container and finger extensions attached to the hand, and the arm follows the plan at 30 Hz.
cuRobo runs in its own process (`scripts/curobo_planner_service.py`) and warms up while Isaac starts, so grasp, plan
(~0.3 s) and move run without a pause. The goal is the container pose that defines `ROBOT_POUR_START`: with the RL
policy's grip (container ~1 cm lower and ~9° tilted vs. the scripted grasp), `ROBOT_POUR_START` itself puts the
container ~5 mm into the mixer bowl wall. Result (2026-12-20): no mixer contact, container 0.6 cm from the goal, corner
4.4 cm above the chute, end joints 0.27 rad from `ROBOT_POUR_START` with 0.136 rad joint margin. cuRobo is not in
`uv.lock` (adding it downgrades `nvidia-nvvm`); the script's docstring has the install command.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/grasp_to_pour_start.py \
  --checkpoint logs/rsl_rl/franka_kitchen_grasp/<run>/model_299.pt --visualizer kit --real_time
```

### Checkpoints

Checkpoints: the PPO algorithm (`config/franka/agents/percent_checkpoint_ppo.py`, chosen through the agent cfg's
`algorithm.class_name`) keeps **one** percent checkpoint per run in `logs/rsl_rl/franka_kitchen_pour/<run>/`. After
every 10 % of the training iterations it writes `model_10pct.pt`, `model_20pct.pt`, … `model_100pct.pt` and then
deletes the previous one, so only the latest is there. `model_100pct.pt` is the final policy. The percentages refer to
`max_iterations` (8000, or `--max_iterations`); change the step with `agent.checkpoint_percent_step=20` (must divide
100). RSL-RL's runner adds two files of its own: `model_0.pt` (after the first iteration) and the final
`model_<last iteration>.pt` (same policy as `model_100pct.pt`); its periodic ones are off (`save_interval` is larger
than any training). `--checkpoint latest` (play, resume) finds these files like RSL-RL's own.
The checkpoints sit in the algorithm, not in a custom runner, because Isaac Lab's train script only accepts the runner
names `OnPolicyRunner` and `DistillationRunner`; RSL-RL resolves the algorithm class from its module path.

Things to check on the first run (this task was written without running Isaac Sim):
- The scene spawns correctly: the robot stands on the adapter, the board lies on the left table, the mixer and the
  container stand on the board, the container's handle points at the robot. Beans poured into the funnel should fall into the bowl.
- 200 beans per environment are 3.7 × as many rigid bodies as the 54 of the pour task. If the GPU runs out of
  memory or is too slow, use fewer environments (`--num_envs 512`) or fewer beans (`env.num_beans=136` = one layer).
- All beans share one physics material (`pour/beans.py`, `BEAN_PHYSICS_MATERIAL_PATH`). PhysX allows at most 64K
  materials; with one material per bean, 1024 environments × 351 beans (container01, three layers) stopped with
  `PxPhysics::createMaterial: limit of 64K materials reached`.
- The grasp: the container (~0.42 kg with 200 beans, estimated) hangs ~11.5 cm beyond the pads, which turns it about the
  fingers' closing axis (see "Scripted expert"). Check `env.container_mass` against the real container.
- In TensorBoard, `Episode_Reward/progress` should rise stage by stage, followed by `delivered`.
- If learning stalls at the grasp, lower the noise first (for example `env.cup_pos_noise=0.003`).

On the real robot, run the exported actor at 30 Hz with the same observation order and scales as `PolicyCfg`. Turn its
7 arm outputs into joint deltas the same way as in training: clip to ±1, multiply by 0.03 rad, then filter with
`delta = 0.2 · new + 0.8 · previous` (`EMARelativeJointPositionAction`). Add the deltas to the measured joint
positions and send the result as joint position targets. Map the gripper output to open (`move(0.08)`) or close
(`grasp(...)` on the ~16 mm handle with gripper02; the sim presses with ~40 N per finger). Use the real container02
v2 with 200 beans, standing at the spot given in [Setting up the real kitchen](#setting-up-the-real-kitchen-sim-to-real).

**Known sim-to-real gap in the action:** in the sim the arm delta is re-added to the measured joint positions on every
one of the 8 physics substeps (Isaac Lab's `RelativeJointPositionAction.apply_actions`), so it acts as a joint
velocity of ~stiffness/damping × delta, not as a one-off position step. The real controller must reproduce that (e.g.
re-send `q_measured + delta` at 240 Hz between policy steps), or the action term should be changed to apply the delta
once per policy step before training a policy for the robot.


## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the project environment. The default
environment uses the Newton backend and does not install Isaac Sim:

```bash
uv sync
```

This project's `pyproject.toml` uses editable relative paths to an Isaac Lab source checkout. Update
`[tool.uv.sources]` if either directory moves.

The project forwards every optional extra declared by the Isaac Lab package used to create it, including physics,
rendering, visualizer, RL, teleoperation, and development features. Inspect `pyproject.toml` for the complete list and
pass each required extra to `uv run`:

```bash
# Standalone OV PhysX
uv run --extra ovphysx isaaclab random_agent --task <TASK_NAME> physics=ovphysx

# Isaac Sim with PhysX and RTX rendering
uv run --extra isaacsim isaaclab random_agent --task <TASK_NAME> physics=isaacsim_physx

# Isaac Sim with the Rerun visualizer
uv run --extra isaacsim --extra rerun isaaclab random_agent --task <TASK_NAME> --viz rerun
```

The `all` extra forwards Isaac Lab's `all` selection. The `ov` extra installs both the `ovphysx` and `ovrtx` runtimes;
you can also select either independently. Commit `pyproject.toml` and `uv.lock` so collaborators use the same
environment.

## Run the tasks

Replace the placeholders below with a task listed above and a selected RL library.

```bash
# List this project's environments and their available presets
uv run isaaclab list_envs --show_presets

# Exercise an environment without a trained policy
uv run isaaclab zero_agent --task <TASK_NAME> --num_envs 16
uv run isaaclab random_agent --task <TASK_NAME> --num_envs 16

# Train and play
uv run isaaclab train --rl_library <RL_LIBRARY> --task <TASK_NAME>
uv run isaaclab play --rl_library <RL_LIBRARY> --task <TASK_NAME> --checkpoint latest

# Distributed training
uv run isaaclab train_multigpu --rl_library <RL_LIBRARY> --task <TASK_NAME> --num_gpus 2

# Benchmark startup, runtime, training, or play
uv run isaaclab benchmark runtime --task <TASK_NAME> --num_envs 16 --num_steps 1000
uv run isaaclab benchmark training --rl_library <RL_LIBRARY> --task <TASK_NAME> --max_iterations 10
```

Use `physics=<PRESET>` to select one of the presets shown by `isaaclab list_envs`.

## Project structure

Task families live in `src/hestia_beans_pour/tasks`. Within a manager-based family, task-wide MDP terms live in `mdp`, while
robot-specific scenes, registrations, and agent configurations live in `config/cartpole`. Add another robot by
creating a sibling of `config/cartpole`; add another task by creating a sibling task-family directory.

## Project assets

Keep project-owned USD files and related data under `src/hestia_beans_pour/assets/data`. The asset module exposes a
stable path that works from an editable checkout and an installed wheel:

```python
from hestia_beans_pour.assets import HESTIA_BEANS_POUR_ASSETS_DIR

robot_usd_path = HESTIA_BEANS_POUR_ASSETS_DIR / "robots" / "my_robot.usd"
```

Keep asset configuration in the `hestia_beans_pour.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Development

Run the registration test and code-quality checks through the project environment:

```bash
uv run pytest
uv run pre-commit run --all-files
```

The test helpers under `source/isaaclab_tasks/test` in the Isaac Lab repository are not part of the installed
`isaaclab_tasks` package. Keep test fixtures in this project and use public Isaac Lab APIs. If you copy
`env_test_utils.py`, it becomes vendored code whose upstream changes you must track.

To configure VS Code or Cursor, run the `setup_python_env` task or invoke its command directly:

```bash
uv run isaaclab --editor
```

The setup command selects the active interpreter and writes a git-ignored `pyrightconfig.json`. The resulting
configuration inherits the project's checked-in Pyright settings and adds the Isaac Sim extensions, project `src` root,
and any Isaac Lab packages discovered in the active Python environment. This supports both Pylance in VS Code and
basedpyright in Cursor.

In VS Code, use Pylance and select the interpreter that ran the setup command. In Cursor, install the
[basedpyright extension](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright) instead of
Pylance, select the same interpreter, and reload the window. Both language servers read `pyrightconfig.json`.

When using the `isaacsim` extra, include it while generating the editor configuration so the command can discover the
Isaac Sim installation:

```bash
uv run --extra isaacsim isaaclab --editor
```

For an Isaac Sim binaries installation that is not available in the project environment, provide its path explicitly:

```bash
# Linux
uv run isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
uv run isaaclab --editor --isaac_path <isaac-sim-path>
```

## Isaac Sim UI extension

Add the project root to the Isaac Sim Extension Manager search paths, refresh, and enable the extension under
`Third Party`. Launch Isaac Sim through the project's `isaacsim` extra so the UI dependencies are available. Kit loads
`src/hestia_beans_pour/ui_extension_example.py` through `config/extension.toml`.

## Troubleshooting

If Pylance or basedpyright cannot resolve modules, confirm that the selected interpreter matches the one used to run the
setup command, then reload the editor window. To add a missing extension or reduce indexing memory, edit the `extraPaths`
array in the root `pyrightconfig.json`; remove simulator extension directories that the project does not use.
