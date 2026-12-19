# Hestia simulation

Simulation of the Hestia kitchen (roboTUM) in Isaac Lab/Sim, with quick MuJoCo previews on a laptop.
More about the project: https://www.robotum.info/projects/hestia

**Start here:** read "Layout" and "Which viewer for what" below, then the README of the folder you work in.
Modules (`module/`), the module viewer and the kitchen preview are **first drafts** (2026-12-03, branch
`modules/mixer-station`); their format still changes.

## Layout

```
HestiaSim/
├── components/        one real object per folder (geometry, drawings, generator scripts, README)
│   ├── aluprofil_table/   lab table from 80x80 aluminium profiles (generator + previews)
│   ├── container/         container01 with handle (STL; script to simplify heavy meshes)
│   ├── container02/       container02 with handle, from Track 3 (STEP + STL); the U kitchen's bean container
│   ├── franka_panda/      Panda settings + MuJoCo Menagerie's Panda for the MuJoCo previews
│   ├── gripper/           gripper01, gripper02: Track 3's finger extensions for the Franka hand (STEP + STL)
│   ├── mixer/             mum8 kitchen mixer with chute (STL, IGES, USDA)
│   └── panda_adapter/     round plate between table top and Panda (generator)
├── module/            modules as the Hestia ontology describes them (description, state, plan YAML) + ontology PDF
│   ├── mixer_station/     mum8 mixer on the wooden board (draft)
│   └── scripts/           module viewer (one module alone) + checker, for every module
├── scenes/            layouts: which components and modules stand where
│   └── u_table_layout/    three tables in a U + mixer + adapter + Panda + container;
│                          scene.yaml (modules + components placed) + kitchen preview
└── training/          Isaac Lab task packages; each one defines its simulation environment(s)
    └── hestia_beans_pour/ HestiaBeansPour-Franka-Pour: the Panda pours beans between two cups;
                           HestiaBeansPour-Franka-Kitchen-Pour: container -> mixer chute in the U kitchen
```

- **Component:** one real object (table, mixer, container).
- **Module:** a bounded place with one job (e.g. the mixer station), written as the Hestia ontology describes it:
  which components belong to it, their states, ports and items, in the module's own frame (`module/README.md`).
- **Scene:** a layout, which components and modules stand where. No task, no robot logic.
- **Simulation environment ("env" in Isaac Lab):** a scene plus a task: what the robot can do, what it
  observes, its reward, when an episode resets. Currently each env is defined in its training package,
  e.g. `training/hestia_beans_pour/src/hestia_beans_pour/tasks/pour/pour_env_cfg.py` (no separate
  `sim_env/` folder; open decision, see below).

Every component, module and scene folder has its own README with the details.

How they build on each other: **components** (geometry) <- **modules** (meaning: what belongs together, states,
ports) <- **scenes** (where things stand) <- **training** (task). Each level only uses the ones before it.

## Which viewer for what

| I want to see ... | Run | Needs |
|---|---|---|
| one component, e.g. the table | `components/aluprofil_table/scripts/preview_mujoco.py` | mujoco + trimesh & co. (see its README) |
| one module alone: does its YAML say what we mean? | `module/scripts/preview_module.py mixer_station` | mujoco, pyyaml |
| all modules in the kitchen, with a focus mode per module | `scenes/u_table_layout/preview_kitchen.py` | mujoco, pyyaml; `module/` in the checkout |
| the U layout with the Panda and its adapter (and the table drop test) | `scenes/u_table_layout/preview_U_table_layout.py` | mujoco + trimesh & co. (Panda: `components/franka_panda/mujoco`) |
| the scene in Isaac Lab | `scenes/u_table_layout/spawn_U_table_layout.py` | Isaac Lab workstation |
| problems in the module files | `module/scripts/check_modules.py` | pyyaml |

The exact `uv run ...` commands are in each folder's README and at the top of each script.

## Rules

1. **Every component, module and scene folder has a `README.md`.** Add or update it in the same change as
   the files (new object, new version, new units, new position).
2. **Scenes reference components, never copy them**, so a new component version shows up in every scene.
3. **Units:** STL/IGES in **mm** (hand-off files for CAD and hardware); USD, MuJoCo, Isaac in **m**, Z-up.
4. **File names:** `<part>_v<N>.<ext>`, e.g. `container01_v2.stl`. The version counts up per object,
   whoever made it. Keep older versions; the README says which one is current.
5. **Files over 100 MB can't be pushed** (GitHub's limit; it warns from 50 MB). Make a simplified copy with
   `components/container/scripts/simplify_mesh.py` and check that it keeps the physics: same size, volume
   (= mass), centre of mass and inertia, so object handling in Isaac Lab stays realistic. If the full original
   is needed, keep it outside git (e.g. a shared Google Drive, not set up yet) and link it in the README.

## Component README

```markdown
# <Name>

<What it is, one sentence.>

- Made by: <who made each version, e.g. "v1 Hanzhang, v2 Mana", or a link; "unknown" if not known>
- Current file: `<file>` (<units>)
- Origin and front: <e.g. centre of the bottom face; +x = handle side>
- Size: <x × y × z mm> (optional)
- Changes made here: <"none, as received", or what was converted>
```

These lines are the minimum; add details below them when useful (measurements, settings, how to regenerate).
With more than one version, replace "Made by", "Current file" and "Changes made here" with a version table
(see `components/mixer/README.md`):

```markdown
| Version | File | Made by | What changed |
|---|---|---|---|
| v1 | `<part>_v1.stl` (mm) | <name> | <first model> |
| **v2 (current)** | `<part>_v2.stl` (mm) | <name> | <what is different> |
```

## Scene README

A sketch seen from above with the compass, one row per object (component + version, x, y, yaw, what it
stands on), the run commands and what is not done yet. Positions live in one Python file in the scene
folder; the preview and spawn scripts both read it.

## Running

- **Laptop (MuJoCo previews):** `components/` and `scenes/` are enough for the component and U-layout previews;
  the module and kitchen previews also need `module/` (sparse checkout: `git sparse-checkout add module`). The
  exact `uv run ...` command is at the top of each script and in its README.
- **Isaac Lab workstation:** the `spawn_*.py` scripts and `training/`; convert the generated meshes to
  USD once (`components/aluprofil_table/scripts/README.md`).

## Working with git

Don't commit to `main` directly. Work on your own branch and merge it through a pull request (PR).

1. **Start from the newest `main`** and create a branch named `<your-name>/<what>`:
   ```bash
   git switch main
   git pull
   git switch -c jeffrey/kitchen-pour-random-container
   ```
2. **Commit and push your branch** as often as you like:
   ```bash
   git add <files>
   git commit -m "Spawn the container at random positions"
   git push -u origin jeffrey/kitchen-pour-random-container     # later pushes: just `git push`
   ```
3. **Open a pull request** on GitHub (branch -> `main`). If it changes someone else's folder, ask them to
   look at it. Merge when it works; then delete the branch.
4. **Keep the branch short** (days, not weeks). If `main` moved on, bring it in with `git pull origin main`
   on your branch and fix conflicts there, not on `main`.

## Kitchen bean pouring task

The task `HestiaBeansPour-Franka-Kitchen-Pour` trains the Franka Panda to pick up the bean container
(`components/container`) by its handle on the middle table of the U kitchen (`scenes/u_table_layout`) and pour the beans
into the mixer's chute. The scene runs in **Isaac Sim** with PhysX physics and the policy is trained with
**RSL-RL** (PPO). The task code and its full description are in `training/hestia_beans_pour` (see its README,
section "Kitchen beans pour").

### Setup (once)

You need an NVIDIA GPU, [uv](https://docs.astral.sh/uv/getting-started/installation/) and an Isaac Lab source
checkout at `HestiaSim/IsaacLab` (the path is set in `[tool.uv.sources]` of
`training/hestia_beans_pour/pyproject.toml`; change it there if your checkout is elsewhere). Then:

```bash
cd training/hestia_beans_pour
uv sync --extra isaacsim
```

Run all commands below from `training/hestia_beans_pour`: the logs and checkpoints are written below the folder you
start from, and `--checkpoint latest` looks for them there.

### 1. Check the scene (optional)

Open the kitchen with 4 environments and a robot moving randomly, to see that the tables, robot, mixer and container
spawn in the right places:

```bash
uv run --extra isaacsim isaaclab random_agent --task HestiaBeansPour-Franka-Kitchen-Pour --num_envs 4 --visualizer kit
```

### 2. Train

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task HestiaBeansPour-Franka-Kitchen-Pour --num_envs 1024
```

- Without `--visualizer` the training runs without a window (fastest). Add `--visualizer kit` to watch it.
- `--max_iterations N` changes the length of the training (default 8000).
- If the GPU runs out of memory, use fewer environments (`--num_envs 512`).
- Results go to `logs/rsl_rl/franka_kitchen_pour/<date>_<time>_from_home/`. After every 10 % of the training the
  current policy is saved there as `model_10pct.pt`, `model_20pct.pt`, ... `model_100pct.pt`; only the newest one is
  kept. `model_100pct.pt` is the finished policy. RSL-RL also writes `model_0.pt` (first iteration) and
  `model_<last iteration>.pt` (the same policy as `model_100pct.pt`).

Follow the training in TensorBoard (in a second terminal, then open http://localhost:6006):

```bash
uv run tensorboard --logdir logs/rsl_rl/franka_kitchen_pour
```

`Episode_Reward/progress` should rise first (approach, grasp, lift, carry, tilt), then `Episode_Reward/delivered`
(beans that reach the mixer).

### 3. Visualize the trained policy

Play the newest checkpoint of the newest training run in the Isaac Sim viewer:

```bash
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task HestiaBeansPour-Franka-Kitchen-Pour \
  --checkpoint latest --num_envs 1 --visualizer kit
```

- Another checkpoint: give its path instead of `latest`, e.g.
  `--checkpoint logs/rsl_rl/franka_kitchen_pour/<run>/model_100pct.pt`. During a running training this is the
  checkpoint saved last (e.g. `model_40pct.pt`), so you can look at the policy before the training ends.
- Add `--real-time` to play at real speed and `--num_envs 4` to watch several environments at once.
- Record a video instead of (or as well as) watching: add `--video --video_length 450` (450 steps = one 15 s
  episode). The video is saved in `<run>/videos/play/`.
- `play` also exports the policy for the real robot to `<run>/exported/policy.pt` (TorchScript) and
  `<run>/exported/policy.onnx`. How to run it on the Panda is described in the training README.

Before running the policy on the real robot, place the real container as in the table "Where the container stands"
in `training/hestia_beans_pour/README.md`: handle towards the robot, centre 15 cm from the table's end and 20 cm from
its front edge.

## Open decisions

**Where do simulation environments live? For Jakub (training) to decide.**
Now: inside the training package (`training/hestia_beans_pour/.../tasks/pour/`), which is Isaac Lab's
standard layout: one task package holds the env, registers it under a name
(`HestiaBeansPour-Franka-Pour`) and holds the training configs for it.

| Option | Good when | Cost |
|---|---|---|
| **A. Keep envs inside each training package** (now) | one training approach per env | none |
| **B. Separate `sim_env/` package**, imported by the training packages | several training packages (e.g. RL and imitation learning), evaluation or demos use the same env | one more package; split the current one into env and training |

Suggestion: keep A for now and switch to B once a second user of the same env appears. Either way, the
env should take its table, mixer, robot and positions from `components/` and `scenes/` instead of its own
copies. The kitchen pour env (`tasks/kitchen_pour`, 2026-11-23) already does this through
`scenes/u_table_layout/u_layout.py`; the older pour env still uses its own table and cups at the origin.

**Container position (later).** The container will be spawned at random positions. For now it stands at
one fixed spot, written twice with the same values: `CONTAINER_*` in `u_layout.py` and `CUP_CENTRE_*` in
`kitchen_pour/layout.py` (centre 15 cm from the bottom table's end at the left table, 20 cm from its front
edge). When the random spawn comes, define its range in one place.

AI agents: see `AGENTS.md`.
