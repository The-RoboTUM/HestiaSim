# U table layout

Three aluprofil tables (type `no_brace`, no diagonal braces) in a U: the lab kitchen. This scene only references
components and modules; it never copies their geometry. It has two parts:

- **Infrastructure:** where the tables (and the Panda adapter) stand, in `u_layout.py`. Shared by the MuJoCo
  previews, the Isaac Lab spawn script and the training.
- **Content:** what stands on the tables, in `scene.yaml`: **modules** (each points to `module/<name>/`; places with
  meaning and state, e.g. the mixer station) and plain **components** (layout only, no state, in no module).

Two MuJoCo previews look at it: `preview_kitchen.py` (tables + everything of `scene.yaml`, with the modules'
semantic markers, and the Panda on its adapter) and the older `preview_U_table_layout.py` (board, mixer, container, adapter and Panda
by its own constants, plus the table drop test). Which viewer for what: the repo `README.md`.

## Layout

```
Left / right = as seen standing in the opening of the U, looking at the bottom table.

              north (-y)
       ┌──────────────────┐
 ┌────┐│     TableBottom  │┌────┐   back walls outside, fronts facing the inside;
 │ A  │└──────────────────┘│    │   side tables outside the ends of the bottom table,
 │ L C│ M─►    inside      │ R  │   their back ends 345 mm behind the bottom table's front edge
 │    │                    │    │   (v2; v1: halfway along its depth)
 └────┘                    └────┘   M = mixer, middle of the left table, front (bowl) to the inside
 west (+x)  ▲ you stand here  east (-x)
                                    A = Panda adapter + Panda, left table at its end next to the
                                        bottom table, robot facing 45° "south-east"
                                    C = container, on the wooden board between the robot and
                                        the mixer, handle pointing at the robot
```

Origin = centre of the bottom table on the floor, metres, Z-up. Compass as in the viewer's start view:
north = towards the bottom table (-y), south = towards the opening (+y), east = -x, west = +x.
(Correction 2026-11-23: earlier sketches drew the left and right tables mirrored; the positions were
always right.)
Overall 3720 x 2415 mm, inside opening 1800 mm (layout v2: the side tables' ends start 345 mm behind the bottom
table's front edge; v1, halfway: 3720 x 2280 mm).

## Positions

| Object (component, version) | x [m] | y [m] | yaw | stands on |
|---|---|---|---|---|
| TableBottom (`aluprofil_table` **v2**, no_brace + 15 mm wooden board, top at 695 mm; `u_layout_v2.py`) | 0 | 0 | 0° | floor |
| TableLeft (`aluprofil_table` v1, no_brace, top at 680 mm) | +1.38 | +1.035 | +90° | floor; its end 345 mm along the bottom table's end from its front edge |
| TableRight (`aluprofil_table` v1, no_brace, top at 680 mm) | -1.38 | +1.035 | -90° | floor; as TableLeft |
| Wooden board (`wooden_board` v1) | +1.3415 | +1.035 | 90° (long side along world X) | left table top (z 0.68); 60 mm front and 17 mm back margin |
| Mixer (`mixer` v2) | +1.32 | +1.035 | 180° (front toward the table edge) | wooden board (z 0.699) |
| Panda adapter (`panda_adapter` v1) | +1.125 | +0.310 | -135° (robot faces +135°, "south-east") | left table top; edge touching its end next to the bottom table, 50 mm (measured, 2nd slot) from its front edge |
| Franka Panda (`franka_panda` v1) | +1.131 | +0.304 | +135° ("south-east") | adapter (z 0.69), upright home pose |
| Container (`container` v3) | +1.06 | +1.035 | -90° (sides parallel to the board's edges, handle on the side facing the robot) | wooden board (z 0.699), in front of the mixer near the table edge |

These are the positions of layout **v2** (`u_layout_v2.py`). Layout v1 (`u_layout.py`, side tables halfway along
the bottom table's ends) has every object on the side tables 135 mm further towards the bottom table (y 0.90 instead
of 1.035, adapter 0.175, Panda 0.169) and all tables v1. Relative to the left table the board, mixer, container,
adapter and Panda are the same in both.

All positions live in `u_layout_v2.py` (and `u_layout.py` for v1): `placements()`, `BOARD_ON`, `MIXER_ON`,
`CONTAINER_ON_BOARD`, `ADAPTER_*`, `ROBOT_FACING_DEG`. The kitchen preview and the Isaac export read v2 (their
board, mixer and container come from `scene.yaml` and the module files, not from these constants); the kitchen pour
training (`training/hestia_beans_pour`) reads v3 (below); `preview_U_table_layout.py` and `spawn_U_table_layout.py`
read v1.
(Until 2026-12-06 the board, mixer and container numbers lived in the preview as `MUJOCO_*` constants; they were moved
into `u_layout.py` unchanged. 2026-12-19: `u_layout_v2.py` had been made from a copy of v1 without them, with the
board turned, the mixer directly on the table and the container yawed at the robot; brought in line with v1.)

### Layout v3 (draft, 2026-12-18)

`u_layout_v3.py`, read by the kitchen pour training. Tables, adapter and Panda base as in v2; it differs in:

| | v2 | v3 |
|---|---|---|
| TableBottom | `aluprofil_table` v2 | `aluprofil_table` **v3** = v2 + a mast to 2.3 m with a 1.5 m cantilever into the U, knee brace and connectors (design draft 2026-12-14, not built) |
| Wooden board, mixer, container | constants `BOARD_ON`, `MIXER_ON`, `CONTAINER_ON_BOARD` | read from the mixer station (`scene.yaml` + `module/mixer_station/`) through `module/scripts/module_rules.py`, as `preview_kitchen.py` places them (needs pyyaml + numpy) |
| Wooden board | +1.3415, +1.035, 90° | the same |
| Mixer | +1.32, +1.035 | **+1.417**, +1.035, 180° (the station's mixer, 97 mm further back since commit 4bfe783; v2's `MIXER_ON` predates it) |
| Container | `container` (container01) v3, +1.06, +1.035, -90° | **`container02` v2**, +1.0337, +1.0175, -90° (`mixer_station.state.yaml`: sides parallel to the board's edges, handle on the side facing the robot) |
| `ROBOT_SCENE_POSE` | upright home | sim draft: the pregrasp pose of the horizontal handle grasp (not a real-robot pose) |
| `ROBOT_TEMP_HOME` | — | sim draft: temporary home for the transport tests (start of the MoveIt segment to the grasp) |
| `ROBOT_POUR_START` | — | sim draft: the pour start, goal of the MoveIt segment "container lifted -> over the chute" (container long side parallel to the chute opening; from the full-flow run of 2026-12-18) |

The mixer station stays where `scene.yaml` puts it. (A draft on 2026-12-18 moved it 150 mm towards the robot; it was
reverted the same day.)

## Run

| File | Does |
|---|---|
| `u_layout.py` | layout **v1**: all positions (pure Python); used by `preview_U_table_layout.py` and `spawn_U_table_layout.py`. Left unchanged |
| `u_layout_v3.py` | layout **v3** (2026-12-18, draft): v2 + bottom table v3 (mast); board, mixer and container from the mixer station's module files; sim draft robot poses (see "Layout v3"). Used by the kitchen pour training |
| `u_layout_v2.py` | layout **v2** (2026-12-13): v1 + the bottom table as `aluprofil_table` v2 (15 mm wooden board, top 695 mm), side tables v1 (680 mm); per table `TABLE_VERSION`, `table_top()`, `table_stl()`; both side tables reach 345 mm along the bottom table's ends from its front edge (`SIDE_TABLE_OVERLAP`, measured; v1: halfway, 480 mm). Board, mixer and container as in v1. Used by `preview_kitchen.py`, `isaac/export_usd.py` and the kitchen pour training (since 2026-12-19) |
| `preview_U_table_layout.py` | MuJoCo preview on a laptop (board, mixer and container visual only, no collision) |
| `spawn_U_table_layout.py` | Isaac Lab: table USD x3 + mixer USD + adapter USD + Panda |
| `scene.yaml` | what stands in this kitchen: `modules:` (each points to `module/<name>/`, has state) and `components:` (plain layout, geometry only), each with table, position on it, yaw (first draft) |
| `preview_kitchen.py` | MuJoCo kitchen preview: the aluprofil tables (component STL) + everything of `scene.yaml` with its markers (boundary, members, ports, items, states) + the Panda on its adapter (first draft) |

```bash
# laptop (from this folder)
UV="uv run --no-project --with mujoco --with trimesh --with shapely --with mapbox-earcut --with scipy --with networkx --with fast-simplification"
$UV python preview_U_table_layout.py                          # viewer
$UV python preview_U_table_layout.py --drop-test --steps 300  # check: 9 test cubes rest at 0.72 m
# options: --gap, --side-offset, --no-board, --no-mixer, --no-adapter, --no-robot, --no-container

# Isaac Lab workstation (from your IsaacLab folder). Needs the no_brace table USD and the adapter USD once:
# see components/aluprofil_table/scripts/README.md
uv run python <HestiaSim>/scenes/u_table_layout/spawn_U_table_layout.py --visualizer kit
```

### Kitchen preview

Overview of the whole kitchen (the detail view of one module is `module/scripts/preview_module.py`). Needs only
`mujoco` + `pyyaml`, and the `module/` folder in your checkout (sparse checkout: `git sparse-checkout add module`).

```bash
uv run --no-project --with mujoco --with pyyaml python preview_kitchen.py
uv run --no-project --with mujoco --with pyyaml python preview_kitchen.py --focus mixer_station   # start in focus mode
uv run --no-project --with mujoco --with pyyaml python preview_kitchen.py --scene my_test.yaml    # another scene file
```

- **Tab** = panel: View switches, "Components" (plain layout), one section per module (ports, items, states, plan).
- **Go to <module>** = focus mode: camera to that module, its full panel as in the module preview ("Back to
  kitchen" on top), only its markers and its state monitor.
- **Shift+Tab** = state monitor of all modules (state per module, events).
- Plain components are grey with a `[component]` label. A missing module folder or an unknown component is listed
  under "Notes" (and in the terminal); the viewer still opens.
- **Robot:** the Panda on its adapter plate at `u_layout.robot_pose()` (MuJoCo Menagerie's Panda from
  `components/franka_panda/mujoco`, `franka_cfg` settings, upright scene pose). `--no-robot` leaves both out.
- To add something: a module under `modules:` in `scene.yaml` (its folder must exist in `module/`), or a plain
  component under `components:` (its name must be in `module/scripts/module_rules.py` `COMPONENTS`).

The rotated-board arrangement is preview-only; the Isaac Lab spawn script still places the mixer directly
on the table and does not spawn the board or container.

## Robot

The Panda's settings come from `components/franka_panda` (v1 = the pouring training's robot). In this
scene it starts in the upright **home** pose (0, 0, 0, -1.571, 0, 1.571, -0.785 rad; `ROBOT_SCENE_POSE`),
not the training's start pose.
Two robot models, one per simulator: **MuJoCo uses Menagerie's Panda, Isaac uses NVIDIA's Panda USD**. Same
robot and settings; don't export or convert the MuJoCo robot to Isaac (see `components/franka_panda/README.md`).
- **Isaac Lab:** `franka_cfg.isaac_cfg()` (NVIDIA's USD).
- **MuJoCo preview:** the same settings on MuJoCo Menagerie's `franka_emika_panda/panda.xml`, copied into
  `components/franka_panda/mujoco/` (`u_layout.PANDA_MJCF`). To use another copy, set `HESTIA_PANDA_MJCF` or pass
  `--panda-xml`.

**Quaternions:** Isaac Lab 3.x uses (x, y, z, w), so `spawn_U_table_layout.py` uses `u_layout.quat_xyzw()`
(fixed 2026-11-23 by Jakub: it used `quat_wxyz()` before, which Isaac Lab read as a 180° roll, i.e. upside-down
tables). The MuJoCo preview keeps (w, x, y, z).

## Used by training

- **Kitchen pour** (`HestiaBeansPour-Franka-Kitchen-Pour`, `training/hestia_beans_pour/.../tasks/kitchen_pour`)
  reads layout **v3** (`u_layout_v3.py`; main read v2 from 2026-12-19, before that v1): the tables with their
  versions (the bottom table's wooden board collides as one more box, its back sheet is left out, the mast has no
  colliders; visual meshes per version), the robot pose (on the adapter), the wooden board, the mixer and the
  container (`container_pose()`; the container collides as boxes measured on container02 v2). See the training
  README for all edge distances.
- **Pour** (`HestiaBeansPour-Franka-Pour`) does not use this scene: it places the robot at the origin with its own
  table and cups; running one of its policies here needs those relative positions to match.

## Not done yet

- Container position is fixed for now; it will be spawned at random positions later. The kitchen pour
  training reads it from `container_pose()` (since 2026-12-06; of `u_layout_v2.py` since 2026-12-19).
- Container is in the MuJoCo preview only; Isaac needs a container USD first.
- Container sides are parallel to the board's edges, handle on the side facing the robot (yaw computed in
  `container_pose()`; until 2026-12-06 the handle pointed exactly at the robot axis, -80°).
