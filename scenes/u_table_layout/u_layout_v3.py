"""U table layout v3 (2026-12-18, draft): as u_layout_v2.py (left unchanged: preview_kitchen.py and isaac/export_usd.py
read it), plus:
- the bottom table is aluprofil_table v3 (v2 + mast with a 1.5 m cantilever, design draft, not built);
- the wooden board, the mixer and the container are no longer constants here (v2: BOARD_ON, MIXER_ON,
  CONTAINER_ON_BOARD): they are read from the mixer station, scenes/u_table_layout/scene.yaml + module/mixer_station/,
  through module/scripts/module_rules.py, the same code preview_kitchen.py and isaac/export_usd.py place them with, so
  the training and the preview agree. The station stays where scene.yaml puts it (not moved). Relative to v2 this puts
  the mixer 97 mm further from the robot (module commit 4bfe783; v2's MIXER_ON predates it) and the board unchanged;
- the container is container02 (v2: container01), its pose from mixer_station.state.yaml: sides parallel to the
  board's edges, handle on the side facing the robot (yaw 0 in the station frame, 2026-12-18 draft);
- ROBOT_SCENE_POSE, ROBOT_TEMP_HOME and ROBOT_POUR_START are sim drafts for the grasp / transport tests, not
  real-robot poses (below).
Needs pyyaml + numpy (module_rules.py). Read by the kitchen pour training (training/.../kitchen_pour/layout.py).
(2026-12-18: a draft moved the whole station 150 mm towards the robot; it was reverted the same day.)

v2 (2026-12-13): as u_layout.py (v1, left unchanged: the old U-layout preview and the kitchen
pour training read it), plus one change: the bottom table is aluprofil_table v2 (a 15 mm wooden board on its top, top
at 695 mm); the two side tables stay v1 (680 mm). Per table: TABLE_VERSION, table_top(), table_stl(). And both side
tables reach 345 mm along the bottom table's ends from its front edge (SIDE_TABLE_OVERLAP, measured; v1: halfway).
Used by preview_kitchen.py and isaac/export_usd.py.

U table layout: three aluprofil tables (type no_brace) in a U, with the mixer and wooden board on the left table.

Pure Python (no trimesh / Isaac imports), shared by the MuJoCo preview and the Isaac Lab spawn script.
This scene only REFERENCES components; it never copies their geometry.

Table frame (as built by make_table.py): x = along the length, y = depth with the FRONT at +y and
the back wall at -y, origin on the floor at the table centre. A placement is (name, x, y, yaw):
position of that table's origin in meters and its rotation about the vertical axis in degrees.

LEFT / RIGHT are as seen standing in the opening of the U, looking at the bottom table.
Seen from above (bottom table at the back, its front = +y; the left table is at +x):

                  north (-y)
           ┌──────────────────┐
     ┌────┐│     TableBottom  │┌────┐      back walls on the outside, fronts facing the inside;
     │ A  │└──────────────────┘│    │      side tables OUTSIDE the ends of the bottom table;
     │ L  │ M─►    inside      │ R  │      their back ends start halfway along the bottom
     │    │                    │    │      table's depth (side_offset = 0.5)
     └────┘                    └────┘      M = mixer in the middle of the left table, perpendicular
     west (+x)  ▲ you stand here  east (-x)    to it, its front (bowl side) facing the inside of the U
     (Correction 2026-11-23: this sketch used to show L and R mirrored; the numbers were always right.)
     A = Panda adapter plate on the left table at its end next to the bottom table, robot facing
         45 deg "south-east": towards the inside and the opening of the U (see ADAPTER_* below)
     Container: on the wooden board on the left table, between the robot and the mixer, handle
         pointing at the robot (CONTAINER_* below)

gap         = space between the bottom table's ends and the side tables (default 0 = touching)
(v2: side_offset is replaced by SIDE_TABLE_OVERLAP below, 345 mm from the bottom table's front edge; v1 text:)
side_offset = where the side tables' back ends start, as a fraction of the bottom table's depth
              from its back edge: 0 = in line with the back edge, 0.5 = halfway (default), 1 = front edge
With three 1800 x 960 tables and side_offset 0.5: overall 3720 x 2280 mm, inside opening 1800 wide.
"""

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TABLE_SCRIPTS = os.path.join(REPO, "components", "aluprofil_table", "scripts")
MIXER_DIR = os.path.join(REPO, "components", "mixer")
BOARD_DIR = os.path.join(REPO, "components", "wooden_board")
ADAPTER_DIR = os.path.join(REPO, "components", "panda_adapter")
ADAPTER_SCRIPTS = os.path.join(ADAPTER_DIR, "scripts")

TABLE_TYPE = "no_brace"  # make_table.py --type: the tables in this scene have no diagonal braces
TABLE_LENGTH = 1.80  # m, make_table.py --length
TABLE_WIDTH = 0.96  # m, make_table.py --width
TABLE_TOP = 0.68  # m, top surface height of the aluminium top (make_table.py defaults; tables v1)
# Which version of the table stands at each place (components/aluprofil_table). 2026-12-13: the bottom table has a
# 15 mm wooden board on its top (v2, top at 695 mm); the two side tables are plain aluminium (v1, 680 mm).
# 2026-12-14 (draft): the bottom table as v3 = v2 + a mast (80x80, top 2.3 m) on its back crossbar above the middle back
# upright, with a 1.5 m 80x80 cantilever towards the inside of the U, a 45 deg knee brace and connectors (see components/aluprofil_table README).
TABLE_VERSION = {"TableBottom": "v3", "TableLeft": "v1", "TableRight": "v1"}
TABLE_BOARD = {"v1": 0.0, "v2": 0.015, "v3": 0.015}  # m, wooden board on the top per table version
TABLE_DIR = os.path.join(REPO, "components", "aluprofil_table")


def table_top(name: str) -> float:
    """Height of a table's top surface [m]: the aluminium top + its board, if its version has one."""
    return TABLE_TOP + TABLE_BOARD[TABLE_VERSION.get(name, "v1")]


def table_stl(name: str) -> str:
    """The component STL (mm) of the table version standing at this place."""
    return os.path.join(TABLE_DIR, f"alu_table_{TABLE_TYPE}_{TABLE_VERSION.get(name, 'v1')}.stl")

# Mixer (components/mixer, v2 = Mana's model, the current one, confirmed 2026-11-22). Its USD lifts its own root by
# 0.233 m so the mixer's bottom is at z = 0; footprint x -0.296..+0.161, y -0.147..+0.147 m, height 0.339 m
# (in its own frame). Its FRONT is +x: the bowl side (the body/column extends to -x, the chute is at +x).
MIXER_USD = os.path.join(MIXER_DIR, "mum8_chute_v2.usda")
MIXER_STL = os.path.join(MIXER_DIR, "mum8_chute_v2.stl")  # same shape, mm
MIXER_BOTTOM_OFFSET = 0.233  # m, the USD root's own translate (bottom of the mixer -> z = 0)
# Where the board, the mixer and the container stand: v3 reads them from the mixer station, as the kitchen preview
# draws them (scene.yaml places the module; module/mixer_station/*.module.yaml and *.state.yaml place its members and
# items). See station_frame() below. (v2: MIXER_ON / BOARD_ON / CONTAINER_ON_BOARD constants here.)
MIXER_FOOTPRINT_RADIUS = 0.33  # m, covers the footprint from its origin (0.296 back, 0.147 sideways)

# Wooden board (components/wooden_board, nominal size 575 x 763 x 19 mm, origin at bottom centre).
BOARD_STL = os.path.join(BOARD_DIR, "wooden_board_v1_nov26.stl")  # mm
BOARD_THICKNESS = 0.019  # m
BOARD_SIZE = (0.575, 0.763)  # m, along the board frame x / y (= the STL's X / Y); nominal size above


def board_top() -> float:
    """Height of the board's top surface [m] (the mixer and the container stand on it): the top of the table the
    mixer station stands on + the board."""
    return table_top(station_entry()["on"]) + BOARD_THICKNESS


# Panda adapter plate (components/panda_adapter): Ø350 x 10 mm, origin = plate centre on its bottom face,
# +y = robot back (connector end). It lies on the LEFT table at its end next to the bottom table (the
# corner of the U), its outer edge touching that end and 50 mm (measured, at the 2nd slot) from the table's front edge (the edge facing the
# inside of the U; 2026-12-13 from photos of the lab setup, was 100 mm). The robot faces 45 deg diagonally "south-east": halfway between the inside
# of the U (-x) and the opening of the U (+y), i.e. world yaw +135 deg.
# Compass as in the viewer's start view (standing in the opening, looking at the bottom table):
# north = towards the bottom table (-y), south = towards the opening (+y), east = -x, west = +x.
# (Correction 2026-11-22: first faced north-east, -135 deg, into the corner; it should face south-east.)
# (Correction 2026-11-22: first placed on the bottom table; it belongs on the left table.)
ADAPTER_TABLE = "TableLeft"
ADAPTER_END = -1  # which end of that table, in its own frame: -1 = local -x (for TableLeft: next to the bottom table)
ADAPTER_RADIUS = 0.175  # m
ADAPTER_THICKNESS = 0.010  # m
ADAPTER_EDGE_TO_END = 0.0  # m, plate edge -> the table's end (flush since 2026-12-13; earlier: 200, 150, 75 mm)
ADAPTER_EDGE_TO_FRONT = 0.050  # m, plate edge -> the table's front edge (measured in the lab 2026-12-13, at the 2nd slot of the top; was 100 mm)
ROBOT_FACING_DEG = 135.0  # world yaw of the robot's front ("south-east", see the compass above)
JOINT1_IN_PLATE = (0.0, 0.0085)  # m, robot's vertical axis in plate coordinates (8.5 mm off-centre, measured)


# Container (components/container02, container02 v2, as the mixer station's state since 2026-12-13): 235 x 100 x 80 mm,
# STL in mm, origin = centre of its body's bottom face, +x = handle side. Its pose comes from the mixer station's state
# (item `container`, see container_pose()). (v2: container01.)
CONTAINER_DIR = os.path.join(REPO, "components", "container02")
CONTAINER_STL = os.path.join(CONTAINER_DIR, "container02_v2.stl")  # mm


# ---------------------------------------------------------------- mixer station (scene.yaml + module files)
SCENE_FILE = os.path.join(HERE, "scene.yaml")
STATION = "mixer_station"
MODULE_SCRIPTS = os.path.join(REPO, "module", "scripts")


def _module_rules():
    """module/scripts/module_rules.py (needs pyyaml + numpy), the code the kitchen preview places modules with."""
    if MODULE_SCRIPTS not in sys.path:
        sys.path.insert(0, MODULE_SCRIPTS)
    import module_rules

    return module_rules


def station_entry() -> dict:
    """The mixer station's entry in scene.yaml (on, at, yaw)."""
    mr = _module_rules()
    import yaml

    with open(SCENE_FILE) as f:
        scene = yaml.load(f, Loader=mr.Yaml12Loader) or {}
    return next(e for e in scene.get("modules") or [] if e.get("module") == STATION)


def station_frame(places):
    """(module, frame) of the mixer station in the world, exactly as preview_kitchen.py's module_frame(): placed by
    scene.yaml on its table, the frame raised by the board (boundary.raised_by)."""
    mr = _module_rules()
    entry = station_entry()
    m = mr.load_module(STATION)
    x, y = (list(entry.get("at") or [0.0, 0.0]) + [0.0, 0.0])[:2]
    wx, wy, wyaw = on_table(places, entry["on"], float(x), float(y), float(entry.get("yaw", 0.0)))
    members = m["desc"].get("members") or {}
    zmin = min([mem["pose"][2] for mem in members.values() if "pose" in (mem or {})] + [0.0])
    return m, mr.Frame(wx, wy, table_top(entry["on"]) + mr.frame_height(m) - zmin, wyaw)


def _yaw180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _in_world(fr, pose):
    """(x, y, z, yaw) in the station frame -> world (x, y, yaw)."""
    p = fr.point(pose[:3])
    return float(p[0]), float(p[1]), _yaw180(fr.yaw + pose[3])


def container_pose(places):
    """World (x, y, yaw) of the container's origin (centre of its bottom face, +x = handle): the station state's item
    `container` (its `origin: corner` turned into the component origin, as the preview draws its mesh)."""
    mr = _module_rules()
    m, fr = station_frame(places)
    return _in_world(fr, mr.component_pose(m["state"]["items"]["container"]))


def adapter_pose(places, length: float = TABLE_LENGTH, width: float = TABLE_WIDTH):
    """World (x, y, yaw) of the adapter plate centre. Plate yaw = robot facing + 90 deg, because the
    robot's front is the plate's -y direction."""
    px = ADAPTER_END * (length / 2 - ADAPTER_EDGE_TO_END - ADAPTER_RADIUS)
    py = width / 2 - ADAPTER_EDGE_TO_FRONT - ADAPTER_RADIUS  # the top is flush with the table's front edge (+y)
    x, y, _ = on_table(places, ADAPTER_TABLE, px, py, 0.0)
    return x, y, ROBOT_FACING_DEG + 90.0


# Franka Panda on the adapter: components/franka_panda (franka_cfg.py) = the robot the pouring training
# uses (settings v1, not final). Isaac Lab: franka_cfg.isaac_cfg(). MuJoCo preview: the same settings
# (franka_cfg.mujoco_settings()) applied to MuJoCo Menagerie franka_emika_panda/panda.xml (same Franka
# description, links and joints; copy in components/franka_panda/mujoco since 2026-12-13; HESTIA_PANDA_MJCF or
# --panda-xml still override it).
# (2026-11-22: replaces the earlier choice of Isaac Lab's default / high_pd Panda, which did not match the training.)
# Base (link0) origin = the robot's vertical axis (joint 1) on the base's bottom face, +x = robot front.
FRANKA_DIR = os.path.join(REPO, "components", "franka_panda")
# The scene spawns the robot in the Panda's upright "home" pose (MuJoCo Menagerie keyframe "home"), not in the
# pouring training's start pose (that one is folded low near the table and only makes sense with its cups).
# Servo values and gravity still come from components/franka_panda.
# Home = the real robot's home on minga-17 (teleop configs/workstations/minga17.yaml `home_q`, chosen on site 2026-12-13:
# straight down, joints 1, 3, 5 = 0, gripper vertical, fingers along base x). v2: (0, 0, 0, -1.57079, 0, 1.57079, -0.7853).
# 2026-12-18 sim draft (NOT on the real robot): the pregrasp pose of the horizontal gripper02 handle grasp (TCP 0.10 m
# out along the handle of container02, mixer_station.state.yaml yaw 0, gripper horizontal), ELBOW UP like the real
# robot's pour (video 2026-12-18): IK preferring a high elbow (joint 4 at 0.55 m above the base, was 0.37 m with the
# elbow-down pose (-2.017, -1.276, 2.274, -2.645, -2.128, 2.205, -1.538)); joint-limit margin 0.31 rad over pregrasp,
# grasp and lift (joint 5). Sync to teleop once the path works. minga-17 home: (0.0, -0.180398, 0.0, -2.351034, 0.0,
# 2.170636, 0.785398)
# Joint 7 turned by +pi (fingers swapped, the same handle grasp): the IK's -2.168 left joint 7 no room for the
# transport (it hit its limit at every final yaw); 0.974 has ~1.9 rad on both sides.
ROBOT_SCENE_POSE = (-0.106, 0.6, -0.158, -2.761, -2.589, 1.436, 0.974)  # joints 1-7 [rad]
ROBOT_SCENE_GRIPPER = 0.04  # m per finger (open)
# 2026-12-18 sim draft (NOT on the real robot): temporary home for the transport tests, used in place of the minga-17
# home. It is the start of the MoveIt segment home -> pregrasp (ROBOT_SCENE_POSE). Found by IK: 0.30 m above and
# 0.20 m along base +x from the pregrasp, gripper already horizontal. The joint-space line to the pregrasp is
# collision-free in MoveIt (101 samples). Max joint move 0.82 rad (joint 6). Joint-limit margin 0.44 rad at home and
# 0.31 rad along the line (joint 5). Homes in the other directions left only 0.02-0.08 rad. ROBOT_SCENE_POSE stays the
# spawn pose and the grasp-episode start.
ROBOT_TEMP_HOME = (-0.123, -0.029, -0.155, -2.354, -2.458, 2.259, 0.305)  # joints 1-7 [rad]
# 2026-12-18 sim draft (NOT on the real robot): pour start = the end of the MoveIt segment "container lifted -> over the
# chute" (the goal the transport is planned to; the start is wherever the grasp ends). Taken from the full-flow run of
# 2026-12-18 (scripted grasp, before the RL grasp policy): planned with MoveIt Cartesian segments (up, across, down)
# holding the container upright, container point (-0.10, 0.05, 0.08) put 0.045 m above the chute, 0.08 m from the chute
# towards joint 1, final yaw -30 deg: the container's long side parallel to the chute opening, clear of the mixer head
# (56 mm in MoveIt). Isaac reached it with the container at (1.208, 0.897, 0.935), tilted 2.2 deg, no beans lost.
# Joint-limit margin 0.175 rad (joint 4). Fixed as the goal for the transport from the RL grasp (2026-12-20).
ROBOT_POUR_START = (-0.2557, -0.3989, -0.1767, -2.8965, -2.141, 1.9265, 0.209)  # joints 1-7 [rad]
PANDA_MJCF = os.environ.get(
    "HESTIA_PANDA_MJCF",
    os.path.join(FRANKA_DIR, "mujoco", "panda.xml"),
)


def robot_pose(places, top: float = TABLE_TOP):
    """World (x, y, z, yaw) of the robot base: on the adapter's top surface, joint 1 at its measured spot."""
    x, y = joint1_world(places)
    return x, y, top + ADAPTER_THICKNESS, ROBOT_FACING_DEG


def joint1_world(places):
    """World (x, y) of the robot's vertical axis (where a robot base would be placed)."""
    x, y, yaw = adapter_pose(places)
    return to_world(x, y, yaw, *JOINT1_IN_PLATE)


# Both side tables reach 345 mm along the bottom table's ends, counted from its FRONT edge (measured 2026-12-13): their
# ends start 960 - 345 = 615 mm from its back edge (v1: halfway, 480 mm).
SIDE_TABLE_OVERLAP = 0.345  # m, bottom table's front edge -> where a side table's end starts (along the bottom table's depth)


def placements(length: float = TABLE_LENGTH, width: float = TABLE_WIDTH, gap: float = 0.0,
               overlap: float = SIDE_TABLE_OVERLAP):
    side_x = length / 2 + gap + width / 2  # side table centre: outside the bottom table's ends
    side_y = width / 2 - overlap + length / 2  # its end 'overlap' behind the bottom table's front edge (+y)
    return [
        ("TableBottom", 0.0, 0.0, 0.0),
        ("TableLeft", side_x, side_y, 90.0),  # at +x; its front (+y) turned to -x: faces the inside
        ("TableRight", -side_x, side_y, -90.0),  # at -x; its front (+y) turned to +x: faces the inside
    ]


def mixer_pose(places):
    """World (x, y, yaw) of the mixer's CAD origin (bottom, on the bowl axis; yaw = direction of its front, CAD +x):
    the station's member `mixer`, as the preview draws its mesh."""
    mr = _module_rules()
    m, fr = station_frame(places)
    return _in_world(fr, mr.component_pose(m["desc"]["members"]["mixer"]))


def board_pose(places):
    """World (x, y, yaw) of the wooden board's origin (bottom centre; yaw = its STL's X axis, the 575 mm side): the
    station's boundary (shown_as wooden_board v1), where the preview draws it."""
    mr = _module_rules()
    m, fr = station_frame(places)
    b = mr.boundary(m)
    x, y, yaw = _in_world(fr, (b["centre"][0], b["centre"][1], -mr.frame_height(m), 0.0))
    # The board is a plain 575 x 763 x 19 mm box (symmetric under 180 deg), so its yaw is given in (-90, 90]
    # (same placement; keeps the kitchen pour training's board frame, front = +y, as with v1/v2's yaw +90).
    return x, y, yaw + 180.0 if yaw <= -90.0 else (yaw - 180.0 if yaw > 90.0 else yaw)


def on_table(places, table: str, px: float, py: float, yaw_rel: float):
    """World (x, y, yaw) of an object standing at (px, py, yaw_rel) on the given table's top."""
    _, tx, ty, tyaw = next(p for p in places if p[0] == table)
    x, y = to_world(tx, ty, tyaw, px, py)
    return x, y, tyaw + yaw_rel


def to_world(x: float, y: float, yaw_deg: float, px: float, py: float) -> tuple[float, float]:
    """Point (px, py) in a table's own frame -> world, for a table placed at (x, y, yaw)."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return x + c * px - s * py, y + s * px + c * py


def quat_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    """Rotation about z as a quaternion (w, x, y, z), the convention of MuJoCo (and of Isaac Lab before 3.0)."""
    h = math.radians(yaw_deg) / 2
    return (math.cos(h), 0.0, 0.0, math.sin(h))


def quat_xyzw(yaw_deg: float) -> tuple[float, float, float, float]:
    """Rotation about z as a quaternion (x, y, z, w), the convention of Isaac Lab 3.x (create_prim, spawners,
    InitialStateCfg.rot). (Fix 2026-11-23: the Isaac spawn script used quat_wxyz, which Isaac Lab 3 reads as a
    180 deg roll for yaw 0, i.e. upside-down tables.)"""
    h = math.radians(yaw_deg) / 2
    return (0.0, 0.0, math.sin(h), math.cos(h))
