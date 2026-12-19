"""U table layout v2 (2026-12-13): as u_layout.py (v1, left unchanged: the old U-layout preview reads it), plus one
change: the bottom table is aluprofil_table v2 (a 15 mm wooden board on its top, top at 695 mm); the two side tables
stay v1 (680 mm). Per table: TABLE_VERSION, table_top(), table_stl(). And both side tables reach 345 mm along the
bottom table's ends from its front edge (SIDE_TABLE_OVERLAP, measured; v1: halfway).
Used by preview_kitchen.py, isaac/export_usd.py and (since 2026-12-19) the kitchen pour training
(training/hestia_beans_pour, kitchen_pour/layout.py).
(2026-12-19: the wooden board, mixer and container on the left table were brought in line with v1 (BOARD_SIZE,
BOARD_ON, board_top(), MIXER_ON on the board, CONTAINER_ON_BOARD, container_pose() board-aligned); v2 had been made
from a copy of v1 without its 2026-11-26 / 2026-12-06 changes. Relative to the left table they are as in v1.)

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
     Wooden board on the left table; the mixer and the container stand on it, the container in front of
         the mixer, handle pointing at the robot (BOARD_*, MIXER_ON, CONTAINER_* below)

gap         = space between the bottom table's ends and the side tables (default 0 = touching)
(v2: side_offset is replaced by SIDE_TABLE_OVERLAP below, 345 mm from the bottom table's front edge; v1 text:)
side_offset = where the side tables' back ends start, as a fraction of the bottom table's depth
              from its back edge: 0 = in line with the back edge, 0.5 = halfway (default), 1 = front edge
With three 1800 x 960 tables and side_offset 0.5: overall 3720 x 2280 mm, inside opening 1800 wide.
"""

import math
import os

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
TABLE_VERSION = {"TableBottom": "v2", "TableLeft": "v1", "TableRight": "v1"}
TABLE_BOARD = {"v1": 0.0, "v2": 0.015}  # m, wooden board on the top per table version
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
# where it stands: (table name, x, y on that table's top in the TABLE frame [m]). It stands perpendicular to
# the table with its front facing the table's front (= the inside of the U), ON THE WOODEN BOARD (its bottom
# at board_top()). x = 0: middle of the table's length; y = 0.06 (2026-11-26, was 0.1275 directly on the table).
MIXER_ON = ("TableLeft", 0.0, 0.06)
MIXER_FOOTPRINT_RADIUS = 0.33  # m, covers the footprint from its origin (0.296 back, 0.147 sideways)

# Wooden board (components/wooden_board, nominal size 575 x 763 x 19 mm, origin at bottom centre).
BOARD_STL = os.path.join(BOARD_DIR, "wooden_board_v1_nov26.stl")  # mm
BOARD_THICKNESS = 0.019  # m
BOARD_SIZE = (0.575, 0.763)  # m, along the board frame x / y (= the STL's X / Y)
# Board centre in the table frame [m]; yaw 0 relative to the left table = world yaw +90 deg, so the board's
# 763 mm side lies along world X (along the left table's depth): 60 mm front and 17 mm back margin.
BOARD_ON = ("TableLeft", 0.0, 0.0385)


def board_top() -> float:
    """Height of the board's top surface [m] (the mixer and the container stand on it)."""
    return table_top(BOARD_ON[0]) + BOARD_THICKNESS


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


# Container (components/container, container01 v3 = simplified copy of v2, 50k triangles): 190 x 120 x 70 mm, STL in mm, origin = centre of its bottom
# face. Body x -0.095..+0.065 m, the HANDLE sticks out at +x (+0.065..+0.095 m, 20 mm wide) in its own frame.
# It stands on the WOODEN BOARD (left table), in front of the mixer near the table's front edge, its sides parallel
# to the board's edges and the handle on the side facing the robot (the board-aligned direction closest to the
# robot's vertical axis; 2026-12-06, was pointing exactly at the axis, -79.5 deg). (2026-11-26: moved from the bottom table, 15 cm from that table's +x end
# / 20 cm from its front edge.) The kitchen pour training reads this pose. Fixed spot for now: the container will
# be spawned at random positions later.
CONTAINER_DIR = os.path.join(REPO, "components", "container")
CONTAINER_STL = os.path.join(CONTAINER_DIR, "container01_v3.stl")  # mm, 2.5 MB (v2 = 79 MB full detail)
CONTAINER_ON_BOARD = (0.0, 0.2815)  # m, container origin in the board frame (board +y = world -x)


def container_pose(places):
    """World (x, y, yaw) of the container (origin = bottom centre) on the board: sides parallel to the board's edges,
    handle (+x) on the side facing the robot (the direction to the robot axis, rounded to the board's 90 deg steps)."""
    bx, by, byaw = board_pose(places)
    x, y = to_world(bx, by, byaw, *CONTAINER_ON_BOARD)
    jx, jy = joint1_world(places)
    to_robot = math.degrees(math.atan2(jy - y, jx - x))
    yaw = byaw + 90.0 * round((to_robot - byaw) / 90.0)
    return x, y, (yaw + 180.0) % 360.0 - 180.0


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
ROBOT_SCENE_POSE = (0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853)  # joints 1-7 [rad]
ROBOT_SCENE_GRIPPER = 0.04  # m per finger (open)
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
    """World (x, y, yaw) of the mixer: on MIXER_ON, perpendicular to the table, its front (+x) turned to the
    table's front (+y of the table frame = the inside of the U), i.e. yaw = table yaw + 90 deg."""
    return on_table(places, *MIXER_ON, 90.0)


def board_pose(places):
    """World (x, y, yaw) of the wooden board (origin = bottom centre), long side along world X."""
    return on_table(places, *BOARD_ON, 0.0)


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
