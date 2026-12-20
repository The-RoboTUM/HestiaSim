# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hestia kitchen geometry for the kitchen beans-pour task (pure Python, no Isaac imports).

Every table, board, robot, mixer and container position comes from ``scenes/u_table_layout/u_layout_v3.py`` (layout
v3, the single source of truth of the U table layout: as v2, bottom table ``aluprofil_table`` v3 = v2 with its 15 mm
wooden board, top at 695 mm, plus a mast (draft); side tables v1, 680 mm; side tables 345 mm along the bottom table's
ends; the wooden board, mixer and container (container02) from the mixer station's module files, as the kitchen
preview places them), so the training always matches the scene. (Until 2026-12-19 it read layout v1,
``u_layout.py``; main read layout v2 from 2026-12-19.) This module only adds what the task
needs on top:

* the bean container (``components/container02``, container02 v2) as box colliders (it stands on the wooden board on
  the left table, in front of the mixer, sides parallel to the board's edges, handle towards the robot),
* simplified collision boxes of the mixer (the mixer USD's convex-decomposition colliders would close the chute hole),
* the regions that count beans as delivered into the mixer or spilled,
* generated USD files: box colliders for the three tables, the wooden board and the Panda adapter plate, and the
  container.

Frames
------
*Env frame* = the U-layout world frame: origin on the floor at the centre of the bottom table, metres, Z-up.
*Container frame* = the frame of ``components/container02/container02_v2.stl`` (converted from mm to m): origin at the
centre of the body's bottom face (the handle sticks out at +x, outside the 200 mm body), ``+x`` = the side with the handle.
*Mixer frame* = the root of the mixer USD (prim ``mum8``): 0.233 m above the mixer's bottom, so ``z = 0`` is the top
of the lid plate; ``+x`` = the mixer's front (bowl / chute side). All mixer numbers below were measured from
``components/mixer/mum8_chute_v2.usda`` (mixer v2, Mana) and ``mum8_v10_vs_original.png``.
Quaternions handed to Isaac Lab are ``(x, y, z, w)`` (Isaac Lab 3.x convention).
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

##
# Repository access
##


U_LAYOUT_FILE = Path("scenes") / "u_table_layout" / "u_layout_v3.py"
"""The U table layout the task reads (layout v3), relative to the repository root."""


def hestia_sim_root() -> Path:
    """Root of the HestiaSim repository (override with the ``HESTIA_SIM_ROOT`` environment variable)."""
    configured = os.environ.get("HESTIA_SIM_ROOT")
    # .../HestiaSim/training/hestia_beans_pour/src/hestia_beans_pour/tasks/kitchen_pour/layout.py
    root = Path(configured).expanduser().resolve() if configured else Path(__file__).resolve().parents[6]
    if not (root / U_LAYOUT_FILE).is_file():
        raise FileNotFoundError(
            f"HestiaSim repository not found at {root} (expected {U_LAYOUT_FILE.as_posix()}). The kitchen task "
            "reads the U table layout from the repository; install the project editable (uv sync does) or set "
            "HESTIA_SIM_ROOT=<path to HestiaSim>."
        )
    return root


@lru_cache(maxsize=1)
def u_layout():
    """The scene's layout module (:data:`U_LAYOUT_FILE`, v3), loaded from its file (no ``sys.path`` changes)."""
    path = hestia_sim_root() / U_LAYOUT_FILE
    spec = importlib.util.spec_from_file_location("hestia_u_layout_v3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quat_xyzw_from_yaw(yaw_deg: float) -> tuple[float, float, float, float]:
    """Rotation about +z as an Isaac Lab ``(x, y, z, w)`` quaternion."""
    half = math.radians(yaw_deg) / 2.0
    return (0.0, 0.0, math.sin(half), math.cos(half))


##
# Bean container (components/container02, measured on container02_v2.stl), in the container frame [m]
##
# Measured from the STL (sections through the mesh, 2026-12-18; same method gives container01's values exactly): an
# open rectangular box, 200 x 100 mm outside, 80 mm high, 3 mm walls and a 4 mm floor, plus a solid handle on the +x
# side (x 0.100..0.135), the same section at every height: dovetail-shaped seen from above, 10 mm wide at the wall
# (x 0.103) and 23.3 mm at its end (x 0.134), top flush with the rim (z 0.080); its bottom is a fillet down to the
# wall (z 0.012 at x 0.101, 0.020 at 0.105, 0.026 at 0.112, 0.030 from x ~0.120). The collider approximates the
# handle with three boxes along x (mean width and lowest bottom of each piece's span). The gripper (max. 74 mm with
# the printed fingers) cannot span the box, so the container is grasped at the handle.
# (Until 2026-12-18: container01, 160 x 120 x 69.95 mm, 5 mm walls, hook handle; the mixer station holds container02
# since 2026-12-13, module/mixer_station/mixer_station.state.yaml.)

CONTAINER_STL = "components/container02/container02_v2.stl"
CONTAINER_BODY_X = (-0.100, 0.100)
CONTAINER_HALF_Y = 0.050
CONTAINER_HEIGHT = 0.080
CONTAINER_WALL = 0.003
CONTAINER_FLOOR = 0.004
HANDLE_X = (0.100, 0.135)
HANDLE_HALF_Y = 0.01165
"""Half width of the handle at its widest (its end, x 0.134): the handle's footprint."""
HANDLE_BOXES = {
    "handle_neck": ((0.100, 0.110), 0.0055, (0.012, CONTAINER_HEIGHT)),
    "handle_mid": ((0.110, 0.122), 0.0078, (0.026, CONTAINER_HEIGHT)),
    "handle_end": ((0.122, 0.135), 0.0105, (0.029, CONTAINER_HEIGHT)),
}
"""Handle colliders: ``name: (x range, half width, z range)``."""

CONTAINER_CAVITY_LO = (CONTAINER_BODY_X[0] + CONTAINER_WALL, -CONTAINER_HALF_Y + CONTAINER_WALL, CONTAINER_FLOOR)
CONTAINER_CAVITY_HI = (CONTAINER_BODY_X[1] - CONTAINER_WALL, CONTAINER_HALF_Y - CONTAINER_WALL, CONTAINER_HEIGHT)
"""Inner cavity (x -0.097..0.097, y +-0.047, z 0.004..0.080): 194 x 94 x 76 mm."""
CONTAINER_CAVITY_CENTRE_X = 0.5 * (CONTAINER_CAVITY_LO[0] + CONTAINER_CAVITY_HI[0])
"""The cavity is centred on the frame origin (container02: the handle is outside the 200 mm body)."""

HANDLE_GRASP_POINT = (0.115, 0.0, 0.060)
"""Where the TCP holds the handle (gripper02 horizontal, as on the real robot 2026-12-18): the fingertips 5 mm past
the TCP at x 0.110, so the 9 mm tip pads lie on ``handle_mid`` (x 0.110..0.122), 4..10 mm clear of the body wall;
z 0.060 keeps the 30 mm pad height (z 0.045..0.075) on the handle. A choice, not a measurement."""
HANDLE_GRASP_TCP_QUAT = (0.0, -0.70710678, 0.0, 0.70710678)
"""TCP orientation for the handle grasp, ``(x, y, z, w)`` in the container frame: -90 deg about y = gripper
HORIZONTAL, pointing along the handle into the container (TCP z = container -x), TCP x up, fingers closing along the
container's y axis across the handle; like the real robot's grasp (video 2026-12-18). The grasp turned by 180 deg
about the TCP axis (fingers swapped, TCP x down) is equivalent. (Before 2026-12-18: (0, 1, 0, 0), from above.)"""
HANDLE_TORSIONAL_PATCH_RADIUS = 0.01
"""Contact-patch radius for torsional friction on the handle's colliders [m] (PhysX ``torsionalPatchRadius``).

The hand holds the container at the handle with the fingers closing across it; the box's weight hangs ~10 cm to the
side and twists it about the finger axis. Only friction *torque* at the finger pads resists that. PhysX applies none
for point contacts by default, so without this the handle is a frictionless hinge and the container swings down out
of the hand as soon as it is lifted (seen with the scripted expert). 1 cm ~ a real rubber finger pad's contact."""
HANDLE_WIDTH = 2.0 * HANDLE_BOXES["handle_mid"][1]
"""Gripper width when holding the handle [m]: the ``handle_mid`` collider's width (15.6 mm) under the tip pads in the
horizontal grasp (the measured taper, half width 5 mm at x 0.105 + 0.25 per m, gives 15 mm at x 0.115)."""


def container_rim_points() -> tuple[tuple[float, float, float], ...]:
    """Corners and edge midpoints of the cavity's rim, in the container frame (the possible pouring lips)."""
    (x0, y0, _), (x1, y1, z) = CONTAINER_CAVITY_LO, CONTAINER_CAVITY_HI
    xm = 0.5 * (x0 + x1)
    return ((x0, y0, z), (x0, y1, z), (x1, y0, z), (x1, y1, z), (x0, 0.0, z), (x1, 0.0, z), (xm, y0, z), (xm, y1, z))


def container_collider_boxes() -> tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...]:
    """``(name, centre, half extents)`` of the container's box colliders (floor, 4 walls, 3 handle pieces)."""
    (bx0, bx1), hy, h = CONTAINER_BODY_X, CONTAINER_HALF_Y, CONTAINER_HEIGHT
    (cx0, cy0, _), (cx1, cy1, _) = CONTAINER_CAVITY_LO, CONTAINER_CAVITY_HI
    boxes = {
        "floor": _box((bx0, bx1), (-hy, hy), (0.0, CONTAINER_FLOOR)),
        "wall_px": _box((cx1, bx1), (-hy, hy), (CONTAINER_FLOOR, h)),
        "wall_nx": _box((bx0, cx0), (-hy, hy), (CONTAINER_FLOOR, h)),
        "wall_py": _box((cx0, cx1), (cy1, hy), (CONTAINER_FLOOR, h)),
        "wall_ny": _box((cx0, cx1), (-hy, cy0), (CONTAINER_FLOOR, h)),
    }
    for name, (xr, half_y, zr) in HANDLE_BOXES.items():
        boxes[name] = _box(xr, (-half_y, half_y), zr)
    return tuple((name, centre, half) for name, (centre, half, _) in boxes.items())


##
# Mixer geometry in the mixer frame (z = 0 at the top of the lid plate, +x = front)
##

MIXER_ROOT_LIFT = 0.233
"""Height of the mixer frame above the mixer's bottom [m] (``u_layout.MIXER_BOTTOM_OFFSET``)."""

# Chute (funnel on the lid): floor opening x 0.078..0.114, |y| <= ~0.040 at z = 0. Its back wall rises from
# (x 0.0777, z 0) to (0.060, 0.049), its front lip from (0.1147, 0) to (0.130, 0.0234); the funnel's top opening is
# the slanted plane z = 0.049 - 0.35 (x - 0.060) for x in 0.060..0.130, about 0.11 m wide.
CHUTE_HOLE_X = (0.078, 0.114)
CHUTE_HOLE_HALF_Y = 0.040
CHUTE_TOP_CENTRE = (0.095, 0.0, 0.037)
"""Centre of the funnel's (slanted) top opening [m]."""
POUR_TARGET_ABOVE_CHUTE = 0.045
"""The reward guides the container mouth to this height above :data:`CHUTE_TOP_CENTRE` [m]."""

# Collision boxes: (name, centre, half extents, rotation about the mixer's y axis [deg]).
# They replace the mixer USD's colliders (convex decomposition would close the chute hole and the bowl).


def _slanted_wall(p0, p1, thickness, half_y, into):
    """Box whose large face runs from p0 to p1 (x, z) and that extends ``thickness`` towards ``into`` (+1/-1 = the
    side of the +x / -x normal)."""
    dx, dz = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dz)
    # normal of the face, oriented to the material side
    nx, nz = dz / length, -dx / length
    if (nx > 0) != (into > 0):
        nx, nz = -nx, -nz
    cx = 0.5 * (p0[0] + p1[0]) + 0.5 * thickness * nx
    cz = 0.5 * (p0[1] + p1[1]) + 0.5 * thickness * nz
    # rotation about y that turns the box's local +z into the face direction (dx, dz)
    pitch = math.degrees(math.atan2(dx, dz))
    return (cx, 0.0, cz), (0.5 * thickness, half_y, 0.5 * length + 0.002), pitch


def _box(x, y, z):
    """Axis-aligned box from (lo, hi) ranges -> (centre, half extents, 0 deg)."""
    return (
        (0.5 * (x[0] + x[1]), 0.5 * (y[0] + y[1]), 0.5 * (z[0] + z[1])),
        (0.5 * (x[1] - x[0]), 0.5 * (y[1] - y[0]), 0.5 * (z[1] - z[0])),
        0.0,
    )


def _mixer_collider_boxes():
    hx0, hx1 = CHUTE_HOLE_X
    hy = CHUTE_HOLE_HALF_Y
    lid_r = 0.122
    lid_z = (-0.011, 0.0)
    boxes = {
        # machine (measured from machine_rough): base plate, bowl seat, column, head, drive coupling
        "base_plate": _box((-0.296, 0.161), (-0.1115, 0.1115), (-0.233, -0.191)),
        "bowl_seat": _box((-0.090, 0.090), (-0.090, 0.090), (-0.191, -0.173)),
        "column": _box((-0.296, -0.125), (-0.1115, 0.1115), (-0.191, 0.052)),
        "head": _box((-0.296, 0.058), (-0.1115, 0.1115), (0.052, 0.106)),
        "coupling": _box((-0.032, 0.032), (-0.032, 0.032), (0.022, 0.052)),
        # bowl (inner radius 0.12 at the rim, bottom at z = -0.173), as a square box
        "bowl_bottom": _box((-0.12, 0.12), (-0.12, 0.12), (-0.183, -0.173)),
        "bowl_wall_px": _box((0.12, 0.13), (-0.13, 0.13), (-0.183, -0.011)),
        "bowl_wall_nx": _box((-0.13, -0.12), (-0.13, 0.13), (-0.183, -0.011)),
        "bowl_wall_py": _box((-0.12, 0.12), (0.12, 0.13), (-0.183, -0.011)),
        "bowl_wall_ny": _box((-0.12, 0.12), (-0.13, -0.12), (-0.183, -0.011)),
        # lid plate with the chute hole cut out (4 boxes around the hole)
        "lid_back": _box((-lid_r, hx0), (-lid_r, lid_r), lid_z),
        "lid_front": _box((hx1, lid_r), (-lid_r, lid_r), lid_z),
        "lid_side_py": _box((hx0, hx1), (hy, lid_r), lid_z),
        "lid_side_ny": _box((hx0, hx1), (-lid_r, -hy), lid_z),
        # raised parts of the lid: hub around the drive coupling, handle at the back
        "lid_hub": _box((-0.050, 0.050), (-0.063, 0.063), (0.0, 0.049)),
        "lid_handle": _box((-0.116, -0.045), (-0.053, 0.053), (0.0, 0.033)),
        # chute side walls (inner face at the hole's side)
        "chute_side_py": _box((0.058, 0.132), (hy, hy + 0.006), (0.0, 0.036)),
        "chute_side_ny": _box((0.058, 0.132), (-hy - 0.006, -hy), (0.0, 0.036)),
    }
    # chute back wall (solid wedge; its inner face leans back) and front lip (thin, leans forward)
    boxes["chute_back"] = _slanted_wall((0.0777, 0.0), (0.060, 0.049), 0.012, 0.058, into=-1)
    boxes["chute_front"] = _slanted_wall((0.1147, 0.0), (0.130, 0.0234), 0.006, 0.058, into=+1)
    return tuple((name, *box) for name, box in boxes.items())


MIXER_COLLIDER_BOXES = _mixer_collider_boxes()

# Bean regions in the mixer frame, as (lower, upper) corners of boxes [m].
MIXER_BOWL_REGION = ((-0.118, -0.118, -0.175), (0.118, 0.118, -0.012))
"""Below the lid inside the bowl: beans here went through the chute."""
MIXER_CHUTE_REGION = ((0.062, -0.052, -0.012), (0.128, 0.052, 0.024))
"""Inside the funnel, below its top opening, and in the hole through the lid plate."""
MIXER_BBOX_REGION = ((-0.300, -0.150, -0.235), (0.170, 0.150, 0.120))
"""The whole mixer; a resting bean in here that is not delivered lies on the lid / machine (= spilled)."""


##
# Resolved layout
##


@dataclass(frozen=True)
class KitchenLayout:
    """All poses the task needs, in the env (= U-layout world) frame."""

    table_top: float
    """Top of the robot's table (the left table, v1: 680 mm) [m]; the bottom table (v2 / v3) is 15 mm higher."""
    support_top: float
    """Top of the wooden board [m]: the mixer and the container stand on it."""
    board_pos: tuple[float, float, float]
    """Board origin (centre of its bottom face) [m]."""
    board_yaw_deg: float
    robot_pos: tuple[float, float, float]
    robot_yaw_deg: float
    robot_home: tuple[float, ...]
    gripper_open: float
    mixer_pos: tuple[float, float, float]
    """Position of the mixer frame (lid plate top), not of its bottom."""
    mixer_yaw_deg: float
    mixer_usd: str
    cup_pos: tuple[float, float, float]
    """Container base centre on the board."""
    cup_yaw_deg: float

    @property
    def robot_rot(self) -> tuple[float, float, float, float]:
        return quat_xyzw_from_yaw(self.robot_yaw_deg)

    @property
    def mixer_rot(self) -> tuple[float, float, float, float]:
        return quat_xyzw_from_yaw(self.mixer_yaw_deg)

    @property
    def cup_rot(self) -> tuple[float, float, float, float]:
        return quat_xyzw_from_yaw(self.cup_yaw_deg)

    def mixer_point(self, local: tuple[float, float, float]) -> tuple[float, float, float]:
        """A point given in the mixer frame -> env frame (nominal mixer pose)."""
        x, y = u_layout().to_world(self.mixer_pos[0], self.mixer_pos[1], self.mixer_yaw_deg, local[0], local[1])
        return (x, y, self.mixer_pos[2] + local[2])

    @property
    def pour_target(self) -> tuple[float, float, float]:
        """Nominal point above the funnel that the container mouth is guided to (env frame)."""
        cx, cy, cz = CHUTE_TOP_CENTRE
        return self.mixer_point((cx, cy, cz + POUR_TARGET_ABOVE_CHUTE))


@lru_cache(maxsize=1)
def kitchen_layout() -> KitchenLayout:
    """Resolve the task poses from the scene's layout v3 (scene defaults: no gap, side tables 345 mm along the bottom
    table's ends)."""
    lay = u_layout()
    places = lay.placements(lay.TABLE_LENGTH, lay.TABLE_WIDTH)
    robot_table_top = lay.table_top(lay.ADAPTER_TABLE)
    rx, ry, rz, ryaw = lay.robot_pose(places, robot_table_top)
    mx, my, myaw = lay.mixer_pose(places)
    bx, by, byaw = lay.board_pose(places)
    cx, cy, cyaw = lay.container_pose(places)
    top = lay.board_top()
    return KitchenLayout(
        table_top=robot_table_top,
        support_top=top,
        board_pos=(bx, by, lay.table_top(lay.station_entry()["on"])),
        board_yaw_deg=byaw,
        robot_pos=(rx, ry, rz),
        robot_yaw_deg=ryaw,
        robot_home=tuple(lay.ROBOT_SCENE_POSE),
        gripper_open=lay.ROBOT_SCENE_GRIPPER,
        mixer_pos=(mx, my, top + lay.MIXER_BOTTOM_OFFSET),
        mixer_yaw_deg=myaw,
        mixer_usd=os.path.abspath(lay.MIXER_USD),
        cup_pos=(cx, cy, top),
        cup_yaw_deg=cyaw,
    )


##
# Static colliders of the U layout (tables + wooden board + Panda adapter), written as a small USD file
##

_ALU = (0.75, 0.77, 0.80)
_SHEET = (0.12, 0.13, 0.14)
_ADAPTER = (0.35, 0.35, 0.38)
_BOARD = (0.93, 0.93, 0.90)
_TABLE_BOARD = (0.80, 0.66, 0.46)  # wooden board of a table v2 / v3 (as in scenes/u_table_layout/preview_kitchen.py)

TABLE_BACK_SHEET = {"v1": True, "v2": False, "v3": False}
"""Per table version (components/aluprofil_table/README.md): v1 has the 420 mm back sheet, v2 has none, v3 = v2 + a
mast (the mast and its arm are above 1.5 m, out of the arm's reach: no colliders)."""


def _table_boxes(length: float, width: float, top: float, board: float = 0.0, back_sheet: bool = True):
    """Boxes of one aluprofil table in its own frame (front = +y), following make_table.py's defaults: 80 mm
    profiles, 85 mm feet, 840 mm top flush with the front, 3 tall back uprights with crossbar and back sheet.

    ``top`` = the aluminium top's surface. ``board`` > 0 (tables v2, v3): a wooden board of that thickness on it, over the
    whole 1800 x 960 footprint (its 80 x 80 mm notches around the back uprights are left out: the uprights fill them).
    ``back_sheet`` False (tables v2, v3): no back sheet."""
    s, h = 0.08, 0.04
    plate, plate_w = 0.015, 0.84
    frame_top = top - plate
    back_top = 0.085 + 1.32  # feet + back uprights
    boxes = [
        ("top", (0.0, width / 2 - plate_w / 2, top - plate / 2), (length, plate_w, plate), _ALU),
        ("rail_front", (0.0, width / 2 - h, frame_top - h), (length, s, s), _ALU),
        ("rail_back", (0.0, -width / 2 + h, frame_top - h), (length, s, s), _ALU),
        ("crossbar", (0.0, -width / 2 + h, back_top + h), (length, s, s), _ALU),
    ]
    if back_sheet:
        # back sheet on the inner face of the uprights, 420 mm high, top 50 mm above the crossbar
        boxes.append(
            ("back_sheet", (0.0, -width / 2 + s + 0.005, back_top + s + 0.05 - 0.21), (length, 0.01, 0.42), _SHEET)
        )
    if board > 0.0:
        boxes.append(("board", (0.0, 0.0, top + board / 2), (length, width, board), _TABLE_BOARD))
    for k, x in enumerate((-length / 2 + h, 0.0, length / 2 - h)):
        boxes.append((f"leg_front_{k}", (x, width / 2 - h, (frame_top - s) / 2), (s, s, frame_top - s), _ALU))
        boxes.append((f"upright_{k}", (x, -width / 2 + h, back_top / 2), (s, s, back_top), _ALU))
    for k, x in enumerate((-length / 2 + h, length / 2 - h)):
        boxes.append((f"rail_side_{k}", (x, 0.0, frame_top - h), (s, width - 2 * s, s), _ALU))
    return boxes


def _visual_reference(name: str, usd_path: str, translate, yaw: float) -> list[str]:
    """An instanceable, collision-free prim that references a visual mesh USD (see :mod:`visual_meshes`)."""
    return [
        f'    def Xform "{name}" (',
        "        instanceable = true",
        f"        prepend references = @{usd_path}@",
        "    )",
        "    {",
        f"        double3 xformOp:translate = ({translate[0]:.6f}, {translate[1]:.6f}, {translate[2]:.6f})",
        f"        float xformOp:rotateZ = {yaw:.6f}",
        '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]',
        "    }",
    ]


def kitchen_statics_usda(visuals: dict[str, str] | None = None) -> str:
    """USD text of the static U layout: box colliders of the three tables, the wooden board and the Panda adapter.

    Each table gets the boxes of its version (``TABLE_VERSION`` of the layout: the bottom table is v3, with its wooden
    board and without the back sheet). ``visuals`` (``{"table_v1", "table_v3", "board", "adapter": USD path}``, from
    :func:`visual_meshes.visual_mesh_paths`): add the components' real meshes for looks and hide the collider boxes
    (they keep colliding). ``None``: visible boxes."""
    hidden = '        token visibility = "invisible"' if visuals else None
    lay = u_layout()
    places = lay.placements(lay.TABLE_LENGTH, lay.TABLE_WIDTH)
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "Kitchen"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "Kitchen"',
        "{",
    ]

    def cube(name, centre, yaw, size, color):
        lines.extend(
            [
                f'    def Cube "{name}" (',
                '        prepend apiSchemas = ["PhysicsCollisionAPI"]',
                "    )",
                "    {",
                "        double size = 1",
                "        bool physics:collisionEnabled = 1",
                f"        color3f[] primvars:displayColor = [({color[0]}, {color[1]}, {color[2]})]",
                *([hidden] if hidden else []),
                f"        double3 xformOp:translate = ({centre[0]:.6f}, {centre[1]:.6f}, {centre[2]:.6f})",
                f"        float xformOp:rotateZ = {yaw:.6f}",
                f"        float3 xformOp:scale = ({size[0]:.6f}, {size[1]:.6f}, {size[2]:.6f})",
                '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ", "xformOp:scale"]',
                "    }",
            ]
        )

    for table, tx, ty, tyaw in places:
        version = lay.TABLE_VERSION[table]
        parts = _table_boxes(
            lay.TABLE_LENGTH, lay.TABLE_WIDTH, lay.TABLE_TOP, lay.TABLE_BOARD[version], TABLE_BACK_SHEET[version]
        )
        for part, (px, py, pz), size, color in parts:
            wx, wy = lay.to_world(tx, ty, tyaw, px, py)
            cube(f"{table}_{part}", (wx, wy, pz), tyaw, size, color)

    bx, by, byaw = lay.board_pose(places)
    board_table_top = lay.table_top(lay.station_entry()["on"])
    cube(
        "WoodenBoard",
        (bx, by, board_table_top + lay.BOARD_THICKNESS / 2),
        byaw,
        (lay.BOARD_SIZE[0], lay.BOARD_SIZE[1], lay.BOARD_THICKNESS),
        _BOARD,
    )

    ax, ay, _ = lay.adapter_pose(places)
    adapter_table_top = lay.table_top(lay.ADAPTER_TABLE)
    az = adapter_table_top + lay.ADAPTER_THICKNESS / 2
    lines.extend(
        [
            '    def Cylinder "PandaAdapter" (',
            '        prepend apiSchemas = ["PhysicsCollisionAPI"]',
            "    )",
            "    {",
            '        uniform token axis = "Z"',
            f"        double radius = {lay.ADAPTER_RADIUS}",
            f"        double height = {lay.ADAPTER_THICKNESS}",
            "        bool physics:collisionEnabled = 1",
            f"        color3f[] primvars:displayColor = [({_ADAPTER[0]}, {_ADAPTER[1]}, {_ADAPTER[2]})]",
            *([hidden] if hidden else []),
            f"        double3 xformOp:translate = ({ax:.6f}, {ay:.6f}, {az:.6f})",
            '        uniform token[] xformOpOrder = ["xformOp:translate"]',
            "    }",
        ]
    )
    if visuals:
        # the components' meshes, at the same poses as in the scene (all STL origins = bottom centre, see READMEs)
        for table, tx, ty, tyaw in places:
            mesh = visuals[f"table_{lay.TABLE_VERSION[table]}"]
            lines.extend(_visual_reference(f"{table}_visual", mesh, (tx, ty, 0.0), tyaw))
        lines.extend(_visual_reference("WoodenBoard_visual", visuals["board"], (bx, by, board_table_top), byaw))
        ax, ay, ayaw = lay.adapter_pose(places)
        lines.extend(
            _visual_reference("PandaAdapter_visual", visuals["adapter"], (ax, ay, adapter_table_top), ayaw)
        )
    lines.extend(["}", ""])
    return "\n".join(lines)


_CONTAINER_COLOR = (0.92, 0.92, 0.88)


def container_usda(mass: float = 0.30, visual: str | None = None) -> str:
    """USD text of the bean container: one rigid body (root prim) with box colliders.

    The boxes are the container's real shape up to the ~4 mm corner roundings and the rounded bottom of the handle
    leg (a PhysX moving body needs convex shapes; a convex hull would fill the cavity). ``mass`` is authored on the
    root, PhysX derives centre of mass and inertia from the boxes (uniform material). ``visual`` (USD of
    container02_v2, :mod:`visual_meshes`): show that mesh (no collision) and hide the boxes; ``None``: visible boxes."""
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "Container"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "Container" (',
        '    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
        ")",
        "{",
        f"    float physics:mass = {float(mass):.6f}",
    ]
    for name, centre, half in container_collider_boxes():
        handle = name.startswith("handle")
        api = '["PhysicsCollisionAPI", "PhysxCollisionAPI"]' if handle else '["PhysicsCollisionAPI"]'
        torsion = (
            [
                f"        float physxCollision:torsionalPatchRadius = {HANDLE_TORSIONAL_PATCH_RADIUS}",
                f"        float physxCollision:minTorsionalPatchRadius = {HANDLE_TORSIONAL_PATCH_RADIUS}",
            ]
            if handle
            else []
        )
        lines.extend(
            [
                f'    def Cube "{name}" (',
                f"        prepend apiSchemas = {api}",
                "    )",
                "    {",
                "        double size = 1",
                "        bool physics:collisionEnabled = 1",
                *torsion,
                f"        color3f[] primvars:displayColor = [{_CONTAINER_COLOR}]",
                *(['        token visibility = "invisible"'] if visual else []),
                f"        double3 xformOp:translate = ({centre[0]:.6f}, {centre[1]:.6f}, {centre[2]:.6f})",
                f"        float3 xformOp:scale = ({2 * half[0]:.6f}, {2 * half[1]:.6f}, {2 * half[2]:.6f})",
                '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
                "    }",
            ]
        )
    if visual:
        lines.extend(_visual_reference("visual", visual, (0.0, 0.0, 0.0), 0.0))
    lines.extend(["}", ""])
    return "\n".join(lines)


def _write_content_addressed(text: str, stem: str, directory: str | os.PathLike | None) -> str:
    """Write ``text`` once as ``<stem>_<hash>.usda`` (atomic) and return its path."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    folder = Path(directory) if directory is not None else Path(tempfile.gettempdir()) / "hestia_kitchen_pour"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}_{digest}.usda"
    if not path.is_file():
        tmp = folder / f".{path.name}.{os.getpid()}.tmp"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    return str(path)


def write_kitchen_statics_usda(
    directory: str | os.PathLike | None = None, visuals: dict[str, str] | None = None
) -> str:
    """Write :func:`kitchen_statics_usda` once (content-addressed, atomic) and return its path."""
    return _write_content_addressed(kitchen_statics_usda(visuals), "kitchen_statics", directory)


def write_container_usda(
    directory: str | os.PathLike | None = None, mass: float = 0.30, visual: str | None = None
) -> str:
    """Write :func:`container_usda` once (content-addressed, atomic) and return its path."""
    return _write_content_addressed(container_usda(mass, visual), "container02_v2", directory)


def container_footprint_world() -> dict[str, tuple[tuple[float, float], ...]]:
    """Nominal footprint of the container, env frame: ``{part: 4 corners (x, y)}`` for the box (``"body"``) and the
    handle, counter-clockwise."""
    lay = kitchen_layout()
    c, s = math.cos(math.radians(lay.cup_yaw_deg)), math.sin(math.radians(lay.cup_yaw_deg))
    parts = {
        "body": (CONTAINER_BODY_X, (-CONTAINER_HALF_Y, CONTAINER_HALF_Y)),
        "handle": (HANDLE_X, (-HANDLE_HALF_Y, HANDLE_HALF_Y)),
    }
    out = {}
    for name, ((x0, x1), (y0, y1)) in parts.items():
        corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        out[name] = tuple((lay.cup_pos[0] + c * x - s * y, lay.cup_pos[1] + s * x + c * y) for x, y in corners)
    return out


def _in_board_frame(lay: KitchenLayout, x: float, y: float) -> tuple[float, float]:
    """Env-frame point (x, y) -> the board frame (origin = board centre)."""
    c, s = math.cos(math.radians(lay.board_yaw_deg)), math.sin(math.radians(lay.board_yaw_deg))
    dx, dy = x - lay.board_pos[0], y - lay.board_pos[1]
    return c * dx + s * dy, -s * dx + c * dy


def placement_report() -> str:
    """Where to put the real container on the wooden board (for the real kitchen / sim-to-real)."""
    lay = kitchen_layout()
    board = u_layout().BOARD_SIZE
    fp = container_footprint_world()
    corners = [_in_board_frame(lay, x, y) for part in fp.values() for x, y in part]
    ox, oy = _in_board_frame(lay, lay.cup_pos[0], lay.cup_pos[1])
    c, s = math.cos(math.radians(lay.cup_yaw_deg)), math.sin(math.radians(lay.cup_yaw_deg))
    gx, gy, gz = HANDLE_GRASP_POINT
    grasp = (lay.cup_pos[0] + c * gx - s * gy, lay.cup_pos[1] + s * gx + c * gy, lay.cup_pos[2] + gz)
    reach = math.hypot(grasp[0] - lay.robot_pos[0], grasp[1] - lay.robot_pos[1])
    turn = (lay.cup_yaw_deg - (lay.board_yaw_deg - 90.0) + 180.0) % 360.0 - 180.0
    return "\n".join(
        [
            "Container 02 v2 on the wooden board (left table), in front of the mixer, sides parallel to the board's "
            "edges, handle on the side facing the robot:",
            f"  footprint origin (centre of the 200 x 100 mm body's bottom; 235 mm incl. handle): env frame "
            f"x {lay.cup_pos[0]:.4f} m, y {lay.cup_pos[1]:.4f} m, on the board at z {lay.support_top:.3f} m, "
            f"yaw {lay.cup_yaw_deg:.1f} deg",
            f"  in the board frame: {100 * (board[1] / 2 - oy):.1f} cm from the board's edge at the table front, "
            f"{100 * (board[0] / 2 - ox):.1f} / {100 * (board[0] / 2 + ox):.1f} cm from its two long edges",
            f"  handle direction {abs(turn):.1f} deg from the board's long (763 mm) edges",
            f"  closest corner -> board front edge: {100 * min(board[1] / 2 - y for _, y in corners):.1f} cm; "
            f"-> long edges: {100 * min(board[0] / 2 - abs(x) for x, _ in corners):.1f} cm",
            f"  handle grasp point (env frame): x {grasp[0]:.4f} m, y {grasp[1]:.4f} m, z {grasp[2]:.4f} m, "
            f"{reach:.3f} m from the robot's joint-1 axis",
        ]
    )


TABLE_TOP_DEPTH = 0.84
"""Depth of the table top plate, flush with the table's front edge [m] (make_table.py, as in :func:`_table_boxes`)."""
MIXER_BASE_PLATE_X = (-0.296, 0.161)
"""Mixer base plate along the mixer's front axis (mixer frame) [m], as in :data:`MIXER_COLLIDER_BOXES`."""
MIXER_BASE_PLATE_HALF_Y = 0.1115


def real_setup_report() -> str:
    """How to set up the real kitchen so it matches the training (sim-to-real), measured on the LEFT table.

    Reference edges of the left table's top: its FRONT edge (facing the inside of the U) and its NEAR END (the end
    touching the bottom table). All distances are horizontal, between real edges / axes, in mm."""
    lay = kitchen_layout()
    u = u_layout()
    places = u.placements(u.TABLE_LENGTH, u.TABLE_WIDTH)
    _, tx, ty, tyaw = next(p for p in places if p[0] == "TableLeft")
    c, s = math.cos(math.radians(tyaw)), math.sin(math.radians(tyaw))

    def table(x: float, y: float) -> tuple[float, float]:
        """Env point -> (distance from the near end, distance from the front edge) [mm]."""
        dx, dy = x - tx, y - ty
        along, depth = c * dx + s * dy, -s * dx + c * dy  # table frame: along = length, depth = +y to the front
        # rounded to a micrometre (+ 0.0) so that a flush edge prints as 0, not -0
        return round(1000 * (along + u.TABLE_LENGTH / 2), 3) + 0.0, round(1000 * (u.TABLE_WIDTH / 2 - depth), 3) + 0.0

    def env(point_local, origin, yaw_deg):
        cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        return origin[0] + cy * point_local[0] - sy * point_local[1], origin[1] + sy * point_local[
            0
        ] + cy * point_local[1]

    def span(points):
        ends = [table(*p) for p in points]
        return (min(e[0] for e in ends), max(e[0] for e in ends)), (min(e[1] for e in ends), max(e[1] for e in ends))

    def rect(x_range, y_range, origin, yaw_deg):
        return span([env((x, y), origin, yaw_deg) for x in x_range for y in y_range])

    jx, jy = u.joint1_world(places)
    ax, ay, _ = u.adapter_pose(places)
    j_end, j_front = table(jx, jy)
    (a_end, _), (a_front, _) = rect(
        (-u.ADAPTER_RADIUS, u.ADAPTER_RADIUS), (-u.ADAPTER_RADIUS, u.ADAPTER_RADIUS), (ax, ay), 0
    )
    bw, bl = u.BOARD_SIZE
    (b_end0, b_end1), (b_front0, b_front1) = rect(
        (-bw / 2, bw / 2), (-bl / 2, bl / 2), lay.board_pos, lay.board_yaw_deg
    )
    mixer = lay.mixer_pos, lay.mixer_yaw_deg
    hy = MIXER_BASE_PLATE_HALF_Y
    (m_end0, m_end1), (m_front0, m_front1) = rect(MIXER_BASE_PLATE_X, (-hy, hy), *mixer)
    chute = table(*env((0.5 * sum(CHUTE_HOLE_X), 0.0), *mixer))
    cup = lay.cup_pos, lay.cup_yaw_deg
    (c_end0, c_end1), (c_front0, c_front1) = rect(CONTAINER_BODY_X, (-CONTAINER_HALF_Y, CONTAINER_HALF_Y), *cup)
    handle_tip = table(*env((HANDLE_X[1], 0.0), *cup))
    grasp = table(*env(HANDLE_GRASP_POINT[:2], *cup))
    facing = (lay.robot_yaw_deg - tyaw) % 360.0  # robot front relative to the table's +x (along, away from the end)
    return "\n".join(
        [
            "Real kitchen setup for the kitchen pour policy (left table; distances in mm from the left table top's "
            "FRONT edge = edge facing the inside of the U, and its NEAR END = end touching the bottom table):",
            "ROBOT (Franka Panda on the Ø350 x 10 mm adapter plate):",
            f"  adapter plate edge: {a_end:.0f} from the near end, {a_front:.0f} from the front edge",
            f"  joint-1 axis: {j_end:.0f} from the near end, {j_front:.0f} from the front edge, base at "
            f"z {1000 * lay.robot_pos[2]:.0f} (table top {1000 * lay.table_top:.0f} + plate)",
            f"  facing: turned {facing:.0f} deg from 'along the table, away from the near end' towards 'straight out "
            "over the front edge' (diagonally into the U)",
            "  start pose (rad): "
            + ", ".join(f"{q:.4f}" for q in lay.robot_home)
            + f"; gripper open {lay.gripper_open}",
            f"WOODEN BOARD ({1000 * bw:.0f} x {1000 * bl:.0f} x {1000 * u.BOARD_THICKNESS:.0f} mm, "
            f"{1000 * bl:.0f} side across the table):",
            f"  front edge {b_front0:.0f} from the table's front edge, back edge "
            f"{TABLE_TOP_DEPTH * 1000 - b_front1:.0f} from the top's back edge "
            f"({TABLE_TOP_DEPTH * 1000:.0f} mm deep top)",
            f"  sides {b_end0:.0f} and {b_end1:.0f} from the near end (centred on the table's length)",
            "MIXER (front = bowl / chute side towards the table's front edge, on the board):",
            f"  base plate ({1000 * (MIXER_BASE_PLATE_X[1] - MIXER_BASE_PLATE_X[0]):.0f} x {2000 * hy:.0f} mm): front "
            f"edge {m_front0:.0f} from the table's front edge = {m_front0 - b_front0:.0f} from the board's front edge,"
            f" sides {m_end0:.0f} and {m_end1:.0f} from the near end (centred on the board)",
            f"  chute hole centre: {chute[0]:.0f} from the near end, {chute[1]:.0f} from the front edge",
            "CONTAINER (container02 v2, three layers = 408 beans, sides parallel to the board's edges, handle towards "
            "the near end / the robot):",
            f"  box (200 x 100 mm): front wall {c_front0:.0f} from the table's front edge = {c_front0 - b_front0:.0f} "
            f"from the board's front edge; back wall {m_front0 - c_front1:.0f} in front of the mixer's base plate",
            f"  box walls {c_end0:.0f} (handle side) and {c_end1:.0f} from the near end; handle tip "
            f"{handle_tip[0]:.0f} from the near end = {handle_tip[0] - b_end0:.0f} from the board's side edge",
            f"  handle centre line: {handle_tip[1]:.0f} from the table's front edge; grasp point "
            f"{grasp[0]:.0f} from the near end, 20 mm below the rim",
            "TOLERANCES the policy was trained with (place more precisely than this): container +-5 mm / +-3 deg, "
            "mixer +-5 mm / +-2 deg, robot start joints +-0.03 rad; the robot base had no noise (mount it exactly).",
        ]
    )
