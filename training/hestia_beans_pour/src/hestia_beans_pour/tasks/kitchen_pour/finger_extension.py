"""The Track 3 finger extension on both Panda fingers (components/gripper, gripper02 v2), for the kitchen pour task.

Pure Python (no Isaac imports): box colliders of the part, placed in each finger link's frame, and the TCP that
follows from them.

Where the part sits on the finger: ``FINGER_EXTENSION`` in ``components/franka_panda/franka_cfg.py`` (file, ``pos``,
``quat``), in the finger frame of MuJoCo Menagerie's ``left_finger`` / ``right_finger``. That frame is the Franka
description's ``panda_leftfinger`` / ``panda_rightfinger`` frame (0.0584 m below the hand frame, the right finger
turned 180 deg about z), which is what the Isaac Lab Franka USD uses too. NOT yet checked in Isaac Sim itself (the USD
is a remote asset): check the finger links' poses there once it runs.

Part frame (gripper02 v2 STL, mm): origin = the middle between the two bolt holes on the inner face of the mounting tab;
x along the part, its tip at x = -109.2; y across (30 mm wide); z from the tab towards the gripping side.
Measured from the STL with sections (2026-12-18):
- mounting tab: x -18..4, z -10..0 (on the finger's outer face);
- a slanted bridge from the tab up to the bar (x -28..-8);
- the bar: x -109.2..-27, its bottom from z 15.6 at the tip down to 7.1 (x <= -76), its gripping face (z top) at 30 at
  the tip (x -109..-101), dipping to 22.6 at x -76 and back to 30.1 from x -64 to -27 (a recess between the tip pad and
  the root, so only the 9 mm tip pad touches what the hand holds).
The boxes below approximate that shape (tip pad, recess and root pad kept apart); they are not exact.
"""

from __future__ import annotations

import importlib.util
import math
from functools import lru_cache
from pathlib import Path

FINGER_FRAME_IN_HAND_Z = 0.0584
"""Finger link frame below the hand frame [m] (Franka description; MuJoCo Menagerie)."""

PART_BOXES_MM = {
    "tab": ((-18.0, 4.0), (-15.0, 15.0), (-10.0, 0.0)),
    "bridge": ((-28.0, -8.0), (-15.0, 15.0), (-6.0, 6.0)),
    "bar": ((-100.0, -27.0), (-15.0, 15.0), (9.0, 22.5)),
    "tip_pad": ((-109.2, -100.0), (-15.0, 15.0), (13.7, 30.0)),
    "root_pad": ((-64.0, -27.0), (-15.0, 15.0), (22.5, 30.1)),
}
"""Collider boxes in the part frame [mm]: ``name: (x range, y range, z range)``."""

PART_TIP_X_MM = -109.2
"""The part's tip along its x axis [mm] (components/gripper/README.md)."""
PART_GRIP_FACE_Z_MM = 30.0
"""The tip pad's gripping face in the part frame [mm] (measured)."""
TCP_ABOVE_TIP = 0.005
"""TCP height above the fingertips [m], as the pour task's 0.107 m sits ~5 mm above the standard finger's tip."""


def _franka_cfg(hestia_sim_root: Path):
    path = hestia_sim_root / "components" / "franka_panda" / "franka_cfg.py"
    spec = importlib.util.spec_from_file_location("hestia_franka_cfg", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _quat_to_matrix(w: float, x: float, y: float, z: float) -> tuple[tuple[float, float, float], ...]:
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def _apply(R, v):
    return tuple(sum(R[i][j] * v[j] for j in range(3)) for i in range(3))


@lru_cache(maxsize=1)
def extension(hestia_sim_root: str):
    """``{'file', 'pos', 'quat_wxyz', 'R', 'boxes', 'tip_z', 'grip_y', 'tcp_z', 'open_gap'}`` for the extension in the
    finger frame [m]. ``boxes``: ``name: (centre, half extents)`` in the finger frame (axis-aligned there, because the
    part is turned by multiples of 90 deg)."""
    cfg = _franka_cfg(Path(hestia_sim_root))
    ext = cfg.FINGER_EXTENSION
    if "gripper02" not in ext["file"]:
        raise RuntimeError(f"finger_extension.py describes gripper02, but franka_cfg.FINGER_EXTENSION is {ext['file']}")
    pos, quat = tuple(ext["pos"]), tuple(ext["quat"])
    R = _quat_to_matrix(*quat)
    # franka_cfg's own description of the turn: part -x = finger +z, part +y = finger +x, part +z = finger -y
    for part_axis, finger_axis in (((-1, 0, 0), (0, 0, 1)), ((0, 1, 0), (1, 0, 0)), ((0, 0, 1), (0, -1, 0))):
        got = _apply(R, part_axis)
        if any(abs(a - b) > 1e-9 for a, b in zip(got, finger_axis)):
            raise RuntimeError(f"FINGER_EXTENSION quat does not match its comment: part {part_axis} -> {got}")
    boxes = {}
    for name, ranges in PART_BOXES_MM.items():
        lo = [r[0] * 1e-3 for r in ranges]
        hi = [r[1] * 1e-3 for r in ranges]
        corners = [_apply(R, (x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        flo = [min(c[i] for c in corners) + pos[i] for i in range(3)]
        fhi = [max(c[i] for c in corners) + pos[i] for i in range(3)]
        boxes[name] = (
            tuple(0.5 * (a + b) for a, b in zip(flo, fhi)),
            tuple(0.5 * (b - a) for a, b in zip(flo, fhi)),
        )
    tip_z = pos[2] + _apply(R, (PART_TIP_X_MM * 1e-3, 0.0, 0.0))[2]
    grip_y = pos[1] + _apply(R, (0.0, 0.0, PART_GRIP_FACE_Z_MM * 1e-3))[1]
    return dict(
        file=ext["file"],
        pos=pos,
        quat_wxyz=quat,
        R=R,
        boxes=boxes,
        tip_z=tip_z,
        grip_y=grip_y,
        tcp_z=FINGER_FRAME_IN_HAND_Z + tip_z - TCP_ABOVE_TIP,
        open_gap=lambda finger_q: 2.0 * (finger_q + grip_y),
    )


def finger_q_for_width(width: float, hestia_sim_root: str) -> float:
    """Finger joint position [m] at which the two tip pads are ``width`` apart."""
    return 0.5 * width - extension(hestia_sim_root)["grip_y"]


def box_pose_in_finger(name: str, hestia_sim_root: str):
    """(centre, half extents) of one collider box in the finger frame [m]."""
    return extension(hestia_sim_root)["boxes"][name]


__all__ = [
    "FINGER_FRAME_IN_HAND_Z",
    "PART_BOXES_MM",
    "TCP_ABOVE_TIP",
    "box_pose_in_finger",
    "extension",
    "finger_q_for_width",
]

_ = math  # kept for callers doing angle maths alongside
