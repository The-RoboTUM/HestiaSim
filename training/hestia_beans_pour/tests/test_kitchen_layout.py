# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitchen pour geometry (pure Python: runs without Isaac Sim, loads layout.py by path)."""

import importlib.util
import math
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

LAYOUT_PY = Path(__file__).resolve().parents[1] / "src" / "hestia_beans_pour" / "tasks" / "kitchen_pour" / "layout.py"


@pytest.fixture(scope="module")
def layout():
    spec = importlib.util.spec_from_file_location("kitchen_pour_layout", LAYOUT_PY)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_poses_match_the_u_scene(layout):
    k = layout.kitchen_layout()
    # values of scenes/u_table_layout/README.md (layout v3 = v2's tables, side tables 345 mm along the bottom table's
    # ends; board, mixer and container from the mixer station's module files)
    assert layout.U_LAYOUT_FILE.name == "u_layout_v3.py"
    assert k.robot_pos == pytest.approx((1.131, 0.304, 0.69), abs=1e-3)
    assert k.robot_yaw_deg == pytest.approx(135.0)
    # u_layout_v3.ROBOT_SCENE_POSE: sim draft, the pregrasp pose of the horizontal handle grasp (not a real-robot pose)
    assert k.robot_home == pytest.approx((-0.106, 0.6, -0.158, -2.761, -2.589, 1.436, 0.974))
    assert k.table_top == pytest.approx(0.68)  # the robot's (left) table is v1
    assert k.support_top == pytest.approx(0.68 + 0.019)
    assert k.board_pos == pytest.approx((1.3415, 1.035, 0.68), abs=1e-4)
    assert k.board_yaw_deg == pytest.approx(90.0)
    # the station's mixer (module/mixer_station, 97 mm further back than v2's MIXER_ON since commit 4bfe783)
    assert k.mixer_pos[:2] == pytest.approx((1.417, 1.035), abs=1e-4)
    assert k.mixer_pos[2] == pytest.approx(0.699 + 0.233)
    assert k.mixer_yaw_deg % 360.0 == pytest.approx(180.0)


def test_container_on_the_board(layout):
    k = layout.kitchen_layout()
    # module/mixer_station/mixer_station.state.yaml (container02, corner (0.205, 0.0237), yaw 0): x 1.0337, y 1.0175,
    # sides parallel to the board's edges, handle towards the robot
    assert k.cup_pos == pytest.approx((1.0337, 1.0175, 0.699), abs=1e-4)
    assert k.cup_yaw_deg == pytest.approx(-90.0)
    assert (k.cup_yaw_deg - k.board_yaw_deg) % 90.0 == pytest.approx(0.0)
    axis = math.degrees(math.atan2(k.robot_pos[1] - k.cup_pos[1], k.robot_pos[0] - k.cup_pos[0]))
    assert abs(k.cup_yaw_deg - axis) < 45.0
    fp = layout.container_footprint_world()
    # the whole footprint on the board (board frame: x along the 575 mm side, y along the 763 mm side)
    for corners in fp.values():
        for x, y in corners:
            bx, by = layout._in_board_frame(k, x, y)
            assert abs(bx) < 0.575 / 2 and abs(by) < 0.763 / 2
    # and clear of the mixer's base plate (mixer frame x up to 0.161)
    for corners in fp.values():
        for x, _ in corners:
            assert k.mixer_pos[0] - x > 0.161
    report = layout.placement_report()
    for text in (
        "7.4 cm from the board's edge at the table front",
        "0.606 m from the robot's joint-1 axis",
        "closest corner -> board front edge: 2.4 cm",
    ):
        assert text in report, report


def test_container_geometry_matches_the_stl(layout):
    """Numbers measured from components/container02/container02_v2.stl (235 x 100 x 80 mm incl. handle, origin at the
    centre of the body's bottom face; 3 mm walls, 4 mm floor)."""
    boxes = {name: (centre, half) for name, centre, half in layout.container_collider_boxes()}
    lo = [min(c[i] - h[i] for c, h in boxes.values()) for i in range(3)]
    hi = [max(c[i] + h[i] for c, h in boxes.values()) for i in range(3)]
    assert lo == pytest.approx([-0.100, -0.050, 0.0])
    assert hi == pytest.approx([0.135, 0.050, 0.080])
    clo, chi = layout.CONTAINER_CAVITY_LO, layout.CONTAINER_CAVITY_HI
    cavity_centre_x, handle_width = layout.CONTAINER_CAVITY_CENTRE_X, layout.HANDLE_WIDTH
    assert clo == pytest.approx((-0.097, -0.047, 0.004))
    assert chi == pytest.approx((0.097, 0.047, 0.080))
    assert cavity_centre_x == pytest.approx(0.0)
    # no collider reaches into the cavity
    for name, (c, h) in boxes.items():
        overlap = all(c[i] - h[i] < chi[i] - 1e-9 and c[i] + h[i] > clo[i] + 1e-9 for i in range(3))
        assert not overlap, f"{name} reaches into the cavity"
    # the grasp point lies in the handle's middle piece (under the tip pads of the horizontal grasp), the handle is
    # narrower than the open gripper (74 mm with the printed fingers)
    (lc, lh) = boxes["handle_mid"]
    assert all(abs(layout.HANDLE_GRASP_POINT[i] - lc[i]) <= lh[i] for i in range(3))
    assert handle_width == pytest.approx(0.0156) and handle_width < 0.074
    # upright, the rim points average to the centre of the opening
    rim = layout.container_rim_points()
    centre = [sum(p[i] for p in rim) / len(rim) for i in range(3)]
    assert centre == pytest.approx([0.0, 0.0, 0.080])


def test_container_usd(layout, tmp_path):
    path = Path(layout.write_container_usda(tmp_path, mass=0.3))
    text = path.read_text()
    assert 'defaultPrim = "Container"' in text
    assert '"PhysicsRigidBodyAPI", "PhysicsMassAPI"' in text and "physics:mass = 0.300000" in text
    assert text.count('def Cube "') == len(layout.container_collider_boxes()) == 8
    assert layout.write_container_usda(tmp_path, mass=0.3) == str(path)
    assert layout.write_container_usda(tmp_path, mass=0.4) != str(path)


def test_quaternions_are_xyzw(layout):
    assert layout.quat_xyzw_from_yaw(0.0) == pytest.approx((0.0, 0.0, 0.0, 1.0))
    assert layout.quat_xyzw_from_yaw(180.0) == pytest.approx((0.0, 0.0, 1.0, 0.0), abs=1e-12)


def test_chute_hole_is_open(layout):
    """No collider box may cover the chute's floor opening (else the beans could never enter the mixer)."""
    x0, x1 = layout.CHUTE_HOLE_X
    hy = layout.CHUTE_HOLE_HALF_Y
    probes = [(x, y, -0.005) for x in (x0 + 0.004, 0.5 * (x0 + x1), x1 - 0.004) for y in (-hy + 0.004, 0.0, hy - 0.004)]
    for name, centre, half, pitch in layout.MIXER_COLLIDER_BOXES:
        c, s = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
        for px, py, pz in probes:
            dx, dy, dz = px - centre[0], py - centre[1], pz - centre[2]
            # into the box frame (inverse rotation about y)
            lx, lz = c * dx - s * dz, s * dx + c * dz
            inside = abs(lx) <= half[0] and abs(dy) <= half[1] and abs(lz) <= half[2]
            assert not inside, f"collider {name} blocks the chute hole at {(px, py, pz)}"


def test_pour_target_above_the_chute(layout):
    k = layout.kitchen_layout()
    target = k.pour_target
    hole = k.mixer_point((0.5 * sum(layout.CHUTE_HOLE_X), 0.0, 0.0))
    assert math.hypot(target[0] - hole[0], target[1] - hole[1]) < 0.01
    assert target[2] - hole[2] == pytest.approx(layout.CHUTE_TOP_CENTRE[2] + layout.POUR_TARGET_ABOVE_CHUTE)


def test_statics_usd(layout, tmp_path):
    path = Path(layout.write_kitchen_statics_usda(tmp_path))
    text = path.read_text()
    # 13 boxes per table (v2 / v3: wooden board instead of the back sheet; v3's mast has none) + the wooden board on the
    # left table
    assert text.count('def Cube "') == 3 * 13 + 1
    assert 'def Cube "WoodenBoard"' in text
    assert 'def Cylinder "PandaAdapter"' in text
    # layout v3 (as v2): only the bottom table has a wooden board (top at 695 mm) and no back sheet
    assert 'def Cube "TableBottom_board"' in text and 'def Cube "TableBottom_back_sheet"' not in text
    assert 'def Cube "TableLeft_board"' not in text and 'def Cube "TableLeft_back_sheet"' in text
    board = text.split('def Cube "TableBottom_board"')[1].split("}")[0]
    assert "xformOp:translate = (0.000000, 0.000000, 0.687500)" in board
    assert "xformOp:scale = (1.800000, 0.960000, 0.015000)" in board
    # writing again reuses the same content-addressed file
    assert layout.write_kitchen_statics_usda(tmp_path) == str(path)


@pytest.fixture(scope="module")
def visual_meshes(layout):
    """visual_meshes.py imports ``.layout``: load both as a small package (no Isaac Sim needed, only pxr + trimesh)."""
    pytest.importorskip("pxr")
    pytest.importorskip("trimesh")
    import types

    package = types.ModuleType("kitchen_pour_pkg")
    package.__path__ = [str(LAYOUT_PY.parent)]
    sys.modules["kitchen_pour_pkg"] = package
    sys.modules["kitchen_pour_pkg.layout"] = layout
    spec = importlib.util.spec_from_file_location(
        "kitchen_pour_pkg.visual_meshes", LAYOUT_PY.parent / "visual_meshes.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_visual_meshes_are_the_repo_stls_without_collision(layout, visual_meshes, tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    paths = visual_meshes.visual_mesh_paths(tmp_path)
    assert set(paths) == {"table_v1", "table_v3", "board", "adapter", "container"}
    # the board STL (575 x 763 x 19 mm) comes out 1:1 in metres, origin at its bottom centre
    board = Usd.Stage.Open(paths["board"])
    extent = UsdGeom.Mesh(board.GetPrimAtPath("/Visual/mesh")).GetExtentAttr().Get()
    assert list(extent[0]) == pytest.approx([-0.2875, -0.3815, 0.0], abs=1e-6)
    assert list(extent[1]) == pytest.approx([0.2875, 0.3815, 0.019], abs=1e-6)

    for path in (
        layout.write_kitchen_statics_usda(tmp_path, visuals=paths),
        layout.write_container_usda(tmp_path, visual=paths["container"]),
    ):
        stage = Usd.Stage.Open(path)
        prims = list(stage.Traverse(Usd.TraverseInstanceProxies()))
        meshes = [p for p in prims if p.IsA(UsdGeom.Mesh)]
        colliders = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
        assert meshes and colliders
        assert not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in meshes), "visual meshes must not collide"
        assert all(UsdGeom.Imageable(p).ComputeVisibility() == UsdGeom.Tokens.invisible for p in colliders)
    # without visuals the collider boxes are visible and there is no mesh
    plain = Usd.Stage.Open(layout.write_kitchen_statics_usda(tmp_path))
    assert not any(p.IsA(UsdGeom.Mesh) for p in plain.Traverse())


def test_real_setup_report(layout):
    report = layout.real_setup_report()
    for text in (
        "adapter plate edge: 0 from the near end, 50 from the front edge",  # = scenes/u_table_layout/README.md
        "joint-1 axis: 169 from the near end, 231 from the front edge",
        "turned 45 deg from 'along the table, away from the near end'",
        "front edge 60 from the table's front edge, back edge 17 from the top's back edge",
        "front edge 356 from the table's front edge = 296 from the board's front edge",
        "front wall 84 from the table's front edge = 24 from the board's front edge",
        "back wall 172 in front of the mixer's base plate",
        "container +-5 mm / +-3 deg",
    ):
        assert text in report, report
