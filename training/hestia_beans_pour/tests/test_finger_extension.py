"""The gripper02 finger extension (kitchen_pour/finger_extension.py): pure geometry, no simulator."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent / "src" / "hestia_beans_pour" / "tasks" / "kitchen_pour" / "finger_extension.py"
ROOT = os.environ.get("HESTIA_SIM_ROOT", str(HERE.parents[2]))


@pytest.fixture(scope="module")
def fe():
    spec = importlib.util.spec_from_file_location("kitchen_pour_finger_extension", MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_tip_and_tcp(fe):
    e = fe.extension(ROOT)
    # franka_cfg: mounting point at finger z 0.0124, part tip 109.2 mm along -x (= finger +z)
    assert e["tip_z"] == pytest.approx(0.0124 + 0.1092)
    assert fe.FINGER_FRAME_IN_HAND_Z + e["tip_z"] == pytest.approx(0.180, abs=1e-4)
    assert e["tcp_z"] == pytest.approx(0.175, abs=1e-4)


def test_opening_matches_franka_cfg_note(fe):
    e = fe.extension(ROOT)
    # franka_cfg: "between the two blue tips, fully open, is then 73 mm in the sim"
    assert e["grip_y"] == pytest.approx(0.0263 - 0.030)
    assert e["open_gap"](0.04) == pytest.approx(0.0726, abs=1e-4)
    assert fe.finger_q_for_width(0.02175, ROOT) == pytest.approx(0.0146, abs=1e-4)


def test_boxes(fe):
    boxes = fe.extension(ROOT)["boxes"]
    assert set(boxes) == {"tab", "bridge", "bar", "tip_pad", "root_pad"}
    for centre, half in boxes.values():
        assert half[0] == pytest.approx(0.015)  # 30 mm wide part, across the finger (finger x)
        assert all(h > 0 for h in half)
    # the tip pad reaches the tip and its inner face is the gripping face
    (c, h) = boxes["tip_pad"]
    assert c[2] + h[2] == pytest.approx(0.1216, abs=1e-6)
    assert c[1] - h[1] == pytest.approx(0.0263 - 0.030, abs=1e-6)
    # the recess: the bar stays behind the gripping face
    (c, h) = boxes["bar"]
    assert c[1] - h[1] > 0.0263 - 0.030 + 0.005
