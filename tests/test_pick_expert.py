"""The pick expert's kinematics reach the pick scene and square the jaws to the cube."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "pick_expert", _ROOT / "ros2_ws/src/carma_sim/scripts/pick_expert.py"
)
assert _SPEC is not None and _SPEC.loader is not None
pe = importlib.util.module_from_spec(_SPEC)
sys.modules["pick_expert"] = pe
_SPEC.loader.exec_module(pe)

_ARM = pe.ArmModel(_ROOT / "ros2_ws/src/carma_sim/models/so101_follower/model.sdf")
# Arm base in the world when the robot stops CUBE_AHEAD_X short of a cube at the
# pick table's centre.
_ORIGIN = np.array([pe.PICK_TABLE_XY[0] - pe.CUBE_AHEAD_X, 0.0, 0.2]) + pe.ARM_MOUNT_XYZ
_FWD = np.array([1.0, 0.0, 0.0])


def test_forward_kinematics_of_home_is_in_front_of_the_arm() -> None:
    tool = _ARM.forward(pe.HOME)[:3, 3]
    assert 0.1 < tool[0] < 0.35 and abs(tool[1]) < 0.02


def test_grasp_reaches_the_cube_pointing_down_with_square_jaws() -> None:
    for dx, dy, yaw in [(0.0, 0.0, 0.0), (0.02, -0.04, 0.6), (-0.02, 0.04, -0.7)]:
        cube = np.array([pe.PICK_TABLE_XY[0] + dx, pe.PICK_TABLE_XY[1] + dy, 0.195])
        q = _ARM.grasp(pe.HOME.copy(), cube - _ORIGIN, _FWD, yaw)
        assert q is not None, (dx, dy)
        m = _ARM.forward(q)
        assert np.linalg.norm(m[:3, 3] + _ORIGIN - cube) < 2e-3
        assert m[2, 2] < -0.75  # approach within ~40 degrees of straight down
        jaw_yaw = math.atan2(m[1, 0], m[0, 0])
        err = (jaw_yaw - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        assert abs(err) < 0.02
        lo = np.array([lim[0] for lim in _ARM.limits])
        hi = np.array([lim[1] for lim in _ARM.limits])
        assert np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9)


def test_the_bin_drop_point_is_reachable() -> None:
    drop = np.array([pe.BIN_XY[0] - 0.02, pe.BIN_XY[1], pe.BIN_DROP_Z])
    assert _ARM.grasp(pe.HOME.copy(), drop - _ORIGIN, _FWD, None) is not None
