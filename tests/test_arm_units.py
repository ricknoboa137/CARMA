"""The real follower's LeRobot units map onto the simulated arm's radians exactly.

The reference convention is LeRobot's own (``lerobot/model/kinematics.py``): the
degrees-mode reading is the ``so101_new_calib.urdf`` joint angle. The map was
also checked against LeRobot 0.6.1's normalisers directly, which this offline
suite cannot import: 5000 random encoder readings agreed within 1e-15 rad.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_CAL = _ROOT / "configs/arm/carma_follower_calibration.json"


def _load(name: str) -> object:
    spec = importlib.util.spec_from_file_location(
        name, _ROOT / f"ros2_ws/src/carma_sim/scripts/{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


au = _load("arm_units")
_UNITS = au.ArmUnits.from_calibration(_CAL)  # type: ignore[attr-defined]


def test_hand_computed_values() -> None:
    # shoulder_pan range 1018..2945: +100 is half of 1927 ticks at 2 pi / 4095 per tick.
    real = np.array([100.0, 0.0, -50.0, 0.0, 0.0, 50.0])
    sim = _UNITS.to_sim(real)
    assert math.isclose(sim[0], 963.5 * 2 * math.pi / 4095, rel_tol=1e-12)
    assert sim[1] == 0.0 and sim[3] == 0.0 and sim[5] == 0.0
    # elbow 938..2863: -50 is a quarter of 1925 ticks the negative way.
    assert math.isclose(sim[2], -481.25 * 2 * math.pi / 4095, rel_tol=1e-12)
    # gripper 1939..2893, 0..100: the ends are half of 954 ticks either side of zero.
    assert math.isclose(_UNITS.to_sim(np.array([0, 0, 0, 0, 0, 0.0]))[5], -477 * 2 * math.pi / 4095)


def test_round_trip_and_clamp() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        real = np.concatenate([rng.uniform(-100, 100, 5), rng.uniform(0, 100, 1)])
        assert np.allclose(_UNITS.to_real(_UNITS.to_sim(real)), real, atol=1e-9)
    far = _UNITS.to_real(np.array([3.0, -3.0, 3.0, -3.0, 0.0, 3.0]))
    assert list(far) == [100.0, -100.0, 100.0, -100.0, 0.0, 100.0]


def test_the_pick_experts_home_is_inside_the_real_range() -> None:
    pe = _load("pick_expert")
    home = np.append(pe.HOME, 0.0)  # type: ignore[attr-defined]
    real = _UNITS.to_real(home)
    assert np.all(np.abs(real[:5]) < 100), real
