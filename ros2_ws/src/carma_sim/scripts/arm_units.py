#!/usr/bin/env python3
"""Convert between the real follower's LeRobot units and the simulated arm's radians.

The real arm runs LeRobot's range normalisation (``use_degrees=false``):

- body joints are in -100..100 across each joint's calibrated range;
- the gripper is in 0..100;
- ``drive_mode`` 1 flips the sign. The follower's wrist flex is mounted mirrored,
  so it has drive_mode 1.

Recorded datasets and the policies trained on them use these units.

The simulated arm uses the radians of ``so101_new_calib.urdf``. LeRobot itself
links the two in ``lerobot/model/kinematics.py`` (LeRobot 0.6.1): it feeds the
degrees-mode reading ``(raw - mid) * 360 / 4095`` straight into that URDF as the
joint angle, where ``mid`` is the centre of the calibrated range. This module
uses the same convention. A range-mode value ``v`` is ``raw - mid = v / 200 *
(max - min)`` once its drive mode is undone, so for a body joint

    angle_rad = v / 200 * (max - min) * 2 * pi / 4095

and for the gripper ``(v / 100 - 1/2) * (max - min) * 2 * pi / 4095``. The
drive-mode flip is already in the range-mode value, which is what makes the
mirrored wrist turn the URDF's way.

The map is linear and exact within the calibrated range. Beyond the range,
LeRobot clamps a command, so ``to_real`` clamps too. The calibration comes
from ``configs/arm/carma_follower_calibration.json``, a copy of LeRobot's file
for this follower. Copy it again after a recalibration.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
_RESOLUTION = 4096  # STS3215, LeRobot's model_resolution_table
_RAD_PER_TICK = 2 * math.pi / (_RESOLUTION - 1)


@dataclass(frozen=True)
class ArmUnits:
    """Per-joint calibrated ranges (raw encoder ticks), in ``JOINTS`` order."""

    range_min: np.ndarray
    range_max: np.ndarray

    @classmethod
    def from_calibration(cls, path: Path) -> ArmUnits:
        """Read a LeRobot follower calibration JSON."""
        cal = json.loads(path.read_text())
        return cls(
            np.array([cal[j]["range_min"] for j in JOINTS], float),
            np.array([cal[j]["range_max"] for j in JOINTS], float),
        )

    @property
    def _half_span_rad(self) -> np.ndarray:
        return (self.range_max - self.range_min) / 2 * _RAD_PER_TICK

    def to_sim(self, real: np.ndarray) -> np.ndarray:
        """LeRobot range units (6,) -> URDF radians (6,)."""
        real = np.asarray(real, float)
        out = real / 100 * self._half_span_rad
        out[5] = (real[5] / 50 - 1) * self._half_span_rad[5]
        return out

    def to_real(self, sim: np.ndarray) -> np.ndarray:
        """URDF radians (6,) -> LeRobot range units (6,), clamped as LeRobot clamps."""
        sim = np.asarray(sim, float)
        out = sim / self._half_span_rad * 100
        out[5] = (sim[5] / self._half_span_rad[5] + 1) * 50
        out[:5] = np.clip(out[:5], -100, 100)
        out[5] = np.clip(out[5], 0, 100)
        return out
