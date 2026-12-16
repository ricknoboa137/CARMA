"""Forward and inverse kinematics of the SO-101 follower arm.

The chain is the official URDF's, ``TheRobotStudio/SO-ARM100/Simulation/SO101/
so101_new_calib.urdf`` (Apache-2.0): every joint origin, axis and limit below is
copied from it verbatim, the same numbers the Gazebo model is pinned to by
``tests/test_arm_kinematics.py``.

Joint angles are the built follower's, in radians: LeRobot's calibrated zero
(the middle of each joint's range), which is also the Gazebo model's convention
and what ``ros2_ws/src/carma_sim/scripts/arm_units.py`` converts LeRobot's
units to. They equal the URDF's on every joint but one: at the follower's
wrist-roll zero the jaws open horizontally, while the URDF's open vertically, so
the gripper is turned :data:`WRIST_ROLL_OFFSET_RAD` about the wrist-roll axis
(follower angle ``q`` is URDF angle ``q + pi/2``). :func:`from_urdf` and
:func:`to_urdf` convert.

Frames
    base        the arm's ``base_link``: origin on the mounting face of the base,
                z up, x forward (at zero joint angles the arm points along +x).
    grasp       the URDF's ``gripper_frame_link``, between the jaw tips. Its z axis
                points out along the jaws; its x axis runs across them, the
                direction the jaws open in. Moving the jaw does not move it.

Inverse kinematics is solved for the grasp the NTUST collaboration uses: the
gripper facing straight down (grasp z along -z of the base) at a commanded
position. Their arm cannot choose the jaws' direction, which turns with its
base; ours can, through ``wrist_roll``, so the yaw of the jaws is either given
or, by default, follows the base the same way, with the jaws across the line
from the base to the target.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from carma.types import KinematicsError

FloatArray = npt.NDArray[np.float64]
#: Anything indexable as numbers: a list, a tuple or a numpy array.
Vector = Sequence[float] | FloatArray

#: The five arm joints, base to wrist; the sixth, ``gripper``, only opens the jaws.
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")

# joint -> (origin xyz in the parent link, origin rpy, lower, upper), from the URDF.
_URDF: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float, float]] = {
    "shoulder_pan": (
        (0.0388353, -8.97657e-09, 0.0624),
        (3.14159, 4.18253e-17, -3.14159),
        -1.91986,
        1.91986,
    ),
    "shoulder_lift": (
        (-0.0303992, -0.0182778, -0.0542),
        (-1.5708, -1.5708, 0.0),
        -1.74533,
        1.74533,
    ),
    "elbow_flex": (
        (-0.11257, -0.028, 1.73763e-16),
        (-3.63608e-16, 8.74301e-16, 1.5708),
        -1.69,
        1.69,
    ),
    "wrist_flex": (
        (-0.1349, 0.0052, 3.62355e-17),
        (4.02456e-15, 8.67362e-16, -1.5708),
        -1.65806,
        1.65806,
    ),
    "wrist_roll": (
        (5.55112e-17, -0.0611, 0.0181),
        (1.5708, 0.0486795, 3.14159),
        -2.74385,
        2.84121,
    ),
}
#: The gripper joint's range: -0.174533 rad is closed, 1.74533 rad fully open.
GRIPPER_LIMITS_RAD = (-0.174533, 1.74533)
# The URDF's gripper_frame_joint: grasp frame in gripper_link.
_GRASP_IN_GRIPPER = ((-0.0079, -0.000218121, -0.0981274), (0.0, 3.14159, 0.0))

#: (lower, upper) in radians for each arm joint, in ``ARM_JOINTS`` order.
LIMITS_RAD: FloatArray = np.array([_URDF[j][2:] for j in ARM_JOINTS], dtype=np.float64)


def rotation(roll: float, pitch: float, yaw: float) -> FloatArray:
    """URDF/SDF fixed-axis roll, pitch, yaw: ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    out: FloatArray = rz @ ry @ rx
    return out


def transform(xyz: Vector, rpy: Vector) -> FloatArray:
    """A 4x4 homogeneous transform from a translation (m) and roll, pitch, yaw (rad)."""
    out = np.eye(4)
    out[:3, :3] = rotation(*rpy)
    out[:3, 3] = xyz
    return out


def _about_z(angle_rad: float) -> FloatArray:
    out = np.eye(4)
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    out[:2, :2] = [[c, -s], [s, c]]
    return out


#: The follower's wrist roll minus the URDF's for the same pose: the jaws open
#: horizontally at the follower's calibrated zero (docs/arm.md).
WRIST_ROLL_OFFSET_RAD = float(np.pi / 2)

_ORIGINS = [transform(*_URDF[j][:2]) for j in ARM_JOINTS]
# Turning about the roll axis commutes with the roll itself, so turning the child
# frame once gives URDF(q + offset) at follower angle q.
_ORIGINS[4] = _ORIGINS[4] @ _about_z(WRIST_ROLL_OFFSET_RAD)


def from_urdf(q_urdf: Vector) -> FloatArray:
    """URDF joint angles (5,) to the follower's convention used by this module."""
    out = np.array(q_urdf, dtype=np.float64)
    out[4] -= WRIST_ROLL_OFFSET_RAD
    return out


def to_urdf(q: Vector) -> FloatArray:
    """The follower's joint angles (5,) to the URDF's, e.g. for a URDF-based tool."""
    out = np.array(q, dtype=np.float64)
    out[4] += WRIST_ROLL_OFFSET_RAD
    return out


_GRASP = transform(*_GRASP_IN_GRIPPER)


def _check_joints(q: Vector) -> FloatArray:
    joints = np.asarray(q, dtype=np.float64)
    if joints.shape != (len(ARM_JOINTS),):
        msg = f"expected {len(ARM_JOINTS)} arm joint angles {ARM_JOINTS}, got shape {joints.shape}"
        raise KinematicsError(msg)
    return joints


def link_frames(q: Vector) -> list[FloatArray]:
    """Each arm joint's child-link frame, then the grasp frame, in the base frame (4x4 each).

    Args:
        q: The five arm joint angles, radians, in ``ARM_JOINTS`` order.
    """
    joints = _check_joints(q)
    frames = []
    pose = np.eye(4)
    for origin, angle in zip(_ORIGINS, joints, strict=True):
        pose = pose @ origin @ _about_z(float(angle))
        frames.append(pose)
    frames.append(pose @ _GRASP)
    return frames


def forward(q: Vector) -> FloatArray:
    """The grasp frame in the base frame, as a 4x4 transform; translation in metres.

    Args:
        q: The five arm joint angles, radians, in ``ARM_JOINTS`` order.
    """
    return link_frames(q)[-1]


def grasp_yaw(grasp: FloatArray) -> float:
    """Direction the jaws open in (the grasp x axis), as a yaw in the base frame, radians."""
    return float(np.arctan2(grasp[1, 0], grasp[0, 0]))


def tilt_from_down(grasp: FloatArray) -> float:
    """Angle between the jaws' pointing direction and straight down, radians."""
    return float(np.arccos(np.clip(-grasp[2, 2], -1.0, 1.0)))


def within_limits(q: Vector) -> bool:
    """Whether every arm joint angle lies inside the URDF's limits."""
    joints = _check_joints(q)
    return bool(np.all(joints >= LIMITS_RAD[:, 0]) and np.all(joints <= LIMITS_RAD[:, 1]))


@dataclass(frozen=True)
class DownGrasp:
    """An inverse-kinematics solution for a gripper-down grasp.

    Attributes:
        joints_rad: The five arm joint angles, ``ARM_JOINTS`` order, inside the limits.
        position_m: The grasp position the joints reach, base frame.
        position_error_m: Distance from the requested position.
        tilt_rad: Angle between the jaws and straight down.
        yaw_rad: Direction the jaws open in, base frame.
        yaw_error_rad: From the requested yaw, folded to [0, pi/2] (the jaws open both ways).
    """

    joints_rad: tuple[float, ...]
    position_m: tuple[float, float, float]
    position_error_m: float
    tilt_rad: float
    yaw_rad: float
    yaw_error_rad: float


def default_yaw(target_m: Vector) -> float:
    """The jaws' yaw when none is given: across the line from the base to the target.

    That is the NTUST arm's only option ("the gripper turns with the base"); using it
    by default keeps the two arms' grasps alike.
    """
    x, y = float(target_m[0]), float(target_m[1])
    return float(np.arctan2(y, x) + np.pi / 2.0)


def _yaw_residual(actual: float, wanted: float) -> float:
    """Signed yaw error in (-pi/2, pi/2], radians.

    Jaws that open along +x or -x grasp alike, so yaws are compared modulo pi: the
    difference is wrapped, not folded through sin(2d), which would also vanish at
    90 degrees and accept jaws turned across the wanted direction.
    """
    difference = actual - wanted
    return float(-((-difference + np.pi / 2.0) % np.pi - np.pi / 2.0))


def _residual(q: FloatArray, target: FloatArray, yaw: float) -> FloatArray:
    grasp = forward(q)
    pointing = grasp[:3, 2]
    return np.concatenate(
        [
            grasp[:3, 3] - target,
            # Pointing straight down: the jaws' z axis has no horizontal part. 0.05 m
            # per radian weighs a degree of tilt like a millimetre of position.
            0.05 * pointing[:2],
            [0.05 * _yaw_residual(grasp_yaw(grasp), yaw)],
        ]
    )


def _solve_from(seed: FloatArray, target: FloatArray, yaw: float) -> FloatArray:
    """Bounded Levenberg-Marquardt from one seed; deterministic."""
    q = np.clip(seed, LIMITS_RAD[:, 0], LIMITS_RAD[:, 1])
    damping = 1e-3
    residual = _residual(q, target, yaw)
    cost = float(residual @ residual)
    for _ in range(200):
        jacobian = np.empty((residual.size, q.size))
        for i in range(q.size):
            step = np.zeros_like(q)
            step[i] = 1e-6
            jacobian[:, i] = (_residual(q + step, target, yaw) - residual) / 1e-6
        normal = jacobian.T @ jacobian
        delta = np.linalg.solve(
            normal + damping * np.diag(np.diag(normal) + 1e-9), -jacobian.T @ residual
        )
        candidate = np.clip(q + delta, LIMITS_RAD[:, 0], LIMITS_RAD[:, 1])
        new_residual = _residual(candidate, target, yaw)
        new_cost = float(new_residual @ new_residual)
        if new_cost < cost:
            q, residual, cost = candidate, new_residual, new_cost
            damping = max(damping / 3.0, 1e-9)
            if cost < 1e-16 or float(np.abs(delta).max()) < 1e-10:
                break
        else:
            damping *= 4.0
            if damping > 1e8:
                break
    return q


# Starting guesses for (shoulder_lift, elbow_flex): the arm folded several ways.
_SEEDS = ((0.0, 0.0), (-0.6, 0.6), (0.6, -0.6), (-1.0, 1.3), (1.0, -1.3), (0.3, 0.9), (-0.3, -0.9))


def solve_down(
    target_m: Vector,
    yaw_rad: float | None = None,
    seed_rad: Vector | None = None,
    *,
    position_tolerance_m: float = 5e-4,
    tilt_tolerance_rad: float = np.radians(0.5),
    yaw_tolerance_rad: float = np.radians(1.0),
) -> DownGrasp:
    """Joint angles that put the grasp frame at ``target_m`` with the gripper facing down.

    Args:
        target_m: Grasp position in the base frame, metres.
        yaw_rad: Direction the jaws should open in, base frame; ``None`` for
            :func:`default_yaw`.
        seed_rad: A current or previous joint vector; among solutions that reach the
            target, the one closest to it is returned, which keeps motions smooth.
        position_tolerance_m: Largest accepted position error.
        tilt_tolerance_rad: Largest accepted angle from straight down.
        yaw_tolerance_rad: Largest accepted jaw-yaw error.

    Raises:
        KinematicsError: When no joint vector inside the limits meets the tolerances:
            the target is out of reach for a gripper-down grasp.
    """
    target = np.asarray(target_m, dtype=np.float64)
    if target.shape != (3,):
        msg = f"target must be (x, y, z) in metres, got shape {target.shape}"
        raise KinematicsError(msg)
    yaw = default_yaw(target) if yaw_rad is None else float(yaw_rad)
    pan = float(np.arctan2(target[1], target[0] - _URDF["shoulder_pan"][0][0]))
    seeds = [
        np.array([pan, lift, elbow, np.pi / 2.0 - lift - elbow, 0.0]) for lift, elbow in _SEEDS
    ]
    if seed_rad is not None:
        seeds.insert(0, _check_joints(seed_rad))
    reference = seeds[0]

    best: DownGrasp | None = None
    best_key = (np.inf, np.inf)
    for seed in seeds:
        q = _solve_from(seed, target, yaw)
        grasp = forward(q)
        error = float(np.linalg.norm(grasp[:3, 3] - target))
        tilt = tilt_from_down(grasp)
        reached_yaw = grasp_yaw(grasp)
        yaw_error = abs(_yaw_residual(reached_yaw, yaw))
        ok = error <= position_tolerance_m and tilt <= tilt_tolerance_rad
        ok = ok and yaw_error <= yaw_tolerance_rad
        key = (0.0 if ok else 1.0, float(np.linalg.norm(q - reference)) if ok else error + tilt)
        if key < best_key:
            best_key = key
            best = DownGrasp(
                joints_rad=tuple(float(v) for v in q),
                position_m=(float(grasp[0, 3]), float(grasp[1, 3]), float(grasp[2, 3])),
                position_error_m=error,
                tilt_rad=tilt,
                yaw_rad=reached_yaw,
                yaw_error_rad=yaw_error,
            )
        if ok and seed_rad is not None and seed is seeds[0]:
            # Continuing from the previous solution: it converged, and nothing can be
            # nearer to the seed than what the seed itself converges to. One solve,
            # which is what a per-step gripper-position controller needs.
            break
    assert best is not None
    if best_key[0] != 0.0:
        msg = (
            f"{tuple(round(float(v), 4) for v in target)} m is out of reach facing down "
            f"(closest: {best.position_error_m * 1000:.1f} mm away, "
            f"tilted {np.degrees(best.tilt_rad):.1f} deg)"
        )
        raise KinematicsError(msg)
    return best


def reachable_down(target_m: Vector, yaw_rad: float | None = None) -> bool:
    """Whether :func:`solve_down` finds a solution for ``target_m``."""
    try:
        solve_down(target_m, yaw_rad)
    except KinematicsError:
        return False
    return True
