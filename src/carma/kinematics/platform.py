"""Kinematics of the CARMA platform: where the arm sits, and how the vehicle moves.

Frames
    world       a fixed frame on the ground (map or odometry), z up.
    chassis     the vehicle: origin on the ground directly under the centre of the
                rear axle, x forward, z up. A vehicle pose ``(x, y, heading)`` places
                it in the world.
    arm base    the SO-101's ``base_link`` (see :mod:`carma.kinematics.so101`).

The vehicle steers its front wheels through an Ackermann linkage and drives its
rear wheels, so its motion is the bicycle model about the rear axle: at speed
``v`` and bicycle steer ``delta`` it turns at ``v * tan(delta) / wheelbase``.

Two geometries are given, because the simulated body is not the built one:
:data:`REAL_REV_M` is the platform as designed in CAD (Rev M, arm on the level
deck in the hood pocket), :data:`GAZEBO` the larger photographed body the
simulation uses. Use the one that matches where the numbers will be applied.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from carma.kinematics import so101
from carma.types import KinematicsError

FloatArray = so101.FloatArray
Vector = so101.Vector


@dataclass(frozen=True)
class PlatformGeometry:
    """One vehicle body with the arm on it. Lengths in metres, angles in radians.

    Attributes:
        name: Which body this is.
        wheelbase_m: Rear axle to front axle.
        front_track_m: Distance between the front steering (kingpin) axes.
        rear_track_m: Distance between the rear wheels' contact centres.
        rear_wheel_radius_m: Rear wheel radius, for wheel angular speeds.
        max_steer_rad: Largest bicycle steer angle.
        arm_base_m: The arm base frame's origin in the chassis frame.
        arm_base_yaw_rad: The arm base frame's yaw in the chassis frame.
        source: Where the numbers come from.
    """

    name: str
    wheelbase_m: float
    front_track_m: float
    rear_track_m: float
    rear_wheel_radius_m: float
    max_steer_rad: float
    arm_base_m: tuple[float, float, float]
    arm_base_yaw_rad: float
    source: str

    def __post_init__(self) -> None:
        lengths = (
            self.wheelbase_m,
            self.front_track_m,
            self.rear_track_m,
            self.rear_wheel_radius_m,
        )
        if min(lengths) <= 0.0 or not 0.0 < self.max_steer_rad < np.pi / 2:
            msg = f"{self.name}: lengths must be positive and max_steer in (0, pi/2)"
            raise KinematicsError(msg)


# The pan axis sits 0.0388353 m ahead of the arm base frame's origin (URDF).
_PAN_OFFSET_M = 0.0388353

#: The platform as built in CAD, Rev M (CARMA-platform BOM-dimensions.md, sections
#: 14 and 17; steering-design.md for the rear track, unchanged since Rev H): the
#: arm's pan axis on the centreline directly over the front axle, 0.300 m ahead of
#: the rear axle, on a level deck 0.198 m above the ground, arm working forward.
REAL_REV_M = PlatformGeometry(
    name="real_rev_m",
    wheelbase_m=0.300,
    front_track_m=0.300,
    rear_track_m=0.380,
    rear_wheel_radius_m=0.0825,
    max_steer_rad=0.52,
    arm_base_m=(0.300 - _PAN_OFFSET_M, 0.0, 0.198),
    arm_base_yaw_rad=0.0,
    source="CAD Rev M (BOM-dimensions.md sections 14, 17); rear wheel radius ASSUMED",
)

#: The simulated body (ros2_ws/src/carma_sim/models/carma_ugv and carma_ugv_arm):
#: base_link on the rear axle at the 0.20 m rear wheel radius, the arm base at
#: (0.771, 0, 0.013) from it, so 0.213 m above the ground.
GAZEBO = PlatformGeometry(
    name="gazebo",
    wheelbase_m=0.70,
    front_track_m=0.52,
    rear_track_m=0.60,
    rear_wheel_radius_m=0.20,
    max_steer_rad=0.70,
    arm_base_m=(0.771, 0.0, 0.20 + 0.013),
    arm_base_yaw_rad=0.0,
    source="carma_sim models carma_ugv (AckermannSteering) and carma_ugv_arm",
)


def chassis_in_world(pose: Vector) -> FloatArray:
    """4x4 chassis-to-world transform for a vehicle pose ``(x_m, y_m, heading_rad)``."""
    x, y, heading = (float(v) for v in pose)
    return so101.transform((x, y, 0.0), (0.0, 0.0, heading))


def arm_base_in_chassis(geometry: PlatformGeometry) -> FloatArray:
    """4x4 arm-base-to-chassis transform."""
    return so101.transform(geometry.arm_base_m, (0.0, 0.0, geometry.arm_base_yaw_rad))


def arm_base_in_world(geometry: PlatformGeometry, pose: Vector) -> FloatArray:
    """4x4 arm-base-to-world transform for a vehicle pose."""
    return chassis_in_world(pose) @ arm_base_in_chassis(geometry)


def world_to_arm(point_m: Vector, geometry: PlatformGeometry, pose: Vector) -> FloatArray:
    """A world point, metres, in the arm base frame."""
    inverse = np.linalg.inv(arm_base_in_world(geometry, pose))
    local: FloatArray = (inverse @ np.append(np.asarray(point_m, dtype=np.float64), 1.0))[:3]
    return local


def arm_to_world(point_m: Vector, geometry: PlatformGeometry, pose: Vector) -> FloatArray:
    """An arm-base-frame point, metres, in the world frame."""
    world: FloatArray = (
        arm_base_in_world(geometry, pose) @ np.append(np.asarray(point_m, dtype=np.float64), 1.0)
    )[:3]
    return world


def grasp_in_world(q: Vector, geometry: PlatformGeometry, pose: Vector) -> FloatArray:
    """Forward kinematics of the whole robot: the grasp frame in the world, 4x4."""
    return arm_base_in_world(geometry, pose) @ so101.forward(q)


def solve_down_in_world(
    target_m: Vector,
    geometry: PlatformGeometry,
    pose: Vector,
    yaw_rad: float | None = None,
    seed_rad: Vector | None = None,
) -> so101.DownGrasp:
    """Arm joints for a gripper-down grasp at a world point, the vehicle standing at ``pose``.

    Args:
        target_m: Grasp position in the world frame, metres.
        geometry: The vehicle body the arm is on.
        pose: The vehicle pose ``(x_m, y_m, heading_rad)``.
        yaw_rad: Jaw direction as a world yaw; ``None`` lets it follow the arm's base.
        seed_rad: Current arm joints, for the nearest solution.

    Raises:
        KinematicsError: When the point is out of the arm's gripper-down reach from here.
    """
    local = world_to_arm(target_m, geometry, pose)
    local_yaw = None
    if yaw_rad is not None:
        local_yaw = float(yaw_rad) - float(pose[2]) - geometry.arm_base_yaw_rad
    return so101.solve_down(local, local_yaw, seed_rad)


def vehicle_pose_for_grasp(
    target_m: Vector,
    geometry: PlatformGeometry,
    heading_rad: float,
    grasp_in_arm_m: Vector = (0.22, 0.0),
) -> tuple[float, float, float]:
    """Where to stop the vehicle so a ground target lands at a chosen point of the arm's reach.

    The inverse problem for the platform: given a target on the ground and the heading
    to approach with, the vehicle pose that puts the target at ``grasp_in_arm_m``
    (x, y in the arm base frame). The default, 0.22 m straight ahead of the arm base, is
    where gripper-down grasps have the most margin (see docs/kinematics.md).

    Returns:
        ``(x_m, y_m, heading_rad)``.
    """
    offset = np.array(
        [
            geometry.arm_base_m[0]
            + np.cos(geometry.arm_base_yaw_rad) * grasp_in_arm_m[0]
            - np.sin(geometry.arm_base_yaw_rad) * grasp_in_arm_m[1],
            geometry.arm_base_m[1]
            + np.sin(geometry.arm_base_yaw_rad) * grasp_in_arm_m[0]
            + np.cos(geometry.arm_base_yaw_rad) * grasp_in_arm_m[1],
        ]
    )
    c, s = np.cos(heading_rad), np.sin(heading_rad)
    world_offset = np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])
    return (
        float(target_m[0] - world_offset[0]),
        float(target_m[1] - world_offset[1]),
        float(heading_rad),
    )


# ------------------------------------------------------------------ vehicle motion


def yaw_rate(geometry: PlatformGeometry, speed_mps: float, steer_rad: float) -> float:
    """Forward kinematics of the drive: turn rate, rad/s, at a speed and bicycle steer."""
    return float(speed_mps * np.tan(steer_rad) / geometry.wheelbase_m)


def step(
    geometry: PlatformGeometry,
    pose: Vector,
    speed_mps: float,
    steer_rad: float,
    dt_s: float,
) -> tuple[float, float, float]:
    """The vehicle pose after driving ``dt_s`` seconds at a constant speed and steer.

    Integrates the bicycle model exactly along the arc, so long steps lose no accuracy.
    """
    x, y, heading = (float(v) for v in pose)
    omega = yaw_rate(geometry, speed_mps, steer_rad)
    turn = omega * dt_s
    if abs(turn) < 1e-9:
        distance = speed_mps * dt_s
        return x + distance * np.cos(heading), y + distance * np.sin(heading), heading
    radius = speed_mps / omega
    new_heading = heading + turn
    return (
        x + radius * (np.sin(new_heading) - np.sin(heading)),
        y - radius * (np.cos(new_heading) - np.cos(heading)),
        float(np.arctan2(np.sin(new_heading), np.cos(new_heading))),
    )


def steer_for_curvature(geometry: PlatformGeometry, curvature_per_m: float) -> float:
    """Inverse kinematics of the drive: the bicycle steer for a path curvature (1/m).

    Raises:
        KinematicsError: When the curvature is tighter than the steering allows.
    """
    steer = float(np.arctan(curvature_per_m * geometry.wheelbase_m))
    if abs(steer) > geometry.max_steer_rad + 1e-12:
        tightest = np.tan(geometry.max_steer_rad) / geometry.wheelbase_m
        msg = f"curvature {curvature_per_m:.3f}/m is tighter than the steering's {tightest:.3f}/m"
        raise KinematicsError(msg)
    return steer


def steer_for_yaw_rate(geometry: PlatformGeometry, speed_mps: float, yaw_rate_rps: float) -> float:
    """The bicycle steer that turns at ``yaw_rate_rps`` at ``speed_mps`` (non-zero speed).

    Raises:
        KinematicsError: At zero speed, or when the turn is tighter than the steering allows.
    """
    if abs(speed_mps) < 1e-9:
        msg = "a car-like vehicle cannot turn without moving"
        raise KinematicsError(msg)
    return steer_for_curvature(geometry, yaw_rate_rps / speed_mps)


def minimum_turning_radius(geometry: PlatformGeometry) -> float:
    """Smallest turning radius at the rear axle centre, metres."""
    return float(geometry.wheelbase_m / np.tan(geometry.max_steer_rad))


def front_wheel_angles(geometry: PlatformGeometry, steer_rad: float) -> tuple[float, float]:
    """Ideal Ackermann angles ``(left, right)`` of the front wheels for a bicycle steer."""
    if abs(steer_rad) < 1e-12:
        return 0.0, 0.0
    radius = geometry.wheelbase_m / np.tan(steer_rad)
    half = geometry.front_track_m / 2.0
    left = np.arctan(geometry.wheelbase_m / (radius - half))
    right = np.arctan(geometry.wheelbase_m / (radius + half))
    return float(left), float(right)


def rear_wheel_speeds(
    geometry: PlatformGeometry, speed_mps: float, steer_rad: float
) -> tuple[float, float]:
    """Rear wheel surface speeds ``(left, right)``, m/s; ``speed_mps`` is at the axle centre."""
    omega = yaw_rate(geometry, speed_mps, steer_rad)
    half = geometry.rear_track_m / 2.0
    return float(speed_mps - omega * half), float(speed_mps + omega * half)
