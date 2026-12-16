"""SO-101 and platform kinematics: the arm's chain is the URDF's, and IK lands where asked."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from tests.test_arm_kinematics import _URDF_JOINTS, _about_z, _Model, _sdf_origins, _transform

from carma.kinematics import platform, so101
from carma.types import KinematicsError

# A grid of gripper-down targets in front of the arm, all inside the measured
# gripper-down workspace (docs/kinematics.md).
_TARGETS = [
    (x, y, z) for x in (0.16, 0.21, 0.26) for y in (-0.10, 0.0, 0.10) for z in (-0.04, 0.0, 0.04)
]


def test_the_joint_table_is_the_urdfs() -> None:
    """The same numbers the Gazebo model and its test are pinned to."""
    for joint, (_child, xyz, rpy, lower, upper) in _URDF_JOINTS.items():
        if joint not in so101.ARM_JOINTS:
            continue
        origin, angles, low, high = so101._URDF[joint]
        assert origin == pytest.approx(xyz) and angles == pytest.approx(rpy), joint
        assert (low, high) == pytest.approx((lower, upper)), joint


def test_forward_kinematics_matches_the_simulated_arm() -> None:
    """For random joint angles the module and the SDF chain put the wrist roll frame alike."""
    sdf = _sdf_origins(_Model())
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.uniform(so101.LIMITS_RAD[:, 0], so101.LIMITS_RAD[:, 1])
        ours = so101.link_frames(q)[4]  # gripper_link, the wrist roll joint's child
        theirs = np.eye(4)
        for joint, angle in zip(so101.ARM_JOINTS, q, strict=True):
            theirs = theirs @ _transform(*sdf[joint]) @ _about_z(float(angle))
        assert np.allclose(ours[:3, 3], theirs[:3, 3], atol=1e-6)
        assert np.allclose(ours[:3, :3], theirs[:3, :3], atol=1e-5)


def test_forward_kinematics_matches_the_pick_experts_model_of_the_sdf() -> None:
    """``pick_expert.py`` reads the chain from the live SDF; both must agree, frame for frame."""
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "pick_expert_for_kinematics", root / "ros2_ws/src/carma_sim/scripts/pick_expert.py"
    )
    assert spec is not None and spec.loader is not None
    expert = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = expert
    spec.loader.exec_module(expert)
    model = expert.ArmModel(root / "ros2_ws/src/carma_sim/models/so101_follower/model.sdf")
    rng = np.random.default_rng(1)
    for _ in range(100):
        q = rng.uniform(so101.LIMITS_RAD[:, 0], so101.LIMITS_RAD[:, 1])
        assert np.allclose(so101.forward(q), model.forward(q), atol=1e-5)


def test_urdf_angles_differ_only_in_wrist_roll() -> None:
    q = np.array([0.1, -0.2, 0.3, -0.4, 0.5])
    urdf = so101.to_urdf(q)
    assert urdf == pytest.approx([0.1, -0.2, 0.3, -0.4, 0.5 + np.pi / 2])
    assert so101.from_urdf(urdf) == pytest.approx(q)


def test_at_zero_the_arm_points_ahead_with_the_jaws_opening_sideways() -> None:
    """The follower's calibrated zero: arm level and forward, jaws opening horizontally."""
    grasp = so101.forward([0.0] * 5)
    assert grasp[:3, 3] == pytest.approx((0.3914, -0.0081, 0.2342), abs=5e-4)
    assert so101.tilt_from_down(grasp) == pytest.approx(np.pi / 2, abs=1e-3)
    assert abs(grasp[2, 0]) < 0.06, "the jaw-opening axis is horizontal"


@pytest.mark.parametrize("target", _TARGETS)
def test_inverse_kinematics_reaches_each_target_facing_down(target: tuple[float, ...]) -> None:
    solution = so101.solve_down(target)
    assert so101.within_limits(solution.joints_rad)
    grasp = so101.forward(solution.joints_rad)
    assert np.linalg.norm(grasp[:3, 3] - np.array(target)) < 5e-4
    assert so101.tilt_from_down(grasp) < np.radians(0.5)
    wanted = so101.default_yaw(target)
    assert abs(np.sin(so101.grasp_yaw(grasp) - wanted)) < np.sin(np.radians(1.0))


@pytest.mark.parametrize("yaw_deg", [0.0, 30.0, 90.0, -60.0])
def test_the_jaws_can_take_any_yaw(yaw_deg: float) -> None:
    """Unlike NTUST's arm, the jaws' direction is free: wrist_roll sets it."""
    solution = so101.solve_down((0.22, 0.05, 0.0), np.radians(yaw_deg))
    grasp = so101.forward(solution.joints_rad)
    assert abs(np.sin(so101.grasp_yaw(grasp) - np.radians(yaw_deg))) < np.sin(np.radians(1.0))


def test_an_out_of_reach_target_raises() -> None:
    with pytest.raises(KinematicsError, match="out of reach"):
        so101.solve_down((0.60, 0.0, 0.0))
    assert not so101.reachable_down((0.60, 0.0, 0.0))


def test_a_seed_picks_the_nearest_solution_and_the_answer_is_deterministic() -> None:
    first = so101.solve_down((0.22, 0.0, 0.0))
    near = so101.solve_down((0.225, 0.0, 0.0), seed_rad=first.joints_rad)
    assert np.abs(np.subtract(near.joints_rad, first.joints_rad)).max() < 0.1
    assert so101.solve_down((0.22, 0.0, 0.0)) == first


def test_bad_inputs_raise() -> None:
    with pytest.raises(KinematicsError):
        so101.forward([0.0] * 4)
    with pytest.raises(KinematicsError):
        so101.solve_down((0.2, 0.0))


# ------------------------------------------------------------------ platform


@pytest.mark.parametrize("geometry", [platform.REAL_REV_M, platform.GAZEBO], ids=lambda g: g.name)
def test_world_and_arm_frames_round_trip(geometry: platform.PlatformGeometry) -> None:
    pose = (1.5, -0.4, 0.7)
    point = np.array([1.9, -0.2, 0.05])
    local = platform.world_to_arm(point, geometry, pose)
    assert platform.arm_to_world(local, geometry, pose) == pytest.approx(point)


@pytest.mark.parametrize("geometry", [platform.REAL_REV_M, platform.GAZEBO], ids=lambda g: g.name)
def test_parking_for_a_grasp_puts_the_target_in_reach(geometry: platform.PlatformGeometry) -> None:
    """The platform's inverse problem, then the whole robot's: park, then grasp the ground."""
    target = np.array([3.0, 2.0, 0.02])
    pose = platform.vehicle_pose_for_grasp(target, geometry, heading_rad=0.4)
    local = platform.world_to_arm(target, geometry, pose)
    assert local[:2] == pytest.approx((0.22, 0.0), abs=1e-9)
    solution = platform.solve_down_in_world(target, geometry, pose)
    grasp = platform.grasp_in_world(solution.joints_rad, geometry, pose)
    assert grasp[:3, 3] == pytest.approx(target, abs=5e-4)


def test_the_real_platforms_turning_radius_is_the_cads() -> None:
    """BOM-dimensions.md, Rev J: turning radius 520 mm at the rear axle.

    The bicycle model gives 0.300 / tan(0.52) = 524 mm; the CAD's figure comes from
    the steering linkage's exact geometry, so the two agree to within 1 %.
    """
    assert platform.minimum_turning_radius(platform.REAL_REV_M) == pytest.approx(0.520, rel=0.01)


@pytest.mark.parametrize("geometry", [platform.REAL_REV_M, platform.GAZEBO], ids=lambda g: g.name)
def test_drive_forward_and_inverse_agree(geometry: platform.PlatformGeometry) -> None:
    steer = 0.8 * geometry.max_steer_rad
    omega = platform.yaw_rate(geometry, 0.4, steer)
    assert platform.steer_for_yaw_rate(geometry, 0.4, omega) == pytest.approx(steer)
    with pytest.raises(KinematicsError):
        platform.steer_for_curvature(geometry, 10.0)
    with pytest.raises(KinematicsError):
        platform.steer_for_yaw_rate(geometry, 0.0, 0.3)


def test_an_exact_arc_step_matches_many_small_steps() -> None:
    geometry = platform.REAL_REV_M
    exact = platform.step(geometry, (0.0, 0.0, 0.3), 0.5, 0.4, 2.0)
    x, y, heading = 0.0, 0.0, 0.3
    omega = platform.yaw_rate(geometry, 0.5, 0.4)
    dt = 1e-4
    for _ in range(20000):
        x += 0.5 * np.cos(heading) * dt
        y += 0.5 * np.sin(heading) * dt
        heading += omega * dt
    assert exact[:2] == pytest.approx((x, y), abs=1e-3)
    assert np.sin(exact[2] - heading) == pytest.approx(0.0, abs=1e-3)


def test_ackermann_wheels_share_one_turning_centre() -> None:
    geometry = platform.REAL_REV_M
    steer = 0.4
    left, right = platform.front_wheel_angles(geometry, steer)
    assert left > steer > right > 0.0  # turning left: the inner (left) wheel turns more
    radius = geometry.wheelbase_m / np.tan(steer)
    half = geometry.front_track_m / 2
    assert geometry.wheelbase_m / np.tan(left) == pytest.approx(radius - half)
    assert geometry.wheelbase_m / np.tan(right) == pytest.approx(radius + half)
    slow, fast = platform.rear_wheel_speeds(geometry, 0.5, steer)
    assert slow < 0.5 < fast
    assert (fast - slow) / geometry.rear_track_m == pytest.approx(
        platform.yaw_rate(geometry, 0.5, steer)
    )
