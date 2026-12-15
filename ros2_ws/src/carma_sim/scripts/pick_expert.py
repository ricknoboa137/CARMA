#!/usr/bin/env python3
"""Scripted pick-and-place expert for the SO-101 in the Gazebo pick scene.

    ros2 run carma_sim pick_expert.py --episodes 5 --seed 0

Needs the world launched with ``arm:=true pick_scene:=true``. Each episode
places the red cube at a seeded random pose on the pick table, then moves the
arm through hover -> descend -> close -> lift -> over the bin -> open -> home,
and reports whether the cube ended in the bin.

The expert knows the cube's true pose (it placed it) and the arm's kinematics,
read from the same ``so101_follower/model.sdf`` Gazebo runs, so it cannot
disagree with the simulated arm. Inverse kinematics is damped least squares on
the grasp frame's position and approach direction; wrist roll then turns the
jaws square to the cube. Angles in radians, lengths in metres.

This is the demonstrator for the sim fine-tuning dataset. Recording frames and
converting units to the real arm's calibration are separate steps.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
_CHILD = {
    "shoulder_pan": "shoulder_link",
    "shoulder_lift": "upper_arm_link",
    "elbow_flex": "lower_arm_link",
    "wrist_flex": "wrist_link",
    "wrist_roll": "gripper_link",
}
# Arm base in the robot's base_link: models/carma_ugv_arm/model.sdf, arm include pose.
ARM_MOUNT_XYZ = np.array([0.771, 0.0, 0.013])
WORLD = "row_crop"

# Pick scene (worlds/row_crop.sdf, pick_scene block), world frame.
PICK_TABLE_XY = np.array([1.08, -0.15])
BIN_XY = np.array([1.08, 0.15])
TABLE_TOP_Z = 0.18
CUBE_SIZE = 0.03
BIN_INNER_HALF = 0.05  # 0.12 m bin, walls inside 0.01 m
BIN_WALL_Z = 0.07

# Open enough for a 5 cm gap at the tips (jaw tip along the grasp frame's -x).
# Wider swings the tip up and back, out of the way of nothing useful.
GRIPPER_OPEN = 0.6
GRIPPER_CLOSED = -0.15
# Inside the real follower's calibrated range (arm_units.py: elbow up to 1.477 rad), so
# every recorded command is one the real arm can reach without clamping.
FPS = 30  # the checkpoint's dataset rate (configs/arm_policy/svla_so101_red_cube.yaml)
TASK = "Pick the red cube and put it in the bin"
# Dataset camera key -> topic. "top" is the head camera's left eye standing in for
# the dataset's fixed top camera, as in configs/arm_policy; "gripper" the arm's.
CAMERAS = {
    "gripper": "/carma/arm/stereo/left/image_raw",
    "top": "/carma/stereo/left/image_raw",
}
HOME = np.array([0.0, -1.57, 1.45, 0.75, 0.0])
# The tables are past the arm's reach from the spawn pose. The robot stops this far
# short of the cube (world x, model origin to cube), as it would after driving up:
# every success in the first runs had the cube 0.90-0.93 m ahead.
CUBE_AHEAD_X = 0.915
ROBOT_Z = 0.2
BIN_DROP_Z = TABLE_TOP_Z + BIN_WALL_Z + 0.04
# The grasp frame sits on the fixed jaw, and the moving jaw opens along its -x.
# The cube centre goes this far along -x from it, so the fixed jaw passes beside the
# cube (half the cube plus 5 mm) instead of landing on it.
JAW_SIDE_OFFSET = CUBE_SIZE / 2 + 0.005
GRASP_ABOVE_CENTRE = 0.003


def _rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _tf(xyz: list[float], rpy: list[float]) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = _rot(*rpy)
    m[:3, 3] = xyz
    return m


def _rz4(a: float) -> np.ndarray:
    m = np.eye(4)
    c, s = math.cos(a), math.sin(a)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


class ArmModel:
    """Forward and inverse kinematics of the SO-101 grasp frame, from the SDF."""

    def __init__(self, sdf: Path) -> None:
        root = ET.parse(sdf).getroot()
        poses = {}
        for link in root.iter("link"):
            pose = link.find("pose")
            if pose is not None and pose.text:
                v = [float(x) for x in pose.text.split()]
                poses[link.get("name")] = _tf(v[:3], v[3:])
        self.origins = [poses[_CHILD[j]] for j in ARM_JOINTS]
        self.limits = []
        for j in ARM_JOINTS:
            node = next(n for n in root.iter("joint") if n.get("name") == j)
            lim = node.find("axis/limit")
            assert lim is not None
            self.limits.append(
                (float(lim.findtext("lower", "0")), float(lim.findtext("upper", "0")))
            )
        frame = next(f for f in root.iter("frame") if f.get("name") == "gripper_frame")
        v = [float(x) for x in (frame.findtext("pose") or "").split()]
        self.tool = _tf(v[:3], v[3:])

    def forward(self, q: np.ndarray) -> np.ndarray:
        """Grasp frame in the arm's base frame."""
        m = np.eye(4)
        for origin, angle in zip(self.origins, q, strict=True):
            m = m @ origin @ _rz4(float(angle))
        return m @ self.tool

    def solve(
        self, q0: np.ndarray, target: np.ndarray, approach: np.ndarray, iters: int = 300
    ) -> tuple[np.ndarray, float]:
        """Joints 0-3 that put the grasp point on ``target`` with its +z along ``approach``.

        Returns the joints (wrist roll kept from ``q0``) and the residual error (m).
        """
        q = q0.copy()
        lo = np.array([lim[0] for lim in self.limits])
        hi = np.array([lim[1] for lim in self.limits])

        def residual(qq: np.ndarray) -> np.ndarray:
            m = self.forward(qq)
            return np.concatenate([m[:3, 3] - target, 0.05 * (m[:3, 2] - approach)])

        for _ in range(iters):
            r = residual(q)
            if np.linalg.norm(r[:3]) < 5e-4 and np.linalg.norm(r[3:]) < 5e-4:
                break
            jac = np.zeros((6, 4))
            for i in range(4):
                dq = np.zeros(5)
                dq[i] = 1e-5
                jac[:, i] = (residual(q + dq) - r) / 1e-5
            step = -np.linalg.solve(jac.T @ jac + 1e-4 * np.eye(4), jac.T @ r)
            q[:4] = np.clip(q[:4] + np.clip(step, -0.2, 0.2), lo[:4], hi[:4])
        r = residual(q)
        return q, float(np.linalg.norm(r[:3]) + np.linalg.norm(r[3:]))

    def grasp(
        self, q0: np.ndarray, target: np.ndarray, forward_dir: np.ndarray, jaw_yaw: float | None
    ) -> np.ndarray | None:
        """IK for a grasp at ``target``: straight down if reachable, else tilted forward.

        ``jaw_yaw`` (world-aligned, in the arm base frame) squares the jaws to a cube
        face modulo 90 degrees; ``None`` keeps the wrist roll.
        """
        rng = np.random.default_rng(0)
        seeds = [q0] + [
            np.array([rng.uniform(lo, hi) for lo, hi in self.limits]) for _ in range(12)
        ]
        best: np.ndarray | None = None
        for tilt in np.radians([0, 10, 20, 30, 40, 50]):
            approach = np.array([0, 0, -math.cos(tilt)]) + math.sin(tilt) * forward_dir
            approach /= np.linalg.norm(approach)
            for seed in seeds:
                start = seed.copy()
                start[4] = q0[4]
                q, err = self.solve(start, target, approach)
                if err < 2e-3:
                    best = q
                    break
            if best is not None:
                break
        if best is None:
            return None
        q = best
        if jaw_yaw is not None:
            # Wrist roll turns the jaws about the approach axis. Search it directly for
            # the jaw x axis square to a cube face (modulo 90 degrees), nearest the
            # current roll.
            # Roll and re-solve twice more: the re-solve tilts the approach slightly,
            # which turns the jaws a little off square again.
            for _ in range(3):
                lo, hi = self.limits[4]
                candidates = np.linspace(lo, hi, 2000)
                errs = []
                for roll in candidates:
                    qq = q.copy()
                    qq[4] = roll
                    x_axis = self.forward(qq)[:3, 0]
                    yaw = math.atan2(x_axis[1], x_axis[0])
                    errs.append(abs((yaw - jaw_yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4))
                errs_a = np.array(errs)
                ok = candidates[errs_a < errs_a.min() + 0.01]

                # Four rolls square the jaws, 90 degrees apart: take the one nearest the
                # seed's roll. Callers that re-solve seed from the previous solution, so
                # the choice, and the side the cube sits on, stays the same.
                q[4] = float(ok[np.argmin(np.abs(ok - q0[4]))])
                # The grasp point is off the roll axis, so the roll moved it: re-solve the
                # other joints with the roll held. Turning about the approach axis leaves
                # the jaw yaw as set.
                q, _ = self.solve(q, target, approach)
        return q


@dataclass
class Pose2D:
    x: float
    y: float
    yaw: float


def _gz(*args: str, timeout: float = 10.0) -> str:
    return subprocess.run(
        ["gz", *args], capture_output=True, text=True, timeout=timeout, check=False
    ).stdout


def set_model_pose(name: str, xyz: tuple[float, float, float], yaw: float) -> None:
    """Teleport a model (gz set_pose service)."""
    qz, qw = math.sin(yaw / 2), math.cos(yaw / 2)
    req = (
        f'name: "{name}" position {{x: {xyz[0]} y: {xyz[1]} z: {xyz[2]}}} '
        f"orientation {{x: 0 y: 0 z: {qz} w: {qw}}}"
    )
    _gz(
        "service",
        "-s",
        f"/world/{WORLD}/set_pose",
        "--reqtype",
        "gz.msgs.Pose",
        "--reptype",
        "gz.msgs.Boolean",
        "--timeout",
        "3000",
        "--req",
        req,
    )


def model_pose(name: str) -> tuple[np.ndarray, float]:
    """World position and yaw of a model, read with ``gz model -p``."""
    nums: list[float] = []
    out = ""
    for _ in range(5):  # the state request occasionally returns nothing under load
        out = _gz("model", "-m", name, "-p")
        nums = [float(v) for v in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", out)]
        if len(nums) >= 6:
            break
        time.sleep(0.5)
    if len(nums) < 6:
        msg = f"no pose for {name}: {out!r}"
        raise RuntimeError(msg)
    return np.array(nums[-6:-3]), nums[-1]


def write_episode(
    root: Path,
    seed: int,
    ep: int,
    rec: dict[str, list[object]],
    task: str,
    result: dict[str, object],
) -> int:
    """One episode folder: JPEG frames (each distinct camera image once), and
    ``data.npz`` with per-sample state, action, time and the frame each sample
    shows. Joint values are in the real follower's LeRobot units."""
    import cv2

    folder = root / f"seed{seed:03d}_ep{ep:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    index: dict[str, np.ndarray] = {}
    for key in CAMERAS:
        frames = rec[f"{key}_frames"]
        seq_to_file = {}
        for i, (seq, img) in enumerate(frames):  # type: ignore[misc]
            cv2.imwrite(str(folder / f"{key}_{i:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            seq_to_file[seq] = i
        index[key] = np.array([seq_to_file[s] for s in rec[f"{key}_seq"]], np.int32)
    np.savez(
        folder / "data.npz",
        state=np.array(rec["state"], np.float32),
        action=np.array(rec["action"], np.float32),
        t=np.array(rec["t"], np.float64),
        gripper_frame=index["gripper"],
        top_frame=index["top"],
    )
    meta = {"task": task, "fps": FPS, **result}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return len(rec["t"])


def main(argv: list[str]) -> int:
    import rclpy
    from arm_units import ArmUnits
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Float64

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sdf", type=Path, default=None)
    p.add_argument(
        "--hold-at-grasp",
        type=float,
        default=0.0,
        help="seconds to wait at the grasp pose before closing (debugging)",
    )
    p.add_argument("--out", type=Path, default=None, help="JSON lines of episode results")
    p.add_argument(
        "--record",
        type=Path,
        default=None,
        help="write each successful episode here (frames, joints, actions) for the dataset",
    )
    p.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="LeRobot follower calibration; recorded joints are in its units",
    )
    p.add_argument("--task", default=TASK)
    a = p.parse_args(argv)

    sdf = a.sdf
    if sdf is None:
        from ament_index_python.packages import get_package_share_directory

        sdf = Path(get_package_share_directory("carma_sim")) / "models/so101_follower/model.sdf"
    arm = ArmModel(sdf)
    rng = np.random.default_rng(a.seed)

    rclpy.init()
    node = Node("carma_pick_expert", parameter_overrides=[Parameter("use_sim_time", value=True)])
    images: dict[str, np.ndarray] = {}
    image_seq: dict[str, int] = {"gripper": 0, "top": 0}

    def on_image(key: str) -> object:
        def cb(msg: Image) -> None:
            a_img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
            if msg.encoding == "rgb8":
                a_img = a_img[:, :, ::-1]
            images[key] = a_img.copy()
            image_seq[key] += 1

        return cb

    for key, topic in CAMERAS.items():
        node.create_subscription(Image, topic, on_image(key), 2)
    pubs = {
        j: node.create_publisher(Float64, f"/carma/arm/{j}/cmd_pos", 10)
        for j in (*ARM_JOINTS, "gripper")
    }
    state: dict[str, float] = {}

    def on_joints(msg: JointState) -> None:
        for n, v in zip(msg.name, msg.position, strict=False):
            state[n.split("::")[-1]] = v

    node.create_subscription(JointState, "/carma/arm/joint_states", on_joints, 10)
    while len(state) < 6:
        rclpy.spin_once(node, timeout_sec=0.5)

    units = ArmUnits.from_calibration(a.calibration) if a.calibration else None
    if a.record is not None and units is None:
        p.error("--record needs --calibration, so joints are recorded in the real arm's units")
    last_cmd = np.zeros(6)
    rec: dict[str, list[object]] | None = None
    next_sample = [0.0]

    def joints() -> np.ndarray:
        return np.array([state[j] for j in ARM_JOINTS])

    def now() -> float:
        return node.get_clock().now().nanoseconds * 1e-9

    def sample() -> None:
        """At each 1/FPS of sim time while recording: state, action and both frames."""
        if rec is None or now() < next_sample[0]:
            return
        assert units is not None
        next_sample[0] += 1.0 / FPS
        q6 = np.append(joints(), state["gripper"])
        rec["state"].append(units.to_real(q6))
        rec["action"].append(units.to_real(last_cmd))
        rec["t"].append(now())
        for key in CAMERAS:
            rec[f"{key}_seq"].append(image_seq[key])
            if not rec[f"{key}_frames"] or rec[f"{key}_frames"][-1][0] != image_seq[key]:
                rec[f"{key}_frames"].append((image_seq[key], images[key]))

    def tick() -> None:
        rclpy.spin_once(node, timeout_sec=0.005)
        sample()

    def wait(seconds: float) -> None:
        """Wait in simulated time."""
        t0 = now()
        while now() - t0 < seconds:
            tick()

    def command(q: np.ndarray, grip: float) -> None:
        last_cmd[:5] = q
        last_cmd[5] = grip
        for j, v in zip(ARM_JOINTS, q, strict=True):
            pubs[j].publish(Float64(data=float(v)))
        pubs["gripper"].publish(Float64(data=float(grip)))

    def move(q_goal: np.ndarray, grip: float, speed: float = 0.8, settle: float = 4.0) -> None:
        """Joint-space line at ``speed`` rad/s of simulated time, then wait to settle."""
        q_start = joints()
        g_start = state["gripper"]
        span = max(float(np.max(np.abs(q_goal - q_start))), abs(grip - g_start))
        n = max(2, int(span / speed / 0.05))
        for k in range(1, n + 1):
            command(q_start + (q_goal - q_start) * k / n, g_start + (grip - g_start) * k / n)
            wait(0.05)
        t0 = now()
        while now() - t0 < settle:
            command(q_goal, grip)
            tick()
            if np.max(np.abs(joints() - q_goal)) < 0.02 and now() - t0 > 0.5:
                break

    while now() == 0.0 or len(images) < len(CAMERAS):
        rclpy.spin_once(node, timeout_sec=0.1)

    fwd = np.array([1.0, 0.0, 0.0])
    successes = 0
    for ep in range(a.episodes):
        cube = Pose2D(
            float(PICK_TABLE_XY[0] + rng.uniform(-0.02, 0.02)),
            float(PICK_TABLE_XY[1] + rng.uniform(-0.04, 0.04)),
            float(rng.uniform(-math.pi / 4, math.pi / 4)),
        )
        stop = Pose2D(
            cube.x - CUBE_AHEAD_X + float(rng.uniform(-0.015, 0.015)),
            float(rng.uniform(-0.02, 0.02)),
            float(rng.uniform(-0.05, 0.05)),
        )
        move(HOME, GRIPPER_OPEN)
        set_model_pose("carma_ugv", (stop.x, stop.y, ROBOT_Z), stop.yaw)
        wait(1.5)
        robot_xyz, robot_yaw = model_pose("carma_ugv")
        c, s = math.cos(robot_yaw), math.sin(robot_yaw)
        r_world_robot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        arm_origin = robot_xyz + r_world_robot @ ARM_MOUNT_XYZ

        def to_arm(
            p_world: np.ndarray, r: np.ndarray = r_world_robot, o: np.ndarray = arm_origin
        ) -> np.ndarray:
            return r.T @ (p_world - o)

        set_model_pose("red_cube", (cube.x, cube.y, TABLE_TOP_Z + CUBE_SIZE / 2 + 0.002), cube.yaw)
        wait(1.0)
        cube_xyz, cube_yaw = model_pose("red_cube")
        jaw_yaw = cube_yaw - robot_yaw
        grasp_pt = to_arm(cube_xyz + np.array([0.0, 0.0, GRASP_ABOVE_CENTRE]))
        hover_pt = grasp_pt + np.array([0, 0, 0.08])
        bin_pt = to_arm(np.array([BIN_XY[0], BIN_XY[1], BIN_DROP_Z]))

        def beside(
            seed: np.ndarray, target: np.ndarray, jaw_yaw: float = jaw_yaw
        ) -> np.ndarray | None:
            """IK with the fixed jaw beside the target: the shift depends on the wrist
            roll IK picks, so solve, shift along the jaw axis, solve again."""
            q = arm.grasp(seed, target, fwd, jaw_yaw)
            for _ in range(2):
                if q is None:
                    return None
                x_axis = arm.forward(q)[:3, 0]
                # Seed from q itself: the roll stays on the same of the four square
                # choices, so the shift just computed is on the right side.
                q = arm.grasp(q, target + JAW_SIDE_OFFSET * x_axis, fwd, jaw_yaw)
            return q

        q_hover = beside(HOME.copy(), hover_pt)
        q_grasp = beside(q_hover, grasp_pt) if q_hover is not None else None
        # The cube hangs JAW_SIDE_OFFSET along the grasp frame's -x from the grasp
        # point, so aim the grasp point that far the other way: the cube, not the
        # gripper, goes over the bin centre.
        q_bin = arm.grasp(HOME.copy(), bin_pt, fwd, None)
        for _ in range(2):
            if q_bin is not None:
                x_bin = arm.forward(q_bin)[:3, 0]
                q_bin = arm.grasp(q_bin, bin_pt + JAW_SIDE_OFFSET * x_bin, fwd, None)
        result: dict[str, object] = {
            "episode": ep,
            "seed": a.seed,
            "cube": [cube.x, cube.y, cube.yaw],
            "robot": [stop.x, stop.y, stop.yaw],
        }
        if q_hover is None or q_grasp is None or q_bin is None:
            result["outcome"] = "unreachable"
        else:
            q_lift = q_hover.copy()
            if a.record is not None:
                rec = {
                    k: []
                    for k in (
                        "state",
                        "action",
                        "t",
                        "gripper_seq",
                        "top_seq",
                        "gripper_frames",
                        "top_frames",
                    )
                }
                next_sample[0] = now()
            move(q_hover, GRIPPER_OPEN)
            move(q_grasp, GRIPPER_OPEN, speed=0.4)
            q_now = joints()
            tool = r_world_robot @ arm.forward(q_now)[:3, 3] + arm_origin
            result["joint_err"] = (q_now - q_grasp).round(3).tolist()
            jaw_centre = tool - JAW_SIDE_OFFSET * (r_world_robot @ arm.forward(q_now)[:3, 0])
            result["grasp_err"] = (jaw_centre - cube_xyz).round(4).tolist()
            if a.hold_at_grasp > 0:
                print(json.dumps(result), flush=True)
                move(q_grasp, GRIPPER_OPEN, settle=a.hold_at_grasp)
            move(q_grasp, GRIPPER_CLOSED, speed=5.0, settle=2.0)
            # The arm settles before the jaw has closed on the cube: give it a second.
            wait(1.0)
            result["grip_closed_at"] = round(state["gripper"], 3)
            move(q_lift, GRIPPER_CLOSED, speed=0.4)
            result["grip_lifted_at"] = round(state["gripper"], 3)
            move(q_bin, GRIPPER_CLOSED, speed=0.5)
            if a.hold_at_grasp > 0:  # debugging: where is the cube before release?
                q_now = joints()
                tool = r_world_robot @ arm.forward(q_now)[:3, 3] + arm_origin
                result["at_bin_tool"] = tool.round(3).tolist()
                result["at_bin_cube"] = model_pose("red_cube")[0].round(3).tolist()
                result["at_bin_joint_err"] = (q_now - q_bin).round(3).tolist()
            move(q_bin, GRIPPER_OPEN, settle=2.0)
            wait(1.0)
            recorded, rec = rec, None  # stop recording before the blocking pose query
            end, _ = model_pose("red_cube")
            lifted = end[2] > TABLE_TOP_Z + CUBE_SIZE / 2 + 0.003 or bool(
                np.linalg.norm(end[:2] - cube_xyz[:2]) > 0.05
            )
            in_bin = bool(
                np.all(np.abs(end[:2] - BIN_XY) < BIN_INNER_HALF)
                and end[2] < TABLE_TOP_Z + BIN_WALL_Z
            )
            result.update(
                lifted=bool(lifted),
                end=end.round(4).tolist(),
                outcome="success" if in_bin else "fail",
            )
            successes += int(in_bin)
            if in_bin and recorded is not None:
                result["frames"] = write_episode(a.record, a.seed, ep, recorded, a.task, result)
        print(json.dumps(result), flush=True)
        if a.out is not None:
            with a.out.open("a") as f:
                f.write(json.dumps(result) + "\n")
    move(HOME, GRIPPER_OPEN)
    print(f"{successes}/{a.episodes} in the bin", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
