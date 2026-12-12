"""Run an arm policy (SmolVLA or X-VLA) on the real SO-101 follower.

    # Dry run (the default): the arm is connected with its torque OFF, so it is
    # limp and never moves by itself; the policy runs on the live camera and
    # the arm's measured joints, and every predicted command is logged.
    python scripts/run_real_arm.py --spec configs/arm_policy/svla_so101_red_cube.yaml

    # Execute: the arm follows the policy, under the limits in the arm config.
    python scripts/run_real_arm.py --spec configs/arm_policy/svla_so101_red_cube.yaml --execute

Runs in the ``carma-train`` environment, from the repository root, with
``PYTHONPATH=src`` (training/README.md): the policy runs on the GPU and the arm
is driven through LeRobot in the same process. Everything about the arm (port,
calibration id, camera, rate, per-step limit, joint limits, episode length) is
in one config, ``configs/real_arm/carma_follower.yaml``.

Units. LeRobot drives the follower in its normalised units (``use_degrees``
false: -100..100 across each body joint's calibrated range, gripper 0..100),
which are the units the red-cube checkpoints were trained in. The policy
wrapper in ``arm_policy.py`` speaks the URDF's radians, so the measured state is
converted with the spec's joint map on the way in and the chunk converted back
with the same map on the way out: the round trip is exact, and the map's
approximation of real angles does not reach the arm.

Safety. Every command is first moved at most ``max_step`` units from the last
command, per joint, then clamped to the config's limits; LeRobot's own
``max_relative_target`` cap applies on top. A run ends after ``episode_s``, on an
inference slower than ``inference_timeout_s``, on a failed camera or servo read,
or on Ctrl+C. When it ends after moving, the arm goes back to its start pose
over ``return_s``, and the torque is released after a warning, as the bring-up
scripts do. Start every run with the arm in its rest pose.

Every step is logged to ``runs/real_arm/<time>_<kind>/steps.jsonl``, with a
left-eye frame every second, and ``header.json`` records the spec, the model
revision, the arm config and the commit.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from carma.backbone.wire import ActRequest, encode_image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARM_CONFIG = Path("configs/real_arm/carma_follower.yaml")
DEFAULT_INSTRUCTION = "Pick the red cube"
# Camera indices tried when the arm config says ``index: auto``.
CAMERA_SCAN = 6
# A camera frame older than this ends the run.
CAMERA_STALE_S = 0.5
# The joints LeRobot's SO-101 follower drives, in the policies' order.
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

Pose = dict[str, float]
BgrImage = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class ArmConfig:
    """The real arm: how to reach it and how far it may move. Units: LeRobot normalised."""

    port: str
    robot_id: str
    camera_index: int | None  # None: the first camera that gives the stereo frame size
    camera_width: int
    camera_height: int
    rotate_180: bool
    rate_hz: float
    max_step: float
    limits: Mapping[str, tuple[float, float]]
    episode_s: float
    inference_timeout_s: float
    return_s: float
    release_warning_s: float

    def __post_init__(self) -> None:
        if sorted(self.limits) != sorted(JOINTS):
            msg = f"limits must name exactly {JOINTS}, got {sorted(self.limits)}"
            raise ValueError(msg)
        for joint, (low, high) in self.limits.items():
            full = (0.0, 100.0) if joint == "gripper" else (-100.0, 100.0)
            if not full[0] <= low < high <= full[1]:
                msg = f"{joint} limits {low}..{high} must lie inside {full[0]}..{full[1]}"
                raise ValueError(msg)
        if not 0.0 < self.max_step <= 10.0:
            msg = f"max_step must be in (0, 10] units, got {self.max_step}"
            raise ValueError(msg)
        if self.rate_hz <= 0.0 or self.episode_s <= 0.0 or self.return_s <= 0.0:
            msg = "rate_hz, episode_s and return_s must be positive"
            raise ValueError(msg)


def _camera_index(value: Any) -> int | None:
    """``auto`` (None) or a fixed OpenCV index."""
    if str(value).strip().lower() == "auto":
        return None
    return int(value)


def load_arm_config(path: Path) -> ArmConfig:
    """Read and validate ``configs/real_arm/*.yaml``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ArmConfig(
        port=str(raw["robot"]["port"]),
        robot_id=str(raw["robot"]["id"]),
        camera_index=_camera_index(raw["camera"]["index"]),
        camera_width=int(raw["camera"]["width"]),
        camera_height=int(raw["camera"]["height"]),
        rotate_180=bool(raw["camera"].get("rotate_180", False)),
        rate_hz=float(raw["rate_hz"]),
        max_step=float(raw["max_step"]),
        limits={str(k): (float(v[0]), float(v[1])) for k, v in raw["limits"].items()},
        episode_s=float(raw["episode_s"]),
        inference_timeout_s=float(raw["inference_timeout_s"]),
        return_s=float(raw["return_s"]),
        release_warning_s=float(raw["release_warning_s"]),
    )


def step_toward(
    previous: Mapping[str, float],
    target: Mapping[str, float],
    max_step: float,
    limits: Mapping[str, tuple[float, float]],
) -> Pose:
    """The next command: at most ``max_step`` from ``previous`` per joint, inside ``limits``.

    Joints the target does not name hold their previous command.
    """
    out: Pose = {}
    for joint, last in previous.items():
        wanted = target.get(joint, last)
        moved = last + max(-max_step, min(max_step, wanted - last))
        low, high = limits[joint]
        out[joint] = max(low, min(high, moved))
    return out


def min_jerk_path(start: Mapping[str, float], goal: Mapping[str, float], steps: int) -> list[Pose]:
    """``steps`` poses from ``start`` to ``goal``, minimum-jerk; the last one is ``goal``."""
    path = []
    for i in range(1, steps + 1):
        s = i / steps
        blend = 10 * s**3 - 15 * s**4 + 6 * s**5
        path.append({j: start[j] + (goal[j] - start[j]) * blend for j in start})
    return path


class _Units(Protocol):
    name: str

    def to_rad(self, value: Any) -> Any: ...
    def to_model(self, angle_rad: Any) -> Any: ...


def state_in_rad(
    units: Sequence[_Units], state: Mapping[str, float]
) -> tuple[tuple[str, float], ...]:
    """The measured pose, in the spec's radians, as ``ActRequest.arm_state`` wants it."""
    return tuple((u.name, float(u.to_rad(np.float64(state[u.name])))) for u in units)


def chunk_in_units(
    units: Sequence[_Units], joints: Sequence[str], rows_rad: Sequence[Sequence[float]]
) -> list[Pose]:
    """A reply's chunk rows, radians, back in the arm's normalised units."""
    by_name = {u.name: u for u in units}
    return [
        {
            name: float(by_name[name].to_model(np.float64(v)))
            for name, v in zip(joints, row, strict=True)
        }
        for row in rows_rad
    ]


# ------------------------------------------------------------------------ hardware


class Follower(Protocol):
    """The arm as the run loop sees it. Poses in LeRobot's normalised units."""

    def read(self) -> Pose: ...
    def send(self, pose: Pose) -> None: ...
    def close(self, warning_s: float) -> None: ...


class LeRobotFollower:
    """The real SO-101 through LeRobot's ``SOFollower``.

    With ``execute`` false the torque is never switched on: the arm is limp and
    can be moved by hand, and :meth:`send` refuses.

    The bus is connected here rather than through ``SOFollower.connect``, whose
    ``configure`` step re-enables the torque without touching each servo's goal
    register (lerobot 0.6.1). A goal left from an earlier session, with the arm
    moved by hand since, would then be where the servo is told to be the moment
    its torque comes on. So the calibration is checked first, with the torque
    off, each goal is set to the servo's present position, and only an
    executing run goes on to ``configure`` and its torque.
    """

    def __init__(self, cfg: ArmConfig, execute: bool) -> None:
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
        from lerobot.robots.so_follower.so_follower import SOFollower

        self._execute = execute
        self._robot = SOFollower(
            SOFollowerRobotConfig(
                port=cfg.port,
                id=cfg.robot_id,
                use_degrees=False,
                max_relative_target=cfg.max_step,
                disable_torque_on_disconnect=True,
            )
        )
        if not self._robot.calibration:
            msg = (
                f"no LeRobot calibration for robot id {cfg.robot_id!r}; calibrate first "
                "(docs/arm.md, On the real arm)"
            )
            raise RuntimeError(msg)
        bus = self._robot.bus
        bus.connect()
        bus.disable_torque()
        if not bus.is_calibrated:
            bus.disconnect(disable_torque=True)
            msg = f"the motors' calibration differs from the {cfg.robot_id!r} file; recalibrate"
            raise RuntimeError(msg)
        # Raw ticks both ways, so nothing is lost to normalisation.
        present = bus.sync_read("Present_Position", normalize=False)
        bus.sync_write("Goal_Position", present, normalize=False)
        if execute:
            self._robot.configure()  # torque on: each servo holds where it is

    def read(self) -> Pose:
        obs = self._robot.get_observation()
        return {j: float(obs[f"{j}.pos"]) for j in JOINTS}

    def send(self, pose: Pose) -> None:
        if not self._execute:
            msg = "dry run: the arm is not commanded"
            raise RuntimeError(msg)
        self._robot.send_action({f"{j}.pos": v for j, v in pose.items()})

    def close(self, warning_s: float) -> None:
        if self._execute:
            for left in range(math.ceil(warning_s), 0, -1):
                print(f"releasing torque in {left} s - support the arm", flush=True)
                time.sleep(1.0)
        self._robot.disconnect()
        print("disconnected, torque off", flush=True)


class FakeFollower:
    """A stand-in arm for running the whole loop without hardware: it lags toward commands."""

    def __init__(self, start: Pose, lag: float = 0.5) -> None:
        self._pose = dict(start)
        self._lag = lag
        self.sent: list[Pose] = []

    def read(self) -> Pose:
        return dict(self._pose)

    def send(self, pose: Pose) -> None:
        self.sent.append(dict(pose))
        self._pose = {j: p + (pose[j] - p) * self._lag for j, p in self._pose.items()}

    def close(self, warning_s: float) -> None:
        print("fake arm closed", flush=True)


class StereoCamera:
    """The side-by-side stereo camera on the gripper, as (left, right) BGR frames."""

    def __init__(self, cfg: ArmConfig) -> None:
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        size = (cfg.camera_height, cfg.camera_width)
        # Windows renumbers cameras when one drops off USB and comes back, so a
        # fixed index can land on the laptop's own camera. Every candidate must
        # deliver the stereo frame size, which a single camera does not.
        candidates = range(CAMERA_SCAN) if cfg.camera_index is None else (cfg.camera_index,)
        found: list[str] = []
        for index in candidates:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                found.append(f"{index}: not opened")
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera_height)
            ok, frame = cap.read()
            if ok and frame.shape[:2] == size:
                self._cap = cap
                self.index = index
                break
            got = f"{frame.shape[1]}x{frame.shape[0]}" if ok else "no frame"
            found.append(f"{index}: {got}")
            cap.release()
        else:
            msg = (
                f"no camera gives the {cfg.camera_width}x{cfg.camera_height} side-by-side "
                f"frame ({'; '.join(found)}). Is the 3D USB camera plugged in and listed "
                "in Device Manager?"
            )
            raise RuntimeError(msg)
        self._rotate = cfg.rotate_180
        # Auto-exposure needs tens of frames after opening (scripts/stereo_depth.py).
        for _ in range(45):
            ok, frame = self._cap.read()
            if ok and float(frame.mean()) >= 20.0:
                break
        # A reader thread drains the stream all the time and keeps the newest frame:
        # left unread through a multi-second inference, the stream stalled and the
        # next read failed (2026-12-12), and a drained stream is never stale either.
        self._lock = threading.Lock()
        self._frame: BgrImage | None = None
        self._frame_t = -math.inf
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame, self._frame_t = frame, time.monotonic()
            else:
                time.sleep(0.01)

    def read(self) -> tuple[BgrImage, BgrImage]:
        """The newest frame; fails if none arrived in the last ``CAMERA_STALE_S``."""
        from carma.perception.stereo_depth import split_side_by_side

        deadline = time.monotonic() + CAMERA_STALE_S
        while True:
            with self._lock:
                frame, frame_t = self._frame, self._frame_t
            if frame is not None and time.monotonic() - frame_t <= CAMERA_STALE_S:
                break
            if time.monotonic() > deadline:
                msg = f"camera read failed: no frame for {CAMERA_STALE_S} s"
                raise RuntimeError(msg)
            time.sleep(0.005)
        if self._rotate:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        left, right = split_side_by_side(frame)
        return left, right

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._cap.release()


class StillCamera:
    """A fixed side-by-side image file, for running without the camera."""

    def __init__(self, path: Path) -> None:
        from carma.perception.stereo_depth import split_side_by_side

        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            msg = f"cannot read {path}"
            raise RuntimeError(msg)
        self._pair = split_side_by_side(frame)

    def read(self) -> tuple[BgrImage, BgrImage]:
        return self._pair

    def close(self) -> None:
        pass


# ------------------------------------------------------------------------ the run


def _commit() -> tuple[str, bool]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))


def _paced(rate_hz: float) -> Iterator[None]:
    """Yields once per period, sleeping off whatever time is left."""
    period = 1.0 / rate_hz
    deadline = time.perf_counter()
    while True:
        yield
        deadline += period
        time.sleep(max(0.0, deadline - time.perf_counter()))


def run(
    *,
    policy: Any,
    spec: Any,
    cfg: ArmConfig,
    arm: Follower,
    camera: Any,
    execute: bool,
    instruction: str,
    seconds: float,
    samples: int,
    out: Path,
) -> int:
    """One episode. Returns the number of commands sent (0 in a dry run)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(exist_ok=True)
    log = (out / "steps.jsonl").open("w", encoding="utf-8")
    start_pose = arm.read()
    command = dict(start_pose)
    sent = 0
    print(f"start pose {json.dumps({j: round(v, 1) for j, v in start_pose.items()})}", flush=True)
    t0 = time.monotonic()
    request_index = 0
    last_frame_t = -math.inf
    reason = "episode time up"
    try:
        while time.monotonic() - t0 < seconds:
            left, right = camera.read()
            state = arm.read()
            request = ActRequest(
                image=encode_image(left),
                image_right=encode_image(right),
                instruction=instruction,
                pose=(0.0, 0.0, 0.0),
                t=time.monotonic() - t0,
                stage="real_arm",
                seed=request_index,
                samples=samples,
                arm_state=state_in_rad(spec.joints, state),
            )
            reply = policy.act(request)
            if reply.inference_s > cfg.inference_timeout_s:
                reason = f"inference took {reply.inference_s:.2f} s"
                break
            targets = chunk_in_units(spec.joints, reply.arm.joints, reply.arm.positions_rad)
            if time.monotonic() - last_frame_t >= 1.0:
                cv2.imwrite(str(out / "frames" / f"{request_index:04d}_left.jpg"), left)
                last_frame_t = time.monotonic()
            pacer = _paced(cfg.rate_hz)
            for row, target in enumerate(targets):
                next(pacer)
                command = step_toward(
                    command if execute else state, target, cfg.max_step, cfg.limits
                )
                if execute:
                    arm.send(command)
                    sent += 1
                record = {
                    "request": request_index,
                    "row": row,
                    "t": round(time.monotonic() - t0, 4),
                    "state": state if row == 0 else None,
                    "target": target,
                    "command": command,
                    "sent": execute,
                    "inference_s": round(reply.inference_s, 4) if row == 0 else None,
                    "uncertainty": reply.uncertainty if row == 0 else None,
                }
                log.write(json.dumps(record) + "\n")
                if not execute:
                    break  # a dry run only predicts; the next request reads the new pose
            gap = {j: round(targets[0][j] - state[j], 1) for j in JOINTS}
            print(
                f"[{time.monotonic() - t0:5.1f} s] request {request_index}: "
                f"{reply.inference_s:.2f} s, first target minus pose {json.dumps(gap)}",
                flush=True,
            )
            request_index += 1
    except KeyboardInterrupt:
        reason = "stopped with Ctrl+C"
    except RuntimeError as exc:  # a failed camera or servo read: stop, return, re-raise
        reason = str(exc)
        raise
    finally:
        log.close()
        print(f"run ended: {reason}", flush=True)
        if execute and sent:
            print("returning to the start pose", flush=True)
            steps = max(1, round(cfg.return_s * cfg.rate_hz))
            pacer = _paced(cfg.rate_hz)
            for pose in min_jerk_path(command, start_pose, steps):
                next(pacer)
                command = step_toward(command, pose, cfg.max_step, cfg.limits)
                arm.send(command)
            # Let the caps finish the approach if the path was faster than them.
            for _ in range(round(cfg.rate_hz)):
                next(pacer)
                command = step_toward(command, start_pose, cfg.max_step, cfg.limits)
                arm.send(command)
    return sent


def main() -> int:
    """Parse arguments, load the policy, connect the arm and run one episode."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--spec", type=Path, required=True, help="configs/arm_policy/<model>.yaml")
    parser.add_argument("--arm-config", type=Path, default=DEFAULT_ARM_CONFIG)
    parser.add_argument("--execute", action="store_true", help="move the arm (default: dry run)")
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument(
        "--seconds", type=float, default=None, help="default: the config's episode_s"
    )
    parser.add_argument(
        "--samples", type=int, default=1, help="chunks per request (spread = uncertainty)"
    )
    parser.add_argument("--fake-arm", action="store_true", help="a simulated arm, no hardware")
    parser.add_argument(
        "--still", type=Path, default=None, help="a side-by-side image instead of the camera"
    )
    parser.add_argument(
        "--device", default="cuda", help="torch device for the policy (cpu when the GPU is busy)"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/real_arm"))
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    from arm_policy import LeRobotArmPolicy, load_spec

    cfg = load_arm_config(args.arm_config)
    spec = load_spec(args.spec)
    if tuple(spec.joint_names) != JOINTS:
        msg = f"spec joints {spec.joint_names} are not the follower's {JOINTS}"
        raise SystemExit(msg)
    print(f"loading {spec.kind} from {spec.checkpoint} ...", flush=True)
    policy = LeRobotArmPolicy(spec, device=args.device)

    camera: StereoCamera | StillCamera
    if args.still:
        camera = StillCamera(args.still)
        camera_label = f"still image {args.still.as_posix()}"
    else:
        camera = StereoCamera(cfg)
        camera_label = f"camera {camera.index}"
        print(f"stereo camera on index {camera.index}", flush=True)
    if args.fake_arm:
        arm: Follower = FakeFollower({j: 0.0 for j in JOINTS} | {"gripper": 10.0})
    else:
        mode = (
            "EXECUTE: the arm will move" if args.execute else "DRY RUN: torque off, the arm is limp"
        )
        print(f"connecting {cfg.port} as {cfg.robot_id} - {mode}", flush=True)
        arm = LeRobotFollower(cfg, execute=args.execute)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out / f"{stamp}_{spec.kind}{'_execute' if args.execute else '_dry'}"
    out.mkdir(parents=True, exist_ok=True)
    commit, dirty = _commit()
    header = {
        "spec": str(args.spec.as_posix()),
        "kind": spec.kind,
        "model_id": spec.model_id,
        "model_revision": spec.model_revision,
        "arm_config": str(args.arm_config.as_posix()),
        "arm": {**cfg.__dict__, "limits": dict(cfg.limits)},
        "execute": args.execute,
        "fake_arm": args.fake_arm,
        "camera": camera_label,
        "device": args.device,
        "instruction": args.instruction,
        "samples": args.samples,
        "commit": commit,
        "dirty": dirty,
    }
    (out / "header.json").write_text(json.dumps(header, indent=2) + "\n", encoding="utf-8")
    try:
        sent = run(
            policy=policy,
            spec=spec,
            cfg=cfg,
            arm=arm,
            camera=camera,
            execute=args.execute,
            instruction=args.instruction,
            seconds=args.seconds if args.seconds is not None else cfg.episode_s,
            samples=args.samples,
            out=out,
        )
    finally:
        arm.close(cfg.release_warning_s)
        camera.close()
    print(f"{sent} commands sent; log in {out.as_posix()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
