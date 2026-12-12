"""The real-arm runner keeps the SO-101 inside its limits, whatever the policy says.

``scripts/run_real_arm.py`` drives the physical follower. Its safety rests on a
few pure functions and on the order things happen in the run loop, all checked
here with a stand-in arm and a stand-in policy: no hardware, no LeRobot, no GPU.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SPECS = sorted((_ROOT / "configs" / "arm_policy").glob("*.yaml"))


def _load(name: str) -> ModuleType:
    path = _ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    return _load("run_real_arm")


@pytest.fixture(scope="module")
def arm_policy() -> ModuleType:
    return _load("arm_policy")


@pytest.fixture(scope="module")
def cfg(runner: ModuleType) -> Any:
    return runner.load_arm_config(_ROOT / "configs" / "real_arm" / "carma_follower.yaml")


def test_the_follower_config_is_valid_and_conservative(cfg: Any, runner: ModuleType) -> None:
    assert cfg.port and cfg.robot_id == "carma_follower"
    assert sorted(cfg.limits) == sorted(runner.JOINTS)
    assert 0 < cfg.max_step <= 5.0, "keep the per-command step small"
    assert cfg.rate_hz == 30.0, "the checkpoints' training rate"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_step", 0.0),
        ("max_step", 25.0),
        ("limits", {"shoulder_pan": (-120.0, 0.0)}),
        ("rate_hz", 0.0),
    ],
)
def test_an_unsafe_config_is_rejected(cfg: Any, field: str, value: Any) -> None:
    if field == "limits":
        value = {**cfg.limits, **value}
    with pytest.raises(ValueError):
        dataclasses.replace(cfg, **{field: value})


def test_a_step_moves_each_joint_at_most_max_step_and_stays_in_limits(runner: ModuleType) -> None:
    limits = {"a": (-10.0, 10.0), "b": (0.0, 5.0), "c": (-1.0, 1.0)}
    previous = {"a": 0.0, "b": 4.0, "c": 0.5}
    out = runner.step_toward(previous, {"a": 50.0, "b": 4.5}, 3.0, limits)
    assert out == {"a": 3.0, "b": 4.5, "c": 0.5}  # capped; reached; held
    out = runner.step_toward({"a": 9.0, "b": 4.9, "c": 0.0}, {"a": 50.0, "b": 9.0}, 3.0, limits)
    assert out == {"a": 10.0, "b": 5.0, "c": 0.0}  # clamped at the limits


def test_the_return_path_ends_at_the_start_without_overshoot(runner: ModuleType) -> None:
    start, goal = {"a": 40.0}, {"a": -20.0}
    path = runner.min_jerk_path(start, goal, 90)
    values = [p["a"] for p in path]
    assert values[-1] == pytest.approx(-20.0)
    assert all(x >= y for x, y in zip([40.0, *values], values, strict=False))
    assert min(values) >= -20.0 - 1e-9


@pytest.mark.parametrize("spec_path", _SPECS, ids=lambda p: p.stem)
def test_units_round_trip_exactly_for_every_spec(
    runner: ModuleType, arm_policy: ModuleType, spec_path: Path
) -> None:
    """Measured pose -> radians -> policy -> radians -> commands: nothing is lost on the way."""
    spec = arm_policy.load_spec(spec_path)
    assert tuple(spec.joint_names) == runner.JOINTS
    pose = dict(zip(runner.JOINTS, (-73.0, 12.5, 88.0, -40.0, 3.0, 61.0), strict=True))
    names, rads = zip(*runner.state_in_rad(spec.joints, pose), strict=True)
    back = runner.chunk_in_units(spec.joints, names, [rads])[0]
    assert back == pytest.approx(pose, abs=1e-9)


def _reply(targets_rad: list[list[float]], joints: tuple[str, ...]) -> SimpleNamespace:
    return SimpleNamespace(
        inference_s=0.01,
        uncertainty=0.5,
        arm=SimpleNamespace(joints=joints, positions_rad=targets_rad),
    )


class _Policy:
    """Always asks every joint to go far past its range."""

    def __init__(self, spec: Any, runner: ModuleType) -> None:
        far = {j: (150.0 if j != "gripper" else 140.0) for j in runner.JOINTS}
        names, rads = zip(*runner.state_in_rad(spec.joints, far), strict=True)
        self._reply = _reply([list(rads)] * 5, names)
        self.requests: list[Any] = []

    def act(self, request: Any) -> SimpleNamespace:
        self.requests.append(request)
        return self._reply


class _Camera:
    def read(self) -> tuple[np.ndarray, np.ndarray]:
        image = np.full((48, 64, 3), 90, dtype=np.uint8)
        return image, image

    def close(self) -> None:
        pass


def _episode(
    runner: ModuleType, arm_policy: ModuleType, cfg: Any, tmp_path: Path, execute: bool
) -> tuple[Any, Any, Any]:
    spec = arm_policy.load_spec(_SPECS[0])
    fast = dataclasses.replace(cfg, rate_hz=1000.0, return_s=0.2)
    start = {j: 0.0 for j in runner.JOINTS} | {"gripper": 10.0}
    arm = runner.FakeFollower(start)
    policy = _Policy(spec, runner)
    runner.run(
        policy=policy,
        spec=spec,
        cfg=fast,
        arm=arm,
        camera=_Camera(),
        execute=execute,
        instruction="Pick the red cube",
        seconds=0.05,
        samples=1,
        out=tmp_path,
    )
    return fast, arm, policy


def test_executed_commands_never_jump_and_never_leave_the_limits(
    runner: ModuleType, arm_policy: ModuleType, cfg: Any, tmp_path: Path
) -> None:
    fast, arm, policy = _episode(runner, arm_policy, cfg, tmp_path, execute=True)
    assert arm.sent, "the arm was commanded"
    start = {j: 0.0 for j in runner.JOINTS} | {"gripper": 10.0}
    previous = start
    for command in arm.sent:
        for joint, value in command.items():
            low, high = fast.limits[joint]
            assert low <= value <= high, joint
            assert abs(value - previous[joint]) <= fast.max_step + 1e-9, joint
        previous = command
    assert arm.sent[-1] == pytest.approx(start), "the arm went back to where it started"
    assert policy.requests[0].instruction == "Pick the red cube"
    assert dict(policy.requests[0].arm_state)  # the measured pose went to the policy


def test_a_dry_run_sends_nothing_and_logs_every_prediction(
    runner: ModuleType, arm_policy: ModuleType, cfg: Any, tmp_path: Path
) -> None:
    _, arm, policy = _episode(runner, arm_policy, cfg, tmp_path, execute=False)
    assert arm.sent == []
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert len(rows) == len(policy.requests) > 0
    assert all(row["sent"] is False and row["state"] for row in rows)


class _Bus:
    """Records every call LeRobotFollower makes on the motor bus, in order."""

    def __init__(self, log: list[str], calibrated: bool) -> None:
        self._log = log
        self.is_calibrated = calibrated

    def connect(self) -> None:
        self._log.append("connect")

    def disable_torque(self) -> None:
        self._log.append("torque off")

    def sync_read(self, name: str, *, normalize: bool) -> dict[str, int]:
        self._log.append(f"read {name} normalize={normalize}")
        return {"shoulder_pan": 2047}

    def sync_write(self, name: str, values: dict[str, int], *, normalize: bool) -> None:
        self._log.append(f"write {name} {values} normalize={normalize}")

    def disconnect(self, disable_torque: bool) -> None:
        self._log.append(f"disconnect torque_off={disable_torque}")


def _fake_lerobot(monkeypatch: pytest.MonkeyPatch, log: list[str], calibrated: bool = True) -> None:
    class Robot:
        def __init__(self, config: Any) -> None:
            self.calibration = {"shoulder_pan": object()}
            self.bus = _Bus(log, calibrated)

        def connect(self, calibrate: bool = True) -> None:  # must not be used
            log.append("robot.connect")

        def configure(self) -> None:
            log.append("configure (torque on)")

    for name, attrs in {
        "lerobot.robots.so_follower.config_so_follower": {
            "SOFollowerRobotConfig": lambda **kw: SimpleNamespace(**kw)
        },
        "lerobot.robots.so_follower.so_follower": {"SOFollower": Robot},
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))


@pytest.mark.parametrize("execute", [False, True])
def test_the_arm_cannot_jump_to_a_stale_goal_when_it_connects(
    runner: ModuleType, cfg: Any, monkeypatch: pytest.MonkeyPatch, execute: bool
) -> None:
    log: list[str] = []
    _fake_lerobot(monkeypatch, log)
    runner.LeRobotFollower(cfg, execute=execute)
    sync = [
        "connect",
        "torque off",
        "read Present_Position normalize=False",
        "write Goal_Position {'shoulder_pan': 2047} normalize=False",
    ]
    # The goal is the present position before any torque; a dry run never turns it on.
    assert log == sync + (["configure (torque on)"] if execute else [])


def test_a_calibration_mismatch_stops_before_any_torque(
    runner: ModuleType, cfg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    log: list[str] = []
    _fake_lerobot(monkeypatch, log, calibrated=False)
    with pytest.raises(RuntimeError, match="recalibrate"):
        runner.LeRobotFollower(cfg, execute=True)
    assert log == ["connect", "torque off", "disconnect torque_off=True"]


class _Capture:
    """A cv2.VideoCapture stand-in: each index gives one fixed frame size, or nothing."""

    sizes: ClassVar[dict[int, tuple[int, int] | None]] = {}
    released: ClassVar[list[int]] = []

    def __init__(self, index: int, backend: int) -> None:
        self.index = index
        self._size = self.sizes.get(index)

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV's name
        return self._size is not None

    def set(self, prop: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._size is None:
            return False, None
        return True, np.full((*self._size, 3), 90, dtype=np.uint8)

    def release(self) -> None:
        self.released.append(self.index)


def test_auto_picks_the_camera_that_gives_the_stereo_frame(
    runner: ModuleType, cfg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Index 0 is the laptop's camera, 1 is missing, 2 is the stereo pair.
    _Capture.sizes = {0: (720, 1280), 2: (cfg.camera_height, cfg.camera_width)}
    _Capture.released = []
    monkeypatch.setattr(runner.cv2, "VideoCapture", _Capture)
    camera = runner.StereoCamera(dataclasses.replace(cfg, camera_index=None))
    assert camera.index == 2
    assert _Capture.released == [0]
    left, right = camera.read()
    assert left.shape == right.shape == (cfg.camera_height, cfg.camera_width // 2, 3)


def test_a_fixed_index_on_the_wrong_camera_is_refused(
    runner: ModuleType, cfg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _Capture.sizes = {0: (720, 1280)}
    monkeypatch.setattr(runner.cv2, "VideoCapture", _Capture)
    with pytest.raises(RuntimeError, match=r"0: 1280x720"):
        runner.StereoCamera(dataclasses.replace(cfg, camera_index=0))


def test_the_follower_config_finds_the_camera_by_its_frame(cfg: Any) -> None:
    assert cfg.camera_index is None, "index: auto survives the camera being renumbered"
    assert (cfg.camera_width, cfg.camera_height) == (1280, 480), "the calibration's size"
