"""The pick dataset builder declares the red-cube checkpoints' features."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("bpd", _ROOT / "training/build_pick_dataset.py")
assert _SPEC is not None and _SPEC.loader is not None
bpd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bpd)


def test_features_match_the_checkpoint_inputs() -> None:
    feats = bpd._features(480, 640)
    assert feats["observation.images.gripper"]["shape"] == (480, 640, 3)
    assert feats["observation.images.top"]["shape"] == (480, 640, 3)
    assert feats["observation.state"]["shape"] == (6,)
    assert feats["action"]["shape"] == (6,)
    assert feats["action"]["names"][5] == "gripper.pos"
    assert bpd.FPS == 30


def test_fps_matches_the_policy_spec() -> None:
    spec = (_ROOT / "configs/arm_policy/svla_so101_red_cube.yaml").read_text(encoding="utf-8")
    assert "fps: 30.0" in spec
    assert json.dumps(bpd.CAMERAS) == json.dumps(("gripper", "top"))
