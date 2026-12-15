"""Convert recorded simulated pick-and-place episodes into a LeRobot dataset.

    python training/build_pick_dataset.py --demos assets/pick_demos --out assets/pick_sim_v1

Runs in the ``carma-train`` environment (needs LeRobot). Reads the episode folders
``pick_expert.py --record`` wrote (``ros2_ws/src/carma_sim/scripts``) and produces
the features the SO-101 red-cube checkpoints take, so they fine-tune on it unchanged:

* ``observation.images.gripper``: the arm camera's left eye, HWC RGB uint8. The
  recorder stores BGR, the OpenCV convention; the conversion is here, at the
  boundary, as AGENTS.md section 7 requires.
* ``observation.images.top``: the head camera's left eye, standing in for the
  dataset's fixed top camera (as in ``configs/arm_policy/``).
* ``observation.state``: the six measured joints, in the real follower's LeRobot
  range units (body -100..100, gripper 0..100). ``arm_units.py`` converts them
  from the simulator's radians.
* ``action``: the six commanded joints, in the same units.
* ``task``: the episode's instruction.

Samples are at 30 fps of simulated time. The cameras render at 15 Hz, so each
image spans about two samples. Images are stored as video: about 1.7 M frames as
PNG would be roughly 90 GB.

The split is by episode folder name, taken from ``--split``, a JSON file mapping
"train" and "test" to lists of folder names. Without it, every episode goes in.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

FPS = 30
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CAMERAS = ("gripper", "top")


def _features(height: int, width: int) -> dict[str, dict[str, object]]:
    names = [f"{j}.pos" for j in JOINTS]
    feats: dict[str, dict[str, object]] = {
        f"observation.images.{cam}": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        }
        for cam in CAMERAS
    }
    feats["observation.state"] = {"dtype": "float32", "shape": (6,), "names": names}
    feats["action"] = {"dtype": "float32", "shape": (6,), "names": names}
    return feats


def convert(
    demos: Path, out: Path, repo_id: str, episodes: list[str] | None = None
) -> tuple[int, int]:
    """Write the dataset; returns (episodes, frames)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    names = (
        episodes
        if episodes is not None
        else sorted(p.name for p in demos.iterdir() if (p / "data.npz").exists())
    )
    if not names:
        raise ValueError(f"no recorded episodes in {demos}")
    first = cv2.imread(str(demos / names[0] / "gripper_0000.jpg"))
    if first is None:
        raise FileNotFoundError(f"no frames in {demos / names[0]}")
    height, width = first.shape[:2]
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=FPS,
        features=_features(height, width),
        root=out,
        robot_type="so101_follower",
        use_videos=True,
    )
    frames = 0
    for name in names:
        folder = demos / name
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta.get("fps", FPS) != FPS:
            raise ValueError(f"{name} was recorded at {meta.get('fps')} fps, not {FPS}")
        data = np.load(folder / "data.npz")
        cache: dict[tuple[str, int], np.ndarray] = {}
        for i in range(len(data["t"])):
            frame: dict[str, object] = {
                "observation.state": data["state"][i].astype(np.float32),
                "action": data["action"][i].astype(np.float32),
                "task": meta["task"],
            }
            for cam in CAMERAS:
                idx = int(data[f"{cam}_frame"][i])
                key = (cam, idx)
                if key not in cache:
                    bgr = cv2.imread(str(folder / f"{cam}_{idx:04d}.jpg"))
                    if bgr is None:
                        raise FileNotFoundError(f"missing {cam} frame {idx} of {name}")
                    cache = {k: v for k, v in cache.items() if k[0] != cam}
                    cache[key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frame[f"observation.images.{cam}"] = cache[key]
            dataset.add_frame(frame)
            frames += 1
        dataset.save_episode()
    dataset.finalize()
    return len(names), frames


def main() -> int:
    """Convert and report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo-id", default="carma/pick_sim_v1")
    parser.add_argument("--split", type=Path, default=None, help="JSON {train: [...], test: [...]}")
    parser.add_argument("--part", choices=("train", "test"), default="train")
    args = parser.parse_args()
    names = None
    if args.split is not None:
        names = json.loads(args.split.read_text(encoding="utf-8"))[args.part]
    episodes, frames = convert(args.demos, args.out, args.repo_id, names)
    print(f"{episodes} episodes, {frames} frames -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
