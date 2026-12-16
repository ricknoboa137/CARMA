"""Where the SO-101 can grasp facing down: the workspace study behind docs/kinematics.md.

    python scripts/kinematics_study.py --out <folder>          # PYTHONPATH=src

For each height in the arm's base frame, a grid of positions is tried with
:func:`carma.kinematics.so101.solve_down` (jaws across the line from the base,
NTUST's arrangement), and the reachable ones are recorded. Writes
``workspace.json`` (every point, plus a summary per height) and, if matplotlib
is installed, one figure per height. Deterministic: the IK is.

The heights cover the real platform (CAD Rev M, deck 0.198 m above the ground)
and a bench test with the arm on a table: a 20 mm cube's centre on the ground is
0.188 m below the base, on the bench 0.010 m above it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from carma.kinematics import platform, so101
from carma.types import KinematicsError

_STEP_M = 0.01
_X = np.round(np.arange(-0.10, 0.46, _STEP_M), 3)
_Y = np.round(np.arange(-0.40, 0.41, _STEP_M), 3)
# name -> grasp height in the arm base frame, metres
_HEIGHTS = {
    "ground_real_platform_cube20": -(platform.REAL_REV_M.arm_base_m[2] - 0.010),
    "ground_gazebo_cube20": -(platform.GAZEBO.arm_base_m[2] - 0.010),
    "low_-0.10": -0.10,
    "low_-0.05": -0.05,
    "bench_cube20": 0.010,
    "high_+0.05": 0.05,
    "high_+0.10": 0.10,
}


def _summary(points: list[dict[str, float]]) -> dict[str, float | None]:
    if not points:
        return {"count": 0, "area_m2": 0.0}
    xy = np.array([[p["x"], p["y"]] for p in points])
    radius = np.hypot(xy[:, 0] - 0.0388353, xy[:, 1])
    ahead = xy[np.abs(xy[:, 1]) < 1e-9]
    return {
        "count": len(points),
        "area_m2": round(len(points) * _STEP_M**2, 4),
        "radius_min_m": round(float(radius.min()), 3),
        "radius_max_m": round(float(radius.max()), 3),
        "straight_ahead_x_min_m": round(float(ahead[:, 0].min()), 3) if len(ahead) else None,
        "straight_ahead_x_max_m": round(float(ahead[:, 0].max()), 3) if len(ahead) else None,
        "bearing_max_deg": round(
            float(np.degrees(np.abs(np.arctan2(xy[:, 1], xy[:, 0])).max())), 1
        ),
    }


def main() -> int:
    """Run the grid for every height and write the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, object]] = {}
    for name, z in _HEIGHTS.items():
        started = time.perf_counter()
        points = []
        for x in _X:
            for y in _Y:
                try:
                    s = so101.solve_down((float(x), float(y), z))
                except KinematicsError:
                    continue
                points.append(
                    {
                        "x": float(x),
                        "y": float(y),
                        **dict(zip(so101.ARM_JOINTS, s.joints_rad, strict=True)),
                    }
                )
        results[name] = {"z_m": round(z, 4), "summary": _summary(points), "points": points}
        print(f"{name} (z {z:+.3f} m): {_summary(points)} in {time.perf_counter() - started:.0f} s")

    (args.out / "workspace.json").write_text(json.dumps(results, indent=1) + "\n")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no figures")
        return 0
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
    for ax, (name, data) in zip(axes.flat, results.items(), strict=False):
        pts = data["points"]
        assert isinstance(pts, list)
        ax.scatter([p["x"] for p in pts], [p["y"] for p in pts], s=6, c="#1f6f8b")
        ax.plot([0.0388353], [0.0], "k+", ms=10)
        ax.set_title(f"{name}\nz = {data['z_m']} m", fontsize=9)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    axes.flat[-1].axis("off")
    fig.suptitle("SO-101 gripper-down reach (base frame, top view; + = pan axis)")
    fig.tight_layout()
    fig.savefig(args.out / "workspace_down.png", dpi=130)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
