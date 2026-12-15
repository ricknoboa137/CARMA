"""The ChArUco tool recovers a known camera from rendered views of its board."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "charuco", Path(__file__).resolve().parents[1] / "scripts" / "charuco.py"
)
assert _SPEC is not None and _SPEC.loader is not None
charuco = importlib.util.module_from_spec(_SPEC)
sys.modules["charuco"] = charuco
_SPEC.loader.exec_module(charuco)

_K = np.array([[600.0, 0, 640], [0, 600.0, 360], [0, 0, 1]])
_SIZE = (1280, 720)


def _render(spec: object, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Project the board texture through a pinhole camera with no distortion."""
    board = charuco.make_board(spec)
    px_per_m = 4000
    w_m = spec.squares_x * spec.square_m  # type: ignore[attr-defined]
    h_m = spec.squares_y * spec.square_m  # type: ignore[attr-defined]
    tex = board.generateImage((round(w_m * px_per_m), round(h_m * px_per_m)), marginSize=0)
    corners_m = np.array([[0, 0, 0], [w_m, 0, 0], [w_m, h_m, 0], [0, h_m, 0]], float)
    img_pts, _ = cv2.projectPoints(corners_m, rvec, tvec, _K, None)
    src = np.array(
        [[0, 0], [tex.shape[1], 0], [tex.shape[1], tex.shape[0]], [0, tex.shape[0]]], np.float32
    )
    h = cv2.getPerspectiveTransform(src, img_pts.reshape(4, 2).astype(np.float32))
    out = cv2.warpPerspective(tex, h, _SIZE, borderValue=128)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def test_board_pdf_is_written_at_true_scale(tmp_path: Path) -> None:
    charuco.cmd_board(charuco.PRESETS["a4"], tmp_path)
    pdf = (tmp_path / "charuco_a4.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    # 270 mm board = 765.354 pt drawn on a 297 mm = 841.890 pt page.
    assert b"765.354 0 0 510.236" in pdf
    assert b"/MediaBox [0 0 841.890 595.276]" in pdf


def test_intrinsics_and_extrinsic_recover_the_camera(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = charuco.PRESETS["a3"]
    rng = np.random.default_rng(0)
    shots = tmp_path / "shots"
    shots.mkdir()
    for n in range(12):
        rvec = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), 0.0])
        tvec = np.array([-0.19 + rng.uniform(-0.1, 0.1), -0.14 + rng.uniform(-0.1, 0.1), 0.7])
        cv2.imwrite(str(shots / f"{n:02d}.png"), _render(spec, rvec, tvec))
    calib = tmp_path / "k.json"
    charuco.cmd_intrinsics(spec, shots, calib)
    k = np.array(json.loads(calib.read_text())["K"])
    assert abs(k[0, 0] - 600) < 6 and abs(k[0, 2] - 640) < 6

    # Camera 0.8 m above base_link origin looking straight down, optical x along -y_base.
    # Board origin at (1.0, 0.2) on the ground, board x along base x.
    r_base_opt = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)
    t_base_cam = np.array([0.9, 0.06, 0.8])
    r_base_board = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    t_base_board = np.array([0.8, 0.2, 0.0])
    r_cam_board = r_base_opt.T @ r_base_board
    t_cam_board = r_base_opt.T @ (t_base_board - t_base_cam)
    img = tmp_path / "ground.png"
    cv2.imwrite(str(img), _render(spec, cv2.Rodrigues(r_cam_board)[0].ravel(), t_cam_board))
    capsys.readouterr()
    charuco.cmd_extrinsic(spec, img, calib, [0.8, 0.2], 0.0)
    line = capsys.readouterr().out.splitlines()[-1]
    xyz = [float(v) for v in line.split("xyz")[1].split("rpy")[0].split()]
    rpy = [float(v) for v in line.split("rpy")[1].split()]
    assert np.allclose(xyz, t_base_cam, atol=0.01)
    assert abs(rpy[1] - np.pi / 2) < 0.02  # pitched straight down
