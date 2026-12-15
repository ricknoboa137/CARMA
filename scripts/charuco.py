#!/usr/bin/env python3
"""ChArUco calibration target for the robot's head camera, and the calibration itself.

Make the printable board (a PDF at true scale, plus its spec as JSON):

    python scripts/charuco.py board --preset a3 --out assets/calibration

Intrinsics from a folder of photos of the board (15-30 views, tilted, all
corners of the frame covered):

    python scripts/charuco.py intrinsics --preset a3 --images shots/ --out head_intrinsics.json

Head-camera mounting (camera pose in ``base_link``) from one photo of the
board lying flat on the ground ahead of the robot, at a tape-measured pose:

    python scripts/charuco.py extrinsic --preset a3 --image board.png \
        --intrinsics head_intrinsics.json --board-xy 1.20 -0.21 --board-yaw 0

A RealSense ships with factory intrinsics; run ``intrinsics`` anyway to check
them (RMS reprojection error under 0.5 px means they are fine) and use
``extrinsic`` to place the camera on the robot. Images are BGR files on disk,
so the capture tool does not matter.

Board origin is the board's top-left chessboard corner as printed; board x runs
right along the long side, y down the short side, z into the table. For
``extrinsic`` the board lies flat, printed side up, and ``--board-xy`` is where
that origin corner sits in ``base_link`` (metres), ``--board-yaw`` the angle of
the board's x axis from ``base_link`` x (radians, counter-clockwise from above).
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

_MM_PER_INCH = 25.4
_PT_PER_INCH = 72.0


@dataclass(frozen=True)
class BoardSpec:
    """A ChArUco board and the paper it is printed on. Lengths in metres."""

    name: str
    squares_x: int
    squares_y: int
    square_m: float
    marker_m: float
    dictionary: str
    paper_w_m: float
    paper_h_m: float


PRESETS: dict[str, BoardSpec] = {
    # A3 landscape, 11 x 8 squares of 35 mm: 385 x 280 mm, 17 mm and 8 mm margins.
    "a3": BoardSpec("a3", 11, 8, 0.035, 0.026, "DICT_5X5_100", 0.420, 0.297),
    # A4 landscape, 9 x 6 squares of 30 mm: 270 x 180 mm. For close-range checks.
    "a4": BoardSpec("a4", 9, 6, 0.030, 0.022, "DICT_5X5_100", 0.297, 0.210),
}


def make_board(spec: BoardSpec) -> cv2.aruco.CharucoBoard:
    """The OpenCV board for a spec."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
    return cv2.aruco.CharucoBoard(
        (spec.squares_x, spec.squares_y), spec.square_m, spec.marker_m, dictionary
    )


def _pdf_page(
    gray: np.ndarray,
    page_w_pt: float,
    page_h_pt: float,
    img_w_pt: float,
    img_h_pt: float,
    caption: str,
) -> bytes:
    """One-page PDF with a greyscale image centred at an exact physical size."""
    h, w = gray.shape
    x0 = (page_w_pt - img_w_pt) / 2
    y0 = (page_h_pt - img_h_pt) / 2
    # 100 mm scale bar under the board, to check the printer kept true scale.
    bar_pt = 100 / _MM_PER_INCH * _PT_PER_INCH
    by = max(y0 - 14, 6)
    content = (
        f"q {img_w_pt:.3f} 0 0 {img_h_pt:.3f} {x0:.3f} {y0:.3f} cm /Im0 Do Q\n"
        f"0 g {x0:.3f} {by:.3f} {bar_pt:.3f} 2 re f\n"
        f"BT /F1 7 Tf {x0 + bar_pt + 6:.3f} {by:.3f} Td ({caption}) Tj ET\n"
    ).encode()
    image = zlib.compress(gray.tobytes())
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w_pt:.3f} {page_h_pt:.3f}] "
            "/Resources << /XObject << /Im0 4 0 R >> /Font << /F1 6 0 R >> >> "
            "/Contents 5 0 R >>"
        ).encode(),
        (
            f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} "
            f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode "
            f"/Interpolate false /Length {len(image)} >>\nstream\n"
        ).encode()
        + image
        + b"\nendstream",
        f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def cmd_board(spec: BoardSpec, out: Path) -> None:
    """Write the board as a true-scale PDF, a PNG preview and its JSON spec."""
    out.mkdir(parents=True, exist_ok=True)
    px_per_m = 20000  # 0.05 mm per pixel: edges stay sharp at any print DPI.
    w_m = spec.squares_x * spec.square_m
    h_m = spec.squares_y * spec.square_m
    gray = make_board(spec).generateImage((round(w_m * px_per_m), round(h_m * px_per_m)))
    to_pt = _PT_PER_INCH / (_MM_PER_INCH / 1000)
    caption = (
        f"CARMA ChArUco {spec.name.upper()}: {spec.squares_x}x{spec.squares_y} squares "
        f"{spec.square_m * 1000:.0f} mm, markers {spec.marker_m * 1000:.0f} mm, "
        f"{spec.dictionary}. Bar = 100 mm. Print at 100% / actual size."
    )
    pdf = _pdf_page(
        gray, spec.paper_w_m * to_pt, spec.paper_h_m * to_pt, w_m * to_pt, h_m * to_pt, caption
    )
    stem = f"charuco_{spec.name}"
    (out / f"{stem}.pdf").write_bytes(pdf)
    cv2.imwrite(
        str(out / f"{stem}_preview.png"),
        cv2.resize(gray, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA),
    )
    (out / f"{stem}.json").write_text(json.dumps(asdict(spec), indent=2) + "\n")
    print(f"wrote {out / stem}.pdf (board {w_m * 1000:.0f} x {h_m * 1000:.0f} mm)")


def _detect(board: cv2.aruco.CharucoBoard, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if ids is None:
        return np.empty((0, 1, 2), np.float32), np.empty((0, 1), np.int32)
    return corners, ids


def cmd_intrinsics(spec: BoardSpec, images: Path, out: Path) -> None:
    """Calibrate intrinsics from photos of the board; writes K, distortion and RMS."""
    board = make_board(spec)
    obj_pts: list[np.ndarray] = []
    img_pts: list[np.ndarray] = []
    size: tuple[int, int] | None = None
    for path in sorted(images.glob("*")):
        image = cv2.imread(str(path))
        if image is None:
            continue
        size = (image.shape[1], image.shape[0])
        corners, ids = _detect(board, image)
        if len(ids) < 8:
            print(f"skip {path.name}: {len(ids)} corners")
            continue
        o, i = board.matchImagePoints(corners, ids)
        obj_pts.append(o)
        img_pts.append(i)
    if size is None or len(obj_pts) < 8:
        raise SystemExit(f"need at least 8 usable views, have {len(obj_pts)}")
    rms, k, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    result = {
        "board": spec.name,
        "views": len(obj_pts),
        "image_size": list(size),
        "rms_px": float(rms),
        "K": k.tolist(),
        "dist": dist.ravel().tolist(),
    }
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(obj_pts)} views, RMS {rms:.3f} px -> {out}")


def cmd_extrinsic(
    spec: BoardSpec, image_path: Path, intrinsics: Path, board_xy: list[float], board_yaw: float
) -> None:
    """Camera pose in base_link from one photo of the board flat on the ground."""
    calib = json.loads(intrinsics.read_text())
    k = np.array(calib["K"], float)
    dist = np.array(calib["dist"], float)
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"cannot read {image_path}")
    board = make_board(spec)
    corners, ids = _detect(board, image)
    if len(ids) < 8:
        raise SystemExit(f"only {len(ids)} corners found")
    o, i = board.matchImagePoints(corners, ids)
    ok, rvec, tvec = cv2.solvePnP(o, i, k, dist)
    if not ok:
        raise SystemExit("solvePnP failed")
    err = cv2.norm(i, cv2.projectPoints(o, rvec, tvec, k, dist)[0], cv2.NORM_L2) / np.sqrt(len(o))
    r_cb, _ = cv2.Rodrigues(rvec)
    t_cam_board = np.eye(4)
    t_cam_board[:3, :3] = r_cb
    t_cam_board[:3, 3] = tvec.ravel()
    # Board frame (x right, y down the page, z into the table) in base_link: z flips to down.
    c, s = np.cos(board_yaw), np.sin(board_yaw)
    t_base_board = np.eye(4)
    t_base_board[:3, :3] = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]], float)
    t_base_board[:3, 3] = [board_xy[0], board_xy[1], 0.0]
    t_base_cam = t_base_board @ np.linalg.inv(t_cam_board)
    r = t_base_cam[:3, :3]
    # Optical frame -> camera_link (x forward, y left, z up) for the URDF-style pose.
    r_link = r @ np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
    yaw = np.arctan2(r_link[1, 0], r_link[0, 0])
    pitch = np.arcsin(-np.clip(r_link[2, 0], -1, 1))
    roll = np.arctan2(r_link[2, 1], r_link[2, 2])
    x, y, z = t_base_cam[:3, 3]
    print(f"{len(o)} corners, reprojection {err:.2f} px")
    print(
        f"camera_link in base_link: xyz {x:.4f} {y:.4f} {z:.4f}  rpy {roll:.4f} {pitch:.4f} "
        f"{yaw:.4f}"
    )


def main(argv: list[str]) -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("board", "intrinsics", "extrinsic"):
        s = sub.add_parser(name)
        s.add_argument("--preset", choices=sorted(PRESETS), default="a3")
        if name == "board":
            s.add_argument("--out", type=Path, default=Path("assets/calibration"))
        elif name == "intrinsics":
            s.add_argument("--images", type=Path, required=True)
            s.add_argument("--out", type=Path, required=True)
        else:
            s.add_argument("--image", type=Path, required=True)
            s.add_argument("--intrinsics", type=Path, required=True)
            s.add_argument("--board-xy", type=float, nargs=2, required=True)
            s.add_argument("--board-yaw", type=float, default=0.0)
    a = p.parse_args(argv)
    spec = PRESETS[a.preset]
    if a.cmd == "board":
        cmd_board(spec, a.out)
    elif a.cmd == "intrinsics":
        cmd_intrinsics(spec, a.images, a.out)
    else:
        cmd_extrinsic(spec, a.image, a.intrinsics, a.board_xy, a.board_yaw)


if __name__ == "__main__":
    main(sys.argv[1:])
