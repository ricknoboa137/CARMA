#!/usr/bin/env python3
"""Give the simulated head stereo pair what a stereo SLAM node needs.

Gazebo publishes each eye as an independent camera: both ``camera_info``
messages carry a projection with ``Tx = 0`` and the images carry Gazebo's
scoped frame names. RTAB-Map's stereo odometry reads the baseline from the
right eye's ``P[3] = -fx * baseline`` and looks the camera up in TF, so this
node republishes, for the left and right eye together:

- the images (``bgr8``, from ``bgr_relay``) restamped onto one shared stamp and
  onto the optical frames ``carma_stereo_{left,right}_optical``, and
- their ``camera_info`` with those frames and the right eye's ``Tx`` set from
  ``baseline_m``.

The pair is matched on Gazebo's own stamps, so a left frame is only ever sent
with the right frame rendered at the same simulated instant. The images are
already rectified: Gazebo's cameras have no distortion and identical
intrinsics.

Simulation only. On the robot the stereo driver publishes a calibrated pair.
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

_EYES = ("left", "right")


class StereoInfoRelay(Node):
    """Pair the two eyes by stamp and republish them with a stereo calibration."""

    def __init__(self) -> None:
        super().__init__("carma_stereo_info_relay")
        self._baseline_m = float(self.declare_parameter("baseline_m", 0.12).value)
        src = str(self.declare_parameter("input_prefix", "/carma/stereo").value)
        dst = str(self.declare_parameter("output_prefix", "/carma/slam/stereo").value)
        self._info: dict[str, CameraInfo] = {}
        self._pending: dict[str, Image] = {}
        self._img_pub = {}
        self._info_pub = {}
        for eye in _EYES:
            self.create_subscription(
                CameraInfo, f"{src}/{eye}/camera_info", lambda m, e=eye: self._on_info(e, m), 5
            )
            self.create_subscription(
                Image, f"{src}/{eye}/image_raw", lambda m, e=eye: self._on_image(e, m), 5
            )
            self._img_pub[eye] = self.create_publisher(Image, f"{dst}/{eye}/image_rect", 5)
            self._info_pub[eye] = self.create_publisher(CameraInfo, f"{dst}/{eye}/camera_info", 5)

    def _on_info(self, eye: str, msg: CameraInfo) -> None:
        self._info[eye] = msg

    def _on_image(self, eye: str, msg: Image) -> None:
        self._pending[eye] = msg
        left, right = self._pending.get("left"), self._pending.get("right")
        if left is None or right is None or len(self._info) < 2:
            return
        if (left.header.stamp.sec, left.header.stamp.nanosec) != (
            right.header.stamp.sec,
            right.header.stamp.nanosec,
        ):
            return
        stamp = left.header.stamp
        for e, img in (("left", left), ("right", right)):
            frame = f"carma_stereo_{e}_optical"
            img.header.frame_id = frame
            info = self._info[e]
            info.header.stamp = stamp
            info.header.frame_id = frame
            p = list(info.p)
            p[3] = -p[0] * self._baseline_m if e == "right" else 0.0
            info.p = p
            self._info_pub[e].publish(info)
            self._img_pub[e].publish(img)
        self._pending.clear()


def main() -> None:
    rclpy.init()
    node = StereoInfoRelay()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
