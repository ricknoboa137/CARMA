"""Stereo SLAM on the head camera: localise the platform in the simulated world.

    ros2 launch carma_sim row_crop.launch.py arm:=true pick_scene:=true   # first
    ros2 launch carma_sim slam.launch.py                                   # then
    ros2 launch carma_sim slam.launch.py localization:=true                # reuse a map

RTAB-Map (BSD-3-Clause) runs stereo visual odometry on the head camera pair
and builds a map with loop closure. It publishes ``map -> odom -> base_link``
on TF, the platform's pose in the map on ``/carma/slam/pose`` (via
``rtabmap``'s ``localization_pose``) and the visual odometry on
``/carma/slam/odom``. Nothing here commands the vehicle.

``stereo_info_relay`` pairs the two eyes by stamp and gives them the stereo
calibration RTAB-Map needs (see its docstring). The static transforms put the
eyes where ``models/carma_ugv/model.sdf`` puts them: ``camera_link`` at
(0.60, 0, 0.55) from ``base_link``, pitched 0.15 rad down, eyes 0.06 m either
side; the optical frames are the usual z-forward, x-right, y-down.

The database is kept in ``~/.ros/carma_slam.db``. ``localization:=true`` loads
it without adding to it.
"""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

_BASELINE_M = 0.12
_OPTICAL = ["--roll", "-1.5707963", "--pitch", "0", "--yaw", "-1.5707963"]


def _static(parent: str, child: str, xyz: tuple[float, float, float], rpy: list[str]) -> Node:
    return Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name=f"tf_{child}",
        arguments=[
            "--x",
            str(xyz[0]),
            "--y",
            str(xyz[1]),
            "--z",
            str(xyz[2]),
            *rpy,
            "--frame-id",
            parent,
            "--child-frame-id",
            child,
        ],
        parameters=[{"use_sim_time": True}],
    )


def generate_launch_description() -> LaunchDescription:
    """Start the stereo relay, the camera transforms, stereo odometry and RTAB-Map."""
    localization = LaunchConfiguration("localization")
    common = {
        "use_sim_time": True,
        "frame_id": "base_link",
        "subscribe_stereo": True,
        "subscribe_depth": False,
        "approx_sync": False,
        "database_path": "~/.ros/carma_slam.db",
    }
    remaps = [
        ("left/image_rect", "/carma/slam/stereo/left/image_rect"),
        ("right/image_rect", "/carma/slam/stereo/right/image_rect"),
        ("left/camera_info", "/carma/slam/stereo/left/camera_info"),
        ("right/camera_info", "/carma/slam/stereo/right/camera_info"),
        ("odom", "/carma/slam/odom"),
        ("localization_pose", "/carma/slam/pose"),
    ]
    rtabmap_params = {
        **common,
        "Mem/IncrementalMemory": "true",
        "Rtabmap/DetectionRate": "2",
        "Grid/FromDepth": "true",
    }
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "localization",
                default_value="false",
                description="Localise in the saved map instead of extending it.",
            ),
            Node(
                package="carma_sim",
                executable="stereo_info_relay.py",
                name="carma_stereo_info_relay",
                parameters=[{"use_sim_time": True, "baseline_m": _BASELINE_M}],
            ),
            _static("base_link", "camera_link", (0.60, 0.0, 0.55), ["--pitch", "0.15"]),
            _static("camera_link", "carma_stereo_left", (0.0, 0.06, 0.0), []),
            _static("camera_link", "carma_stereo_right", (0.0, -0.06, 0.0), []),
            _static("carma_stereo_left", "carma_stereo_left_optical", (0.0, 0.0, 0.0), _OPTICAL),
            _static("carma_stereo_right", "carma_stereo_right_optical", (0.0, 0.0, 0.0), _OPTICAL),
            Node(
                package="rtabmap_odom",
                executable="stereo_odometry",
                name="carma_stereo_odometry",
                parameters=[{**common, "publish_tf": True}],
                remappings=remaps,
            ),
            Node(
                package="rtabmap_slam",
                executable="rtabmap",
                name="carma_rtabmap",
                parameters=[rtabmap_params],
                remappings=remaps,
                arguments=["--delete_db_on_start"],
                condition=UnlessCondition(localization),
            ),
            Node(
                package="rtabmap_slam",
                executable="rtabmap",
                name="carma_rtabmap",
                parameters=[{**rtabmap_params, "Mem/IncrementalMemory": "false"}],
                remappings=remaps,
                condition=IfCondition(localization),
            ),
        ]
    )
