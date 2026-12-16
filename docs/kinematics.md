# Kinematics of the SO-101 and the platform

`carma.kinematics` gives forward and inverse kinematics for our side of the
NTUST collaboration: the SO-101 follower arm (`so101.py`) and the vehicle it
rides on (`platform.py`). It depends on numpy and `carma.types` only, so any
package, script or partner can use it. Everything is in metres and radians.

NTUST's arm and Meta-World both act in **gripper position**: each step is an
(x, y, z) movement of the gripper plus the gripper command, with the gripper
always pointing down. Our arm is commanded in joint angles. This module is the
bridge: a gripper-down position in, joint angles out, and back.

## Frames and joint convention

| Frame | Where |
|---|---|
| arm base | The SO-101's `base_link`: on the base's mounting face, z up, x forward. The pan axis is 38.8 mm ahead of it |
| grasp | The URDF's `gripper_frame_link`, between the jaw tips. z points out along the jaws, x runs across them: the direction they open in |
| chassis | The vehicle: on the ground under the centre of the rear axle, x forward, z up |
| world | Fixed on the ground; a vehicle pose `(x, y, heading)` places the chassis in it |

Joint angles are the **built follower's**: LeRobot's calibrated zero, which the
Gazebo model also uses, and which `ros2_ws/src/carma_sim/scripts/arm_units.py`
converts LeRobot's -100..100 units to and from. They equal the official URDF's
on every joint except `wrist_roll`: at the follower's calibrated zero the jaws
open horizontally, at the URDF's vertically, so follower angle `q` is URDF angle
`q + pi/2` (`so101.WRIST_ROLL_OFFSET_RAD`; `so101.to_urdf` and `from_urdf`
convert). All other numbers are the URDF's, verbatim.

## The arm

```python
from carma.kinematics import so101

grasp = so101.forward(q)            # 4x4 grasp frame in the arm base frame
sol = so101.solve_down((0.22, 0.0, 0.03))        # gripper facing down
sol = so101.solve_down((0.22, 0.0, 0.03), yaw_rad=0.0)   # jaws opening along x
sol = so101.solve_down(next_xyz, seed_rad=sol.joints_rad)  # per-step control
sol.joints_rad   # five arm joints; the gripper joint only opens the jaws
```

**Gripper facing down.** `solve_down` finds the five joint angles that put the
grasp frame at the target with the jaws pointing straight down (within 0.5 deg)
and the position within 0.5 mm, inside the URDF's joint limits. It raises
`KinematicsError` when no such pose exists; `reachable_down` asks without
raising.

**Jaw direction.** NTUST's arm cannot choose it: its gripper turns with its
base joint. Ours can, through `wrist_roll`. By default the jaws open across the
line from the base to the target, which is NTUST's arrangement, so the same
grasp is comparable on both arms; `yaw_rad` sets any other direction. The jaws
open both ways, so a yaw is the same as yaw + pi.

**Solver.** A bounded Levenberg-Marquardt solve from seven fixed starting
postures; the answer for a given target is always the same. Cold, a solve takes
about 22 ms. Given the previous solution as `seed_rad`, it continues from there
and returns the nearest solution in about 2 ms, which is what a gripper-position
controller needs at 30 Hz; a 5 mm step moves no joint more than about 5 deg.

**From gripper position to the real arm.** `solve_down` gives follower radians;
`arm_units.ArmUnits.to_real` turns them into the LeRobot units
`scripts/run_real_arm.py` sends, with the follower's own calibration. A
Meta-World-style action (dx, dy, dz, gripper) becomes: add (dx, dy, dz) times
the action scale to the current grasp position, solve down from the current
joints, send.

## The platform

```python
from carma.kinematics import platform

geo = platform.REAL_REV_M            # or platform.GAZEBO
pose = (x, y, heading)               # vehicle in the world
platform.world_to_arm(point, geo, pose)          # a world point in the arm frame
platform.solve_down_in_world(point, geo, pose)   # whole robot: world point -> joints
platform.vehicle_pose_for_grasp(point, geo, heading)   # where to stop to grasp it
platform.step(geo, pose, speed, steer, dt)       # drive forward kinematics
platform.steer_for_curvature(geo, kappa)         # drive inverse kinematics
```

Two bodies, because the simulated one is not the built one:

| | `REAL_REV_M` (CAD Rev M) | `GAZEBO` (simulation) |
|---|---|---|
| Wheelbase | 0.300 m | 0.700 m |
| Front track (kingpins) / rear track | 0.300 / 0.380 m | 0.520 / 0.600 m |
| Largest bicycle steer | 0.52 rad | 0.70 rad |
| Smallest turning radius, rear axle | 0.524 m (CAD: 0.520 m with the real linkage) | 0.83 m |
| Arm base in the chassis frame | x 0.261, z 0.198 (pan axis over the front axle, deck 198 mm up) | x 0.771, z 0.213 |

Sources: `CARMA-platform/BOM-dimensions.md` sections 14 and 17 and
`steering-design.md` for the real body (its rear wheel radius, 82.5 mm, is an
assumption used only for wheel angular speeds); the `carma_ugv` and
`carma_ugv_arm` Gazebo models for the simulated one.

**Drive.** The front wheels steer through an Ackermann linkage and the rear
wheels drive, so the motion is the bicycle model about the rear axle: turn rate
`v * tan(steer) / wheelbase`. `step` integrates it exactly along the arc;
`steer_for_curvature` and `steer_for_yaw_rate` invert it, and raise when a turn
is tighter than the steering allows (or, for a yaw rate, at standstill: a
car-like vehicle cannot turn in place). `front_wheel_angles` and
`rear_wheel_speeds` give the per-wheel values.

**Parking for a grasp.** `vehicle_pose_for_grasp` is the platform's inverse
problem: for a target on the ground and an approach heading, the vehicle pose
that puts the target at a chosen point of the arm's reach (by default 0.22 m
straight ahead of the arm base; see the study below for ground level).

## How it is checked

- `tests/test_kinematics.py`: the joint table is the URDF's; forward kinematics
  agrees with the Gazebo model's chain and with `pick_expert.py`'s reading of
  the live SDF at random poses; inverse kinematics reaches a grid of 27
  gripper-down targets and every jaw yaw tried; out-of-reach targets raise;
  the whole-robot chain (park, then grasp a ground point) closes; the drive's
  forward and inverse models agree, an exact arc step matches fine integration,
  and both front wheels share one turning centre.
- In Gazebo (2026-12-16, arm bolted to the ground): IK solutions commanded to
  the simulated arm, then the joint angles it actually reached put through
  `forward`, match Gazebo's own gripper pose to 0.011 mm and 0.006 in rotation.
  The grasp point itself landed 7-13 mm from the targets: the joint controllers
  were still 1-2 deg short after 4 s under gravity, which is control, not
  kinematics.

## Where the arm can grasp facing down

`scripts/kinematics_study.py` (1 cm grid, default jaw yaw, heights relative to
the arm base). Output, kept outside the repo: `workspace.json` and
`workspace_down.png`.

| Height | Area | Radius from the base | Straight ahead | Widest bearing |
|---|---|---|---|---|
| Ground, real platform, 20 mm cube (z -0.188) | 0.050 m2 | 0.04-0.23 m | x 0.09-0.26 m | 101 deg |
| Ground, Gazebo, 20 mm cube (z -0.203) | 0.038 m2 | 0.06-0.21 m | x 0.10-0.25 m | 96 deg |
| z -0.10 | 0.078 m2 | 0.00-0.28 m | x 0.04-0.31 m | 90 deg |
| z -0.05 | 0.092 m2 | 0.06-0.28 m | x 0.10-0.32 m | 117 deg |
| Bench, 20 mm cube (z +0.010) | 0.094 m2 | 0.05-0.28 m | x 0.10-0.31 m | 99 deg |
| z +0.05 | 0.074 m2 | 0.07-0.26 m | x 0.12-0.29 m | 100 deg |
| z +0.10 | none | | | |

Facing down, ground objects are reachable only in a band about 17 cm deep in
front of the platform; a bench at the arm's own height gives roughly twice the
area. NTUST's Meta-World tables are of the bench kind. The default parking
point (0.22 m ahead) is mid-band for a bench but only 4 cm inside the far edge
at ground level on the real body: for ground grasps pass `grasp_in_arm_m=(0.175, 0.0)`.


## Open

- The follower's joint directions and zeros are taken from its calibration
  (`arm_units.py`); check a few poses on the real arm (gripper down over a
  marked point) before trusting a real grasp to the millimetre.
- The real body's rear wheel radius is assumed.
- `pick_expert.py` still carries its own copy of the kinematics (read from the
  SDF); it agrees with this module to 1e-5 and could import it instead.
