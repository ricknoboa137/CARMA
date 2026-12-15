# The SO-101 arm

The platform carries one manipulator: the open-source **SO-101 follower arm**
(TheRobotStudio / Hugging Face LeRobot, Apache-2.0), printed in PLA+, with
12 V Feetech STS3215 servos. Its job is to pick an object up from the ground
ahead of the robot while it drives along a row. The leader arm, if one is
built, stays with the operator.

## Where it sits, and why there

On a 5 mm aluminium plate over the front bumper, 140 mm above the ground. The
arm's reach is fixed by its links — 0.410 m from the shoulder-lift axis to the
point between the jaws, from the official URDF — so the only way to get the
gripper onto the ground is to mount it low. The three mounts that were checked:

| Mount | Deck height | Top-down grasp on the ground ahead |
|---|---|---|
| **Front plate over the bumper** | 0.140 m | out to 0.31 m past the bumper |
| Sloped hood | 0.237 m | out to 0.12 m past the bumper |
| Rear top cover | 0.308 m | none, and it collides with the GNSS antenna |

From the front plate it also reaches a plant row 0.35 m off the centreline at
0.2–0.4 m above ground, on both sides. Nothing behind the front axle is in
reach.

What it does to the vehicle: 0.86 kg with its mount, overall length 558 →
638 mm, front axle load 36 → 40 %, backward tip angle 37 → 40° (it helps), and
39° at worst with the arm straight out at any pan angle holding 0.2 kg. It has
its own 36 V → 12 V 20 A converter, because six stalled servos draw 16 A and
must not brown out the steering servo on the shared 12 V supply.

The checks, the CAD and the bill of materials live in the platform CAD project
(`CARMA-platform`, kept outside this repository): `cad/arm_check.py` and
section 15 of `BOM-dimensions.md`.

## The camera cannot see what the arm picks up

The pick zone is directly ahead of the bumper, and the hood's front edge hides
exactly that strip from the head camera — on the real platform and in the
simulation alike. The head camera finds the object on the approach; the
**stereo camera on the arm** — the project's 3D USB camera — has to guide the
grasp. Drive with the
arm folded flat: upright, it shadows more of the ground ahead.

## The camera on the arm

The project's 3D USB stereo camera rides on the arm and is the VLA pipeline's
primary view (`docs/vla-integration.md`); the world camera on the platform is
the headset's. It moves the arm's centre of mass outward, so re-check that the
arm holds its poses once the camera is mounted.

It mounts on a printed bracket designed for this gripper (2026-11-25), which
bolts to the fixed jaw's top face with the official wrist-camera adapter's two
M3 screws and nuts, so no arm part is reprinted. The lens optical centres sit
13.7 mm above that face and 60 mm apart across the jaws, and the camera looks
along the jaws tilted 15° toward them, so both jaw tips appear low in each
image with the space ahead above them. The simulation places its two cameras
at exactly those lens positions. The bracket's design and checks live outside
this repository, with the platform CAD.

Field of view: the simulation uses 58.9° horizontal, from the measured
calibration in `config/stereo_3dusb.json` (567.5 px focal length at 640 px).
The module's listing says 100°, which that calibration contradicts, so the
bracket's own field-of-view checks, done at 100°, are more generous than the
real view; at 58.9° the jaw tips are still in frame (below).

## The gripper

The follower is built with the **standard SO-101 hinged gripper**: the fixed
jaw is the printed `wrist_roll_follower` part, which holds the gripper servo,
and the moving jaw swings about that servo's horn. That is the gripper the
official URDF and LeRobot describe, so there is one revolute joint, `gripper`,
everywhere: on the real arm, in the VLA configs under `configs/arm_policy/`
(which map a policy's 0..100 onto it), in `carma_vla`, and in Gazebo.

| | |
|---|---|
| Joint | `gripper`, revolute about the servo horn, the URDF's origin and axis |
| Range | -0.174533 rad (closed) to 1.74533 rad (fully open), -10° to +100° |
| Moving jaw mass | 12 g (URDF) |
| Gripper body mass | 87 g, fixed jaw with its servo (URDF) |
| Grasp frame | `gripper_frame`, the URDF's `gripper_frame_link`, between the jaw tips |
| Reach, shoulder-lift axis to the grasp frame | 0.411 m |

`tests/test_arm_kinematics.py` pins the joint's origin, axis, limits and the
jaw's mass to the official URDF with the five arm joints, and
`tests/test_arm_gripper.py` checks the meshes, the grasp frame, the controller
and the topics.

**Meshes.** The three gripper parts are drawn from the URDF's own meshes of
the printed parts and the servo, vendored unmodified in
`carma_sim/models/so101_follower/meshes/` (Apache-2.0; provenance and checksums
in the README there). At full detail they are 76 146 triangles, which cost
the row-crop world about a third of its speed, so the simulation uses two
light derivatives that `carma_sim/tools/build_gripper_geometry.py` makes from
them: the meshes simplified on a 1.5 mm grid for drawing (about 7 000
triangles, indistinguishable at camera distance), and boxes for collision, one
per slab along each jaw (8 per jaw) and one for the servo, which are also what
grasping wants: box contacts are cheap and stable, triangle meshes are neither.
The tests rebuild both and fail on any difference.

**Controller.** The jaw is light, 1.6e-5 kg m^2 about its hinge, about a
hundredth of what the arm joints carry, so it has its own gains (P 4, I 1,
D 0.005, with the joint's own damping doing most of the settling). With the arm
joints' gains the controller's D term alone would be unstable at the world's
1 ms step; `tests/test_arm_gripper.py` checks the margin.

**Earlier model.** Until 2026-11-25 the simulation carried a rack-and-pinion
parallel gripper from GrabCAD, as two prismatic fingers drawn as boxes, with a
relay node translating the `gripper` command. The assembled follower has the
standard jaw, so that model, its relay and its CAD tools were removed; they are
in the git history before that date.

## In simulation

Off by default, so every recorded world expands exactly as before:

```bash
ros2 launch carma_sim row_crop.launch.py arm:=true
```

That spawns `models/carma_ugv_arm`, which is `carma_ugv` merged in unchanged
plus `models/so101_follower` on a plate over the front guard. Topics:

| ROS topic | Type | Direction |
|---|---|---|
| `/carma/arm/<joint>/cmd_pos` | `std_msgs/Float64`, radians, for the five arm joints and `gripper` | to the arm |
| `/carma/arm/joint_states` | `sensor_msgs/JointState`, six joints ending in `gripper` | from the arm |
| `/carma/arm/stereo/{left,right}/image_raw` | `sensor_msgs/Image`, `bgr8` | arm stereo camera |
| `/carma/arm/stereo/{left,right}/camera_info` | `sensor_msgs/CameraInfo` | arm stereo camera |

Joints: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`,
`wrist_roll`, `gripper`. For all six, frames, limits and masses are the
URDF's, so joint angles mean the same thing in a LeRobot recording and in
Gazebo. The arm links are drawn as cylinders rather than the printed-part
meshes; the gripper is drawn from light copies of the URDF's meshes and collides
as boxes (see above).

```bash
ros2 topic pub --once /carma/arm/shoulder_lift/cmd_pos std_msgs/msg/Float64 '{data: -0.8}'
ros2 topic pub --once /carma/arm/gripper/cmd_pos std_msgs/msg/Float64 '{data: 1.2}'
ros2 topic echo /carma/arm/joint_states --field position
```

The simulated body is the larger photographed platform, not the CAD, so the
arm sits higher there and reaches about 0.13 m past the guard. Use the
simulation for control and for what the cameras see, not for reach numbers.
Checked running in Gazebo Harmonic (headless, software rendering). On
2026-10-23: both arm cameras stream, and the vehicle drives at 0.292 m/s per
simulated second against 0.300 commanded. On 2026-11-25, with the hinged
gripper: from a step command the jaw comes within 0.01 rad of fully open or
closed in about 0.3 s (the servo's 4.7 rad/s over the 1.92 rad stroke) and
then holds there; a half-open command lands within 0.003 rad; over-range
commands clamp at the joint limit; with nothing commanded the arm drifts under
0.005 rad in 1.8 s; and through the launch file the ROS command reaches the jaw
and `/carma/arm/joint_states` reports it as `gripper`.

**Pick scene.** `pick_scene:=true` (with `arm:=true`) puts two low tables
(0.26 m square, top 0.18 m) 1.08 m ahead of the vehicle origin, 0.15 m either
side of the centreline: a 30 mm red cube on the right one, a bin on the left.
They are just out of the arm's reach from the spawn pose: the robot has to stop
about 0.92 m short of the cube (vehicle origin to cube, along x), as it would
after driving up to the tables. Checked on 2026-12-13 with SmolVLA
(`svla_so101_red_cube`) driving the arm from both cameras and the instruction
"Pick the red cube": the loop ran at about one chunk every two seconds and the
arm moved, but the cube stayed where it was. The community checkpoint was
trained on real images, not this scene, so that is expected and says nothing
about the model; a sim fine-tune is the route.

**Scripted pick expert.** `ros2 run carma_sim pick_expert.py --episodes N --seed S`
is the demonstrator for that fine-tune. Each episode places the robot 0.915 m
(±15 mm) short of the cube, ±20 mm sideways and ±0.05 rad in yaw. It places the
cube ±20 mm along and ±40 mm across the pick table, turned up to ±45°. Then it
moves hover → descend → close → lift → over the bin → open, and reports whether
the cube ended in the bin. It knows the cube's true pose and reads the arm's
kinematics from the same `model.sdf`. The inverse kinematics is damped least
squares on the grasp point and approach direction, straight down where
reachable; wrist roll squares the jaws to the cube. Two details of this gripper
matter:

- The grasp frame sits on the fixed jaw, and the moving jaw opens along its −x.
  Aimed at the cube centre, the fixed jaw lands on top of the cube. The expert
  aims it 20 mm to the side, so the cube sits between the jaws.
- The grasp point is off the wrist-roll axis, so setting the roll moves it. The
  other joints are solved again with the roll held.

Opened to 0.6 rad, the tips are about 5 cm apart. Measured 2026-12-15, the grasp
point reached within 3 mm of the cube. Three runs (seeds 1-3) put the cube in the
bin in 3 of 5, 9 of 10 and 7 of 10 episodes. Every failure was one of two kinds:
the robot stopped too far away under the earlier fixed stop pose (unreachable,
skipped), or the cube slipped from the jaws while being carried, which is grip
physics, not aim. A slower close or 3 mm clearance did worse (4 of 10). Physics
steps against wall-clock motion, so repeated runs of one seed differ. Recording
keeps only successful episodes.

**Real units.** `arm_units.py` converts between the real follower's LeRobot
range units and the simulated arm's radians:

- body joints run −100..100 and the gripper 0..100, with drive mode applied;
- recordings and policies use these units.

It follows LeRobot's own convention (`lerobot/model/kinematics.py`): the
degrees-mode reading is the `so101_new_calib.urdf` joint angle. The calibration
is a copy of this follower's LeRobot file, `configs/arm/carma_follower_calibration.json`.
Copy it again after any recalibration.

It was checked against LeRobot 0.6.1's normalisers on 5000 random encoder
readings and agreed within 1e-15 rad. This replaces the approximate map in
`configs/arm_policy/` for sim data, which put ±100 at the URDF limits. The real
ranges are narrower: shoulder pan spans ±84.7°, not ±110°.

The expert's home elbow (1.57 rad) was past the real elbow's 1.477 rad end, so
home is now 1.45. Over 40 random scenes every grasp, hover and drop pose stays
inside the real ranges. The tightest is wrist flex at 94.6 of 100.

**Recording the sim dataset.** `pick_expert.py --record DIR --calibration
configs/arm/carma_follower_calibration.json` keeps every successful episode. It
saves 30 fps of simulated time, the rate of the red-cube checkpoints:

- the measured and commanded joints in the real follower's units;
- each distinct frame of both cameras as JPEG, with the index of the frame each
  sample shows.

The expert moves on simulated time, so recorded motion has the same speed
whatever the real-time factor. A blocking pose query is never inside a
recorded stretch. `training/build_pick_dataset.py` (carma-train) turns the
folders into a LeRobot dataset with the checkpoints' features: `gripper` and
`top` images at 480 x 640, a 6-joint state and action, and the task text.
Images are stored as video, about 4.6 MB per 28 s episode.

Known limits:

- **Each image spans two samples.** The cameras render at 15 Hz, so frames
  repeat at 30 fps.
- **The head camera is a poor `top`.** It is pitched for driving and never sees
  the tables 0.4 m below it, so only the gripper camera shows the cube.
- **Moving on simulated time changed the yield.** On 2026-12-15, after the switch,
  aiming the held cube (not the gripper) at the bin centre, keeping the wrist
  roll consistent across re-solves, and waiting 1 s for the jaw to close gave 5
  of 8 in the bin with seed 100. Every cube that was gripped was carried and
  dropped correctly. The misses are the jaw closing beside the cube.
- **A few samples share a timestamp.** Where the sim clock jumps by more than
  1/30 s, samples repeat at one stamp: 15 of 853 in the test episode.

**Gripper orientation.** The jaw opens horizontally at wrist-roll zero, as on
the built follower; the URDF's gripper opens vertically there. The model turns
`gripper_link` by +90° about the wrist-roll axis to match (2026-12-13). The
cameras and jaws are attached to it, so they turn with it.

**It slows the simulator.** Measured on this laptop on 2026-11-25 as simulated
time over wall-clock time across a minute of running: 0.79 without the arm and
0.45 with it. The same day the earlier box gripper gave 0.39, and the gripper
drawn and collided with the full-detail meshes 0.29, which is why the simulation
uses the light copies. Earlier figures (0.57, 0.33 and 0.28, from 2026-10-23)
were read from Gazebo's instantaneous `real_time_factor`, which swings by a
factor of fifty from one reading to the next here, so they are not comparable.
Distances covered in wall-clock time are therefore not comparable between runs
with and without the arm, only per simulated second.

**The arm camera sees the gripper.** With the cameras at the bracket's lens
positions (since 2026-11-25), both eyes see the jaw tips low in the frame: in the
left eye the fixed-jaw tip sits at about (465, 350) of 640 x 480, where the
bracket's geometry puts it, and with the jaw closed both tips are in view side by
side; opened, the moving jaw swings out of the frame. The jaws block the bottom
of each image, so mask them before computing depth there. The earlier mount, an
estimate off to one side, showed the jaws to the right eye only.

## On the real arm

Driven with LeRobot over the bus-servo adapter's USB serial port. Two steps
need a person at the arm: plugging in one servo at a time while its ID is set,
and moving each joint through its range during calibration.

```bash
lerobot-find-port
lerobot-setup-motors --robot.type=so101_follower --robot.port=<port>
lerobot-calibrate --robot.type=so101_follower --robot.port=<port> --robot.id=carma_follower
```

The assembled follower is calibrated as `carma_follower` on COM6 (2026-11-24).
LeRobot is not a dependency of the `carma` library, and nothing in `src/`
imports it.

## Running a policy on the real arm

`scripts/run_real_arm.py` runs SmolVLA or X-VLA on the follower: the policy
on the GPU, the arm through LeRobot, in one process of the `carma-train`
environment (its lock includes LeRobot's servo driver). Everything about the
arm, from port and calibration id to rate, step limit, joint limits and
episode length, is in `configs/real_arm/carma_follower.yaml`.

Once, the checkpoints (about 2.9 GB, Apache-2.0, pinned):

```powershell
$py = "$env:USERPROFILE\anaconda3\envs\carma-train\python.exe"
& $py scripts/fetch_training_assets.py smolvlm2-500m-video-instruct
& $py scripts/fetch_training_assets.py bart-large-tokenizer
& $py scripts/fetch_training_assets.py svla_so101_red_cube
& $py scripts/fetch_training_assets.py xvla_so101_red_cube
```

Each run, from the repository root, with the arm in its rest pose:

```powershell
$env:PYTHONPATH = "src"; $env:HF_HUB_OFFLINE = "1"; $env:PYTHONUTF8 = "1"
# 1. Dry run: torque OFF, the arm is limp and never moves by itself. Move it by
#    hand and watch the predicted targets follow the pose.
& $py scripts/run_real_arm.py --spec configs/arm_policy/svla_so101_red_cube.yaml
# 2. Execute, short: the arm follows the policy for 10 s, then returns.
& $py scripts/run_real_arm.py --spec configs/arm_policy/svla_so101_red_cube.yaml --execute --seconds 10
```

X-VLA is the same with `configs/arm_policy/xvla_so101_red_cube.yaml`. Ctrl+C
stops a run at once: the arm goes back to its start pose over 4 s, and the
torque is released after a 3 s warning, so support the arm. A run also stops
on a slow inference, a failed camera or servo read, or at `episode_s`.

**Connecting.** The runner connects LeRobot's motor bus itself instead of
calling `SOFollower.connect`, whose configure step turns the torque back on
without touching each servo's goal register (lerobot 0.6.1), so the servo
is told to be wherever that register says the moment its torque comes on.
So the torque goes off
first, the calibration is checked, every goal is set to the present position,
and only an executing run turns the torque on. A dry run never does.
`--device cpu` keeps the policy off the GPU when a training job holds it;
SmolVLA then takes seconds per inference, so raise `inference_timeout_s` in a
copy of the config for that.

**Elbow past its calibrated range at rest.** Folded in its rest pose, this
follower's elbow sits at 3081 ticks, 164 ticks (about 14 deg) past the
calibrated maximum of 2917, which is also the servo's Max_Position_Limit; it
reads +100 there. The servo clamps any goal to that limit, so its goal
cannot be set to the rest position and reads back 2917 (2026-12-12). In the
first teleoperation test the elbow did not follow the leader from rest while
the other joints did. Recalibrate with the elbow folded fully, or rest the arm
with the elbow inside its range.

**Which camera.** Windows renumbers cameras when one drops off USB and comes
back, as the gripper camera did several times on 2026-12-12. So
`camera.index` is `auto`: the runner takes the first OpenCV index that
delivers the 1280x480 side-by-side frame (640x480 per eye, the size
`config/stereo_3dusb.json` was calibrated at), which the laptop's own camera
does not, and names the index it used. A fixed index is still accepted, and
refused if that device gives another size.

**Limits.** Each command moves each joint at most `max_step` units (3, about
2.7 deg at 30 Hz, roughly 80 deg/s) from the last one and stays inside the
config's joint limits, a margin inside the calibrated range; LeRobot's own
`max_relative_target` applies on top, and LeRobot already runs the gripper at
half torque. Narrow a joint's limits in the config to keep the arm off the
table or the platform. `tests/test_real_arm.py` checks that no command, however
far the policy asks, jumps or leaves the limits, that the arm ends where it
started, and that a dry run commands nothing.

**Units.** The runner drives LeRobot with `use_degrees=False`: -100..100
across each joint's calibrated range, gripper 0..100, the units the red-cube
checkpoints were trained in. LeRobot's default is degrees, which the bring-up
scripts use; a policy fed degrees would be wrong by a joint-dependent factor.
Record any future dataset with `use_degrees=False` as well.

**Cameras.** Only the stereo camera on the gripper is used. Its left eye feeds
each model's gripper-camera slot; the top-camera slot both checkpoints were
also trained with is left out, which both models handle by masking it. The
checkpoints were also trained on someone else's arm and workspace. So the
first runs test the path: camera, units, timing and limits on real hardware,
not the task. Fine-tuning on episodes recorded on this arm, with this camera
layout, is the step that can make it pick the cube; it needs the leader arm
for teleoperation.

Measured without the arm (2026-11-25, both real checkpoints on the GPU, a
stand-in arm and a still frame): SmolVLA answers in about 0.5 s and X-VLA in
about 0.2 s per chunk of 25 commands; every logged command moved at most 3
units and stayed inside the limits, while the policies asked for up to 39
units at once. Each run logs every command to
`runs/real_arm/<time>_<kind>_<mode>/steps.jsonl`, with a left-eye frame each
second and `header.json` naming the spec, the model revision and the commit.

## Driven by a VLA

`scripts/policy_server.py --policy smolvla` or `--policy xvla` serves a
vision-language-action model that answers with joint-target chunks, and
`carma_vla` with `arm:=true` plays them out on `/carma/arm/<joint>/cmd_pos`,
from the arm camera, the world camera and the operator's spoken instruction.
Checked in Gazebo with both models. The arm's angles cross the wire in this
URDF's radians; each model's own units are converted by its spec in
`configs/arm_policy/`. Details, and how the two models are compared:
`docs/arm-policies.md`.

## What the arm is not, yet

It is not part of the arbitration. No `Protocol` in `carma.types` describes a
manipulator, no arbiter prices a grasp, and none of the five experimental
conditions in AGENTS.md section 5 uses it. Bringing the arm into the loop —
for example, pricing "ask the operator to confirm the grasp" against "grasp" —
would be a new claim, and needs a Protocol change, a cost-model entry in
`docs/cost-model.md` and its own condition before any number from it is
reported.
