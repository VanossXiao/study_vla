#!/usr/bin/env python3
"""Safe SO-101 kinematics, dual-camera capture, and motion controller.

Follows physical_robot_safety.md and composes the Robotics plugin helpers:
  - workspace-calibration/scripts/calibration.py
  - pick-and-place/scripts/grasp_helpers.py
  - visual-servoing/scripts/ibvs.py
  - rgb-object-localization/scripts/rgb_localization.py
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import math
import pathlib
import signal
import sys
import time
from typing import Any

import cv2
import numpy as np

# Add Robotics plugin helper script directories to sys.path
_PLUGIN_ROOT = pathlib.Path("/home/xiao/.gemini/config/plugins/robotics/skills")
for _sub in (
    "workspace-calibration/scripts",
    "pick-and-place/scripts",
    "visual-servoing/scripts",
    "rgb-object-localization/scripts",
):
  _p = str(_PLUGIN_ROOT / _sub)
  if _p not in sys.path:
    sys.path.insert(0, _p)

import calibration as cal_lib  # noqa: E402
import grasp_helpers as gh_lib  # noqa: E402

BODY_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_MOTORS = BODY_JOINTS + ("gripper",)

DEFAULT_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5116394-if00"
DEFAULT_ROBOT_ID = "follower1"
DEFAULT_CAM_THIRD = "/dev/video2"
DEFAULT_CAM_WRIST = "/dev/video0"
CALIBRATION_FILE = pathlib.Path("/home/xiao/vla/so101_zero_shot/.robot_calibration.json")

HARD_MAX_SPEED_DEG_S = math.degrees(0.85)  # conservative under 1.00 rad/s cap
DEFAULT_SPEED_DEG_S = math.degrees(0.50)   # 0.50 rad/s safe default
DEFAULT_MAX_STEP_DEG = 18.0
JOINT_MARGIN_DEG = 5.0
REST_TOLERANCE_DEG = 6.0


# ---------------------------------------------------------------------------
# Exact SO-101 URDF Forward & Inverse Kinematics (so101_new_calib.urdf)
# ---------------------------------------------------------------------------

def _rpy_to_rot(r: float, p: float, y: float) -> np.ndarray:
  cr, sr = math.cos(r), math.sin(r)
  cp, sp = math.cos(p), math.sin(p)
  cy, sy = math.cos(y), math.sin(y)
  rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
  ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
  rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
  return rz @ ry @ rx


def _tf_origin(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
  t = np.eye(4, dtype=np.float64)
  t[:3, :3] = _rpy_to_rot(*rpy)
  t[:3, 3] = np.asarray(xyz, dtype=np.float64)
  return t


def _rot_z(theta: float) -> np.ndarray:
  c, s = math.cos(theta), math.sin(theta)
  t = np.eye(4, dtype=np.float64)
  t[0, 0], t[0, 1] = c, -s
  t[1, 0], t[1, 1] = s, c
  return t


# Exact transforms parsed from /media/xiao/Work/soarm101/.../so101_new_calib.urdf
_URDF_ORIGINS = {
    "shoulder_pan": _tf_origin((0.0388353, -8.97657e-09, 0.0624), (3.14159, 4.18253e-17, -3.14159)),
    "shoulder_lift": _tf_origin((-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),
    "elbow_flex": _tf_origin((-0.11257, -0.028, 1.73763e-16), (-3.63608e-16, 8.74301e-16, 1.5708)),
    "wrist_flex": _tf_origin((-0.1349, 0.0052, 3.62355e-17), (4.02456e-15, 8.67362e-16, -1.5708)),
    "wrist_roll": _tf_origin((5.55112e-17, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159)),
    "gripper_frame_joint": _tf_origin((-0.0079, -0.000218121, -0.0981274), (0.0, 3.14159, 0.0)),
}


def forward_kinematics(q_deg: dict[str, float] | np.ndarray) -> np.ndarray:
  """Returns 4x4 T_base_ee for gripper_frame_link in SO-101 base_link frame.

  Base frame: +X forward, +Y left, +Z up (meters).
  TCP frame (gripper_frame_link): +Z points out of the gripper toward the object
  (so for a vertical top-down grasp, T_base_ee[:3, 2] == [0, 0, -1]).
  """
  if isinstance(q_deg, dict):
    angles_rad = [math.radians(float(q_deg[j])) for j in BODY_JOINTS]
  else:
    angles_rad = [math.radians(float(v)) for v in q_deg[:5]]

  t = np.eye(4, dtype=np.float64)
  for name, rad in zip(BODY_JOINTS, angles_rad):
    t = t @ _URDF_ORIGINS[name] @ _rot_z(rad)
  t = t @ _URDF_ORIGINS["gripper_frame_joint"]
  return t


def solve_topdown_ik(
    target_xyz: tuple[float, float, float],
    bounds_deg: dict[str, tuple[float, float]],
    *,
    jaw_yaw_deg: float = 0.0,
    q_init_deg: dict[str, float] | None = None,
    margin_deg: float = JOINT_MARGIN_DEG,
    max_iters: int = 80,
) -> tuple[dict[str, float], float, float]:
  """Damped least-squares 5-DOF IK for vertical top-down grasp at target_xyz.

  Aligns gripper_frame_link origin to target_xyz and its +Z approach axis to
  (0, 0, -1) (vertical straight down), while setting wrist_roll for jaw yaw.

  Returns:
    (q_sol_deg_dict, pos_err_m, pitch_err_deg)
  """
  p_des = np.asarray(target_xyz, dtype=np.float64).reshape(3)
  z_des = np.array([0.0, 0.0, -1.0], dtype=np.float64)

  lo = np.array([bounds_deg[j][0] + margin_deg for j in BODY_JOINTS], dtype=np.float64)
  hi = np.array([bounds_deg[j][1] - margin_deg for j in BODY_JOINTS], dtype=np.float64)

  # Analytical seed for shoulder_pan: +pan rotates toward -Y
  pan_seed = math.degrees(math.atan2(-p_des[1], max(p_des[0] - 0.039, 0.03)))
  seeds = [
      np.array([pan_seed, 10.0, 35.0, 45.0, jaw_yaw_deg], dtype=np.float64),
      np.array([pan_seed, -25.0, 55.0, 60.0, jaw_yaw_deg], dtype=np.float64),
      np.array([pan_seed, 35.0, 5.0, 50.0, jaw_yaw_deg], dtype=np.float64),
      np.array([pan_seed, -45.0, 65.0, 70.0, jaw_yaw_deg], dtype=np.float64),
  ]
  if q_init_deg is not None:
    seeds.insert(0, np.array([float(q_init_deg[j]) for j in BODY_JOINTS], dtype=np.float64))

  best_q = None
  best_cost = float("inf")
  best_pos_err = float("inf")
  best_pitch_err = float("inf")

  w_pos = 1.0
  w_ori = 0.20  # meters per unit direction error
  eps_rad = 1e-5
  lo_rad = np.radians(lo)
  hi_rad = np.radians(hi)

  for seed in seeds:
    q_rad = np.clip(np.radians(seed), lo_rad, hi_rad)
    for _ in range(max_iters):
      q_deg_now = np.degrees(q_rad)
      t = forward_kinematics(q_deg_now)
      p_err = p_des - t[:3, 3]
      z_axis = t[:3, 2]
      ori_err = z_des - z_axis
      r = np.concatenate([w_pos * p_err, w_ori * ori_err])

      pos_norm = float(np.linalg.norm(p_err))
      pitch_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(z_axis, z_des))))))
      if pos_norm < 2e-4 and pitch_deg < 0.2:
        break

      j_mat = np.zeros((6, 4), dtype=np.float64)
      for k in range(4):
        q_p = q_rad.copy()
        q_p[k] += eps_rad
        t_p = forward_kinematics(np.degrees(q_p))
        dp = (t_p[:3, 3] - t[:3, 3]) / eps_rad
        dz = (t_p[:3, 2] - z_axis) / eps_rad
        j_mat[:3, k] = w_pos * dp
        j_mat[3:, k] = w_ori * dz

      lam = 1e-6
      lhs = j_mat.T @ j_mat + lam * np.eye(4)
      dq = np.linalg.solve(lhs, j_mat.T @ r)
      dq = np.clip(dq, -0.25, 0.25)
      q_rad[:4] = np.clip(q_rad[:4] + dq, lo_rad[:4], hi_rad[:4])

    q = np.degrees(q_rad)
    q[4] = float(np.clip(jaw_yaw_deg, lo[4], hi[4]))

    t = forward_kinematics(q)
    pos_err = float(np.linalg.norm(p_des - t[:3, 3]))
    pitch_err = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(t[:3, 2], z_des))))))
    cost = pos_err + 0.002 * pitch_err
    if cost < best_cost:
      best_cost = cost
      best_q = q.copy()
      best_pos_err = pos_err
      best_pitch_err = pitch_err

  assert best_q is not None
  sol = {j: float(best_q[i]) for i, j in enumerate(BODY_JOINTS)}
  return sol, best_pos_err, best_pitch_err


# ---------------------------------------------------------------------------
# Camera Helper (MJPG + Flush)
# ---------------------------------------------------------------------------

class DualCamera:
  """Manages wrist and third-person USB cameras with MJPG & frame flushing."""

  def __init__(
      self,
      third_dev: str = DEFAULT_CAM_THIRD,
      wrist_dev: str = DEFAULT_CAM_WRIST,
      width: int = 640,
      height: int = 480,
      fps: int = 30,
  ) -> None:
    self.devs = {"third": third_dev, "wrist": wrist_dev}
    self.caps: dict[str, cv2.VideoCapture] = {}
    for role, dev in self.devs.items():
      cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
      cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
      cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
      cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
      cap.set(cv2.CAP_PROP_FPS, fps)
      cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
      if not cap.isOpened():
        self.close()
        raise RuntimeError(f"Failed to open camera {role} at {dev}")
      self.caps[role] = cap
    time.sleep(0.8)
    for role in self.caps:
      self.capture(role, flush=6)

  def capture(self, role: str, flush: int = 5) -> np.ndarray:
    cap = self.caps[role]
    for _ in range(max(1, flush)):
      cap.grab()
    ok, frame = cap.read()
    if not ok or frame is None:
      raise RuntimeError(f"Failed to read frame from camera {role}")
    return frame

  def close(self) -> None:
    for cap in self.caps.values():
      try:
        cap.release()
      except Exception:
        pass
    self.caps.clear()


# ---------------------------------------------------------------------------
# Safe SO-101 Hardware Controller (drop-proof park + speed limits)
# ---------------------------------------------------------------------------

def _filter_kwargs(callable_or_cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
  if dataclasses.is_dataclass(callable_or_cls):
    valid = {f.name for f in dataclasses.fields(callable_or_cls)}
  else:
    sig = inspect.signature(callable_or_cls)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
      return dict(kwargs)
    valid = set(sig.parameters.keys())
  return {k: v for k, v in kwargs.items() if k in valid}


class SO101SafeController:
  """Context-managed SO-101 controller with cosine smoothing & safe parking."""

  def __init__(
      self,
      port: str = DEFAULT_PORT,
      robot_id: str = DEFAULT_ROBOT_ID,
      hz: float = 30.0,
      default_speed_deg_s: float = DEFAULT_SPEED_DEG_S,
  ) -> None:
    self.port = port
    self.robot_id = robot_id
    self.hz = float(hz)
    self.dt = 1.0 / self.hz
    self.default_speed_deg_s = min(float(default_speed_deg_s), HARD_MAX_SPEED_DEG_S)
    self.robot: Any = None
    self.bounds: dict[str, tuple[float, float]] = {}
    self.rest_pose: dict[str, float] | None = None
    self._aborted = False
    self._prev_sigint: Any = None
    self._prev_sigterm: Any = None

  def __enter__(self) -> "SO101SafeController":
    self.connect()
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self.safe_close()

  def _handle_signal(self, signum: int, frame: Any) -> None:
    del frame
    self._aborted = True
    print(f"\n[SAFETY] Signal {signum} received — aborting and parking safely...")

  def connect(self) -> None:
    mod = importlib.import_module("lerobot.robots.so101_follower")
    follower_cls = getattr(mod, "SO101Follower")
    config_cls = getattr(mod, "SO101FollowerConfig")

    cfg_kwargs = _filter_kwargs(
        config_cls,
        {
            "id": self.robot_id,
            "port": self.port,
            "use_degrees": True,
            "max_relative_target": DEFAULT_MAX_STEP_DEG,
            "disable_torque_on_disconnect": False,
        },
    )
    self.robot = follower_cls(config_cls(**cfg_kwargs))

    # Load calibrated bounds from LeRobot calibration
    cal = self.robot.calibration
    if not cal:
      raise RuntimeError("SO-101 calibration missing in LeRobot cache.")
    for j in BODY_JOINTS:
      half = ((int(cal[j].range_max) - int(cal[j].range_min)) / 2.0) * 360.0 / 4095.0
      self.bounds[j] = (-half, half)
    self.bounds["gripper"] = (0.0, 100.0)

    connect_kwargs = _filter_kwargs(self.robot.connect, {"calibrate": False})
    self.robot.connect(**connect_kwargs)

    self._prev_sigint = signal.signal(signal.SIGINT, self._handle_signal)
    self._prev_sigterm = signal.signal(signal.SIGTERM, self._handle_signal)

    self.rest_pose = self.read_pose()
    print("Connected SO-101. Recorded rest_pose:", {k: round(v, 1) for k, v in self.rest_pose.items()})

  def read_pose(self) -> dict[str, float]:
    obs = self.robot.get_observation()
    return {j: float(obs[f"{j}.pos"]) for j in ALL_MOTORS}

  def read_ee_pos(self) -> np.ndarray:
    return forward_kinematics(self.read_pose())[:3, 3]

  def send_pose(self, pose: dict[str, float]) -> None:
    self.robot.send_action({f"{j}.pos": float(pose[j]) for j in ALL_MOTORS})

  def clamp_pose(self, pose: dict[str, float], margin: float = JOINT_MARGIN_DEG) -> dict[str, float]:
    out: dict[str, float] = {}
    for j in BODY_JOINTS:
      lo, hi = self.bounds[j]
      out[j] = max(min(lo + margin, 0.0), min(max(hi - margin, 0.0), float(pose[j])))
    out["gripper"] = max(0.0, min(100.0, float(pose["gripper"])))
    return out

  def pre_park_pose(self, gripper: float | None = None) -> dict[str, float]:
    assert self.rest_pose is not None
    return self.clamp_pose({
        "shoulder_pan": self.rest_pose["shoulder_pan"],
        "shoulder_lift": -48.0,
        "elbow_flex": 48.0,
        "wrist_flex": 20.0,
        "wrist_roll": 0.0,
        "gripper": float(self.rest_pose["gripper"] if gripper is None else gripper),
    })

  def move_joints(
      self,
      target: dict[str, float],
      *,
      speed_deg_s: float | None = None,
      min_duration: float = 0.35,
      allow_if_aborted: bool = False,
  ) -> None:
    if self._aborted and not allow_if_aborted:
      raise KeyboardInterrupt("Aborted by signal")
    spd = min(float(speed_deg_s or self.default_speed_deg_s), HARD_MAX_SPEED_DEG_S)
    start = self.read_pose()
    end = {j: float(target.get(j, start[j])) for j in ALL_MOTORS}
    max_delta = max(abs(end[j] - start[j]) for j in ALL_MOTORS)
    if max_delta < 0.25:
      self.send_pose(end)
      return

    min_dur = (math.pi / 2.0) * max_delta / max(spd * 0.9, 1.0)
    dur = max(min_duration, min_dur)
    min_steps = int(math.ceil((math.pi / 2.0) * max_delta / (DEFAULT_MAX_STEP_DEG * 0.85)))
    steps = max(2, int(round(dur * self.hz)), min_steps)

    for k in range(1, steps + 1):
      if self._aborted and not allow_if_aborted:
        raise KeyboardInterrupt("Aborted by signal")
      ease = 0.5 * (1.0 - math.cos(math.pi * (k / steps)))
      wp = {j: start[j] + (end[j] - start[j]) * ease for j in ALL_MOTORS}
      t0 = time.monotonic()
      self.send_pose(wp)
      rem = self.dt - (time.monotonic() - t0)
      if rem > 0:
        time.sleep(rem)
    time.sleep(0.08)

  def move_to_xyz(
      self,
      x: float,
      y: float,
      z: float,
      *,
      jaw_yaw_deg: float = 0.0,
      gripper: float | None = None,
      speed_deg_s: float | None = None,
      min_duration: float = 0.35,
      max_pos_err_m: float = 0.012,
  ) -> tuple[float, float]:
    curr = self.read_pose()
    sol, pos_err, pitch_err = solve_topdown_ik(
        (x, y, z), self.bounds, jaw_yaw_deg=jaw_yaw_deg, q_init_deg=curr
    )
    if pos_err > max_pos_err_m:
      raise RuntimeError(
          f"IK unreachable for ({x:.3f}, {y:.3f}, {z:.3f}): pos_err={pos_err*1000:.1f}mm, pitch_err={pitch_err:.1f}deg"
      )
    sol["gripper"] = float(curr["gripper"] if gripper is None else gripper)
    self.move_joints(sol, speed_deg_s=speed_deg_s, min_duration=min_duration)
    return pos_err, pitch_err

  def unfold(self, gripper: float = 70.0) -> None:
    """Safely unfold from rest_pose through cleared pre-park waypoint."""
    self.move_joints(self.pre_park_pose(gripper=gripper), speed_deg_s=28.0, min_duration=1.2)

  def safe_close(self) -> None:
    if self.robot is None:
      return
    disable_torque = False
    try:
      if self.rest_pose is not None:
        curr = self.read_pose()
        err = max(abs(curr[j] - self.rest_pose[j]) for j in BODY_JOINTS)
        if err > 3.0:
          print(f"[SAFETY] Parking smoothly via pre-park (max delta={err:.1f} deg)...")
          # First lift slightly if low
          ee = forward_kinematics(curr)[:3, 3]
          if ee[2] < 0.09:
            try:
              sol, pe, _ = solve_topdown_ik((ee[0], ee[1], 0.10), self.bounds, q_init_deg=curr)
              if pe < 0.02:
                sol["gripper"] = curr["gripper"]
                self.move_joints(sol, speed_deg_s=25.0, min_duration=0.8, allow_if_aborted=True)
            except Exception:
              pass
          self.move_joints(
              self.pre_park_pose(gripper=self.rest_pose["gripper"]),
              speed_deg_s=28.0,
              min_duration=1.2,
              allow_if_aborted=True,
          )
          self.move_joints(
              self.rest_pose,
              speed_deg_s=25.0,
              min_duration=1.4,
              allow_if_aborted=True,
          )
          time.sleep(0.25)
        final_pose = self.read_pose()
        final_err = max(abs(final_pose[j] - self.rest_pose[j]) for j in BODY_JOINTS)
        if final_err <= REST_TOLERANCE_DEG:
          print(f"[SAFETY] Parked cleanly at rest_pose (err={final_err:.1f} deg). Disabling torque.")
          disable_torque = True
        else:
          print(f"[SAFETY] Warning: park err={final_err:.1f} deg; keeping torque enabled.")
    finally:
      try:
        if hasattr(self.robot, "config"):
          self.robot.config.disable_torque_on_disconnect = disable_torque
        self.robot.disconnect()
      finally:
        self.robot = None
        if self._prev_sigint is not None:
          signal.signal(signal.SIGINT, self._prev_sigint)
        if self._prev_sigterm is not None:
          signal.signal(signal.SIGTERM, self._prev_sigterm)


if __name__ == "__main__":
  # Offline kinematics sanity test (NO hardware touched)
  cal_path = pathlib.Path("/home/xiao/.cache/huggingface/lerobot/calibration/robots/so101_follower/follower1.json")
  raw = json.loads(cal_path.read_text())
  bounds = {}
  for j in BODY_JOINTS:
    half = ((raw[j]["range_max"] - raw[j]["range_min"]) / 2.0) * 360.0 / 4095.0
    bounds[j] = (-half, half)
  bounds["gripper"] = (0.0, 100.0)
  print("Calibrated bounds (deg):", {k: (round(v[0], 1), round(v[1], 1)) for k, v in bounds.items()})

  for name, q in [
      ("zero", [0, 0, 0, 0, 0]),
      ("rest_measured", [0.35, -104.09, 95.6, 60.13, -8.26]),
      ("pre_park", [0.35, -48.0, 48.0, 20.0, 0.0]),
  ]:
    t = forward_kinematics(np.array(q, dtype=np.float64))
    print(f"FK {name:14s}: xyz={np.round(t[:3, 3], 4)}, z_axis={np.round(t[:3, 2], 3)}")

  for pt in [(0.22, 0.0, 0.14), (0.25, 0.05, 0.04), (0.20, -0.06, 0.02), (0.28, 0.0, 0.02)]:
    sol, pe, ae = solve_topdown_ik(pt, bounds)
    fk = forward_kinematics(sol)
    print(
        f"IK {pt}: pos_err={pe*1000:.2f}mm pitch_err={ae:.2f}deg "
        f"fk_xyz={np.round(fk[:3, 3], 4)} q={ {k: round(v, 1) for k, v in sol.items()} }"
    )
