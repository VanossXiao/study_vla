#!/usr/bin/env python3
"""Stage 2: Zero-shot SO-101 pick-and-place of the blue toy onto the white plate.

Composes:
  - Cached workspace calibration (.robot_calibration.json)
  - Live third-person coarse localization (H)
  - Live wrist-camera closed-loop visual servoing (fit_wrist_jacobian + jacobian_step_xy)
  - Pre-localization of the white plate before grasping
  - Top-down 0 deg pitch grasp with close_until_contact + double verify_grasp
  - Vertical retreat, safe parking, and post-settle photo verification
"""

from __future__ import annotations

import pathlib
import sys
import time
import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import so101_ctrl as ctrl  # noqa: E402
import calibration as cal_lib  # noqa: E402
import grasp_helpers as gh_lib  # noqa: E402
import rgb_localization as rgb_loc  # noqa: E402
from calibrate_workspace import segment_blue_toy, segment_white_plate, draw_grid  # noqa: E402

SNAP_DIR = pathlib.Path("/home/xiao/vla/so101_zero_shot/snaps")
SNAP_DIR.mkdir(parents=True, exist_ok=True)

# Verified from aligned_blue_try1_wrist.jpg + post_lift_third_try1.jpg:
# Fixed jaw tip at (265, 315); moving jaw sweeps left from ~550 toward 265.
# Target center at (345, 320) puts the blue toy squarely between the open jaws!
UV_REF_GRASP = (345.0, 320.0)
UV_REF_PLACE = (345.0, 320.0)


def segment_white_plate_wrist(bgr: np.ndarray) -> tuple[np.ndarray, tuple[float, float] | None, float]:
  """Segments the bright white circular plate in the wrist camera view, masking out white jaws."""
  hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
  mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 55, 255]))
  # Mask out the fixed jaw region on bottom-left and extreme bottom border
  h, w = mask.shape[:2]
  roi = np.ones_like(mask) * 255
  # Exclude lower-left triangle where fixed white jaw sits
  jaw_poly = np.array([[0, h], [0, 340], [295, 290], [295, h]], dtype=np.int32)
  cv2.fillPoly(roi, [jaw_poly], 0)
  # Exclude extreme right edge where moving jaw or room background sits
  roi[:, 560:] = 0
  mask = cv2.bitwise_and(mask, roi)
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
  mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
  mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
  cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  if not cnts:
    return mask, None, 0.0
  best = max(cnts, key=cv2.contourArea)
  area = float(cv2.contourArea(best))
  if area < 1500.0:
    return mask, None, area
  m = cv2.moments(best)
  if m["m00"] < 1e-6:
    return mask, None, area
  return mask, (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"])), area


def servo_wrist_to_target(
    bot: ctrl.SO101SafeController,
    cams: ctrl.DualCamera,
    detect_fn,
    j_xy_uv: np.ndarray,
    start_xy: tuple[float, float],
    z_hover: float,
    uv_ref: tuple[float, float],
    gripper_open: float,
    label: str,
    max_iters: int = 10,
    tol_px: float = 14.0,
) -> tuple[float, float]:
  """Closed-loop wrist-camera visual servoing using empirical J_xy_uv."""
  cur_x = float(np.clip(start_xy[0], 0.14, 0.30))
  cur_y = float(np.clip(start_xy[1], -0.13, 0.16))
  bot.move_to_xyz(cur_x, cur_y, z_hover, gripper=gripper_open, speed_deg_s=28.0)
  time.sleep(0.25)

  for it in range(max_iters):
    img = cams.capture("wrist", flush=6)
    _, uv, area = detect_fn(img)
    ee = bot.read_ee_pos()
    if uv is None:
      print(f"  [{label}] iter {it}: target NOT visible in wrist cam (cmd=({cur_x:.3f}, {cur_y:.3f}))")
      break
    err_px = float(np.hypot(uv[0] - uv_ref[0], uv[1] - uv_ref[1]))
    print(f"  [{label}] iter {it}: cmd=({cur_x:.3f}, {cur_y:.3f}) ee=({ee[0]:.3f}, {ee[1]:.3f}) uv=({uv[0]:.1f}, {uv[1]:.1f}) err={err_px:.1f}px area={area:.0f}")
    if err_px <= tol_px:
      print(f"  [{label}] CONVERGED in {it} steps (err={err_px:.1f}px)!")
      break
    dxy = cal_lib.jacobian_step_xy(j_xy_uv, uv, uv_ref, gain=0.85, max_step_m=0.035)
    # Accumulate onto commanded (cur_x, cur_y) so servo compliance/deadband never eats the step
    cur_x = float(np.clip(cur_x + float(dxy[0]), 0.14, 0.30))
    cur_y = float(np.clip(cur_y + float(dxy[1]), -0.13, 0.16))
    bot.move_to_xyz(cur_x, cur_y, z_hover, gripper=gripper_open, speed_deg_s=24.0, min_duration=0.30)
    time.sleep(0.22)

  # Save annotated final alignment image
  img_final = cams.capture("wrist", flush=6)
  _, uv_f, _ = detect_fn(img_final)
  vis = draw_grid(img_final, step=80)
  cv2.circle(vis, (int(uv_ref[0]), int(uv_ref[1])), 8, (0, 255, 0), 2)
  if uv_f is not None:
    cv2.circle(vis, (int(uv_f[0]), int(uv_f[1])), 6, (0, 0, 255), -1)
  cv2.imwrite(str(SNAP_DIR / f"aligned_{label}_wrist.jpg"), vis)
  return cur_x, cur_y


def main() -> None:
  cal = cal_lib.load_calibration(ctrl.CALIBRATION_FILE)
  if "surface_z" not in cal or "wrist_jacobian_xy_uv" not in cal:
    raise RuntimeError("Missing workspace calibration; run calibrate_workspace.py first.")

  surface_z = float(cal["surface_z"])
  surface_z_cmd = float(cal["surface_z_cmd"])
  h_mat = np.asarray(cal["third_homography_H"], dtype=np.float64)
  j_xy_uv = np.asarray(cal["wrist_jacobian_xy_uv"], dtype=np.float64)
  z_hover = float(cal.get("wrist_hover_z", surface_z + 0.095))
  g_open = float(cal["gripper"]["open_cmd"])
  g_closed = float(cal["gripper"]["closed_cmd"])
  g_empty = float(cal["gripper"]["empty_closed"])

  # Grasp & place heights
  z_grasp = surface_z_cmd + 0.003   # flush on table, baking in compliance
  z_lift = surface_z + 0.115        # safe transit height
  z_place = surface_z_cmd + 0.025   # gentle release just above plate surface

  print(f"Loaded calibration: surface_z={surface_z:.4f}, surface_z_cmd={surface_z_cmd:.4f}, z_hover={z_hover:.4f}, z_grasp={z_grasp:.4f}")
  print(f"Gripper: open={g_open}, closed={g_closed}, empty_closed={g_empty:.2f}")

  cams = ctrl.DualCamera()
  try:
    with ctrl.SO101SafeController(default_speed_deg_s=26.0) as bot:
      # 1. Live third-person coarse localization before moving over objects
      img_start = cams.capture("third", flush=8)
      cv2.imwrite(str(SNAP_DIR / "before_third.jpg"), img_start)

      _, blue_uv, b_area = segment_blue_toy(img_start, roi=(110, 140, 440, 440))
      _, plate_uv, p_area = segment_white_plate(img_start, roi=(150, 160, 380, 340))
      if blue_uv is None or plate_uv is None:
        raise RuntimeError(f"Failed to detect objects in third cam: blue={blue_uv}, plate={plate_uv}")

      b_coarse = rgb_loc.map_homography_xy_and_yaw(blue_uv[0], blue_uv[1], h_mat)
      p_coarse = rgb_loc.map_homography_xy_and_yaw(plate_uv[0], plate_uv[1], h_mat)
      # Add small parallax seed nudge (+0.025m X) since H was calibrated 3cm above table
      plate_seed = (float(p_coarse["x_m"]) + 0.035, float(p_coarse["y_m"]) - 0.020)
      blue_seed = (float(b_coarse["x_m"]) + 0.025, float(b_coarse["y_m"]) + 0.005)
      print(f"Coarse seeds: plate={tuple(round(v, 3) for v in plate_seed)}, blue={tuple(round(v, 3) for v in blue_seed)}")

      # 2. Safe unfold
      bot.unfold(gripper=g_open)

      # 3. Pre-localize white plate with empty wrist camera (per pick-and-place skill)
      print("Pre-localizing white plate with wrist camera...")
      place_x, place_y = servo_wrist_to_target(
          bot, cams, segment_white_plate_wrist, j_xy_uv,
          plate_seed, z_hover, UV_REF_PLACE, g_open, label="plate", max_iters=8, tol_px=16.0
      )
      print(f"Locked white plate drop XY = ({place_x:.3f}, {place_y:.3f})")

      # 4. Pick blue toy with closed-loop wrist visual servoing + double grasp verification (<= 2 tries)
      grasped = False
      for attempt in range(1, 3):
        print(f"\n=== Grasp Attempt {attempt}/3 ===")
        pick_x, pick_y = servo_wrist_to_target(
            bot, cams, segment_blue_toy, j_xy_uv,
            blue_seed, z_hover, UV_REF_GRASP, g_open, label=f"blue_try{attempt}", max_iters=10, tol_px=12.0
        )
        cv2.imwrite(str(SNAP_DIR / f"pre_grasp_third_try{attempt}.jpg"), cams.capture("third", flush=6))

        # Vertical top-down descent
        print(f"Descending vertically to ({pick_x:.3f}, {pick_y:.3f}, {z_grasp:.3f})...")
        bot.move_to_xyz(pick_x, pick_y, z_grasp + 0.04, gripper=g_open, speed_deg_s=24.0)
        bot.move_to_xyz(pick_x, pick_y, z_grasp, gripper=g_open, speed_deg_s=18.0)
        time.sleep(0.20)
        cv2.imwrite(str(SNAP_DIR / f"at_grasp_third_try{attempt}.jpg"), cams.capture("third", flush=6))
        cv2.imwrite(str(SNAP_DIR / f"at_grasp_wrist_try{attempt}.jpg"), draw_grid(cams.capture("wrist", flush=6), step=80))

        # Gentle contact-based gripper closure via bundled grasp_helpers
        pose_at_grasp = bot.read_pose()

        def _cmd_grip(g_val: float) -> None:
          p = dict(pose_at_grasp)
          p["gripper"] = float(g_val)
          bot.send_pose(p)

        def _read_grip() -> float:
          return float(bot.read_pose()["gripper"])

        res_close = gh_lib.close_until_contact(
            _cmd_grip,
            _read_grip,
            open_cmd=g_open,
            closed_cmd=g_closed,
            empty_closed=g_empty,
            n_steps=16,
            settle_s=0.08,
            stall_steps=3,
            stall_frac=0.015,
            hold_extra_frac=0.06,
            tol_frac=0.07,
        )
        print("Post-close grasp check:", res_close)
        if not res_close["grasped"]:
          print("Post-close check FAILED (empty jaw) — opening & retrying!")
          bot.move_to_xyz(pick_x, pick_y, z_hover, gripper=g_open, speed_deg_s=24.0)
          continue

        g_hold = float(res_close["g_hold"])
        # Lift vertically and verify grasp AGAIN post-lift
        print(f"Lifting vertically to z={z_lift:.3f}m holding gripper={g_hold:.1f}%...")
        bot.move_to_xyz(pick_x, pick_y, z_lift, gripper=g_hold, speed_deg_s=20.0)
        time.sleep(0.25)

        post_lift = gh_lib.verify_grasp(_read_grip, g_empty, g_open, tol_frac=0.07)
        print("Post-lift grasp check:", post_lift)
        cv2.imwrite(str(SNAP_DIR / f"post_lift_third_try{attempt}.jpg"), cams.capture("third", flush=6))
        if post_lift["grasped"]:
          grasped = True
          break
        print("Post-lift check FAILED (slipped) — opening & retrying!")
        bot.move_to_xyz(pick_x, pick_y, z_hover, gripper=g_open, speed_deg_s=24.0)

      if not grasped:
        raise RuntimeError("Failed to grasp blue toy after 3 attempts.")

      # 5. Transit to white plate, descend vertically, release gently, retreat vertically first
      print(f"\nTransiting to white plate ({place_x:.3f}, {place_y:.3f}, {z_lift:.3f})...")
      bot.move_to_xyz(place_x, place_y, z_lift, gripper=g_hold, speed_deg_s=24.0)
      print(f"Descending to place height z={z_place:.3f}m...")
      bot.move_to_xyz(place_x, place_y, z_place, gripper=g_hold, speed_deg_s=18.0)
      time.sleep(0.15)

      # Release gently
      p_rel = bot.read_pose()
      p_rel["gripper"] = g_open
      bot.move_joints(p_rel, speed_deg_s=35.0, min_duration=0.6)
      time.sleep(0.30)

      # Vertical retreat FIRST before parking
      print("Retreating vertically...")
      bot.move_to_xyz(place_x, place_y, z_lift, gripper=g_open, speed_deg_s=24.0)
      time.sleep(0.25)

    # After context exits (safely parked & settled), capture final verification photos!
    time.sleep(0.5)
    cv2.imwrite(str(SNAP_DIR / "after_third.jpg"), cams.capture("third", flush=8))
    cv2.imwrite(str(SNAP_DIR / "after_wrist.jpg"), cams.capture("wrist", flush=8))
    print("Saved post-settle verification images: after_third.jpg, after_wrist.jpg")
  finally:
    cams.close()


if __name__ == "__main__":
  main()
