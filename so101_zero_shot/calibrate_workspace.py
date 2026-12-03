#!/usr/bin/env python3
"""Stage 1: Safe SO-101 workspace calibration using Robotics plugin helpers.

Measures and caches in .robot_calibration.json:
  1. Gripper empty_closed, open_cmd, closed_cmd
  2. Table height surface_z and surface_z_cmd via probe_surface_z (clear patch)
  3. Third-person camera coarse homography H via fit_plane_homography (4 pts)
  4. Wrist camera local Jacobian J_xy_uv via fit_wrist_jacobian (2 orthogonal nudges)

Saves visual verification overlays to snaps/cal_*.jpg.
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
import rgb_localization as rgb_loc  # noqa: E402

SNAP_DIR = pathlib.Path("/home/xiao/vla/so101_zero_shot/snaps")
SNAP_DIR.mkdir(parents=True, exist_ok=True)


def segment_blue_toy(bgr: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> tuple[np.ndarray, tuple[float, float] | None, float]:
  """Segments bright cyan/blue toy in HSV and returns (mask, (u,v), area)."""
  hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
  mask = cv2.inRange(hsv, np.array([82, 75, 45]), np.array([128, 255, 255]))
  if roi is not None:
    x0, y0, x1, y1 = roi
    rm = np.zeros_like(mask)
    rm[y0:y1, x0:x1] = 255
    mask = cv2.bitwise_and(mask, rm)
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
  mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
  mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
  cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  if not cnts:
    return mask, None, 0.0
  best = max(cnts, key=cv2.contourArea)
  area = float(cv2.contourArea(best))
  if area < 120.0:
    return mask, None, area
  m = cv2.moments(best)
  if m["m00"] < 1e-6:
    return mask, None, area
  return mask, (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"])), area


def segment_white_plate(bgr: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[np.ndarray, tuple[float, float] | None, float]:
  """Segments bright low-saturation white circular plate inside table ROI."""
  hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
  mask = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 65, 255]))
  x0, y0, x1, y1 = roi
  rm = np.zeros_like(mask)
  rm[y0:y1, x0:x1] = 255
  mask = cv2.bitwise_and(mask, rm)
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
  mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
  mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
  cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  if not cnts:
    return mask, None, 0.0
  best = max(cnts, key=cv2.contourArea)
  area = float(cv2.contourArea(best))
  if area < 400.0:
    return mask, None, area
  m = cv2.moments(best)
  if m["m00"] < 1e-6:
    return mask, None, area
  return mask, (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"])), area


def detect_moving_fingertip(img_closed: np.ndarray, img_open: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[float, float]:
  """Detects moving gripper fingertip centroid via absdiff(closed, open)."""
  diff = cv2.absdiff(cv2.GaussianBlur(img_closed, (5, 5), 0), cv2.GaussianBlur(img_open, (5, 5), 0))
  gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
  x0, y0, x1, y1 = roi
  rm = np.zeros_like(gray)
  rm[y0:y1, x0:x1] = 255
  gray = cv2.bitwise_and(gray, rm)
  _, bw = cv2.threshold(gray, 22, 255, cv2.THRESH_BINARY)
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
  bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
  bw = cv2.dilate(bw, kernel, iterations=2)
  cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  if not cnts:
    raise RuntimeError("No fingertip motion detected in absdiff!")
  best = max(cnts, key=cv2.contourArea)
  m = cv2.moments(best)
  return float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"])


def draw_grid(bgr: np.ndarray, step: int = 80) -> np.ndarray:
  vis = bgr.copy()
  h, w = vis.shape[:2]
  for x in range(0, w, step):
    cv2.line(vis, (x, 0), (x, h), (0, 200, 0), 1)
    cv2.putText(vis, str(x), (x + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
  for y in range(0, h, step):
    cv2.line(vis, (0, y), (w, y), (0, 200, 0), 1)
    cv2.putText(vis, str(y), (2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
  return vis


def main() -> None:
  cams = ctrl.DualCamera()
  cal_data = cal_lib.load_calibration(ctrl.CALIBRATION_FILE)
  try:
    with ctrl.SO101SafeController(default_speed_deg_s=26.0) as bot:
      # 0. Capture clean initial third-person view before moving arm over objects
      img_third_init = cams.capture("third", flush=8)
      cal_data["third_border_fp"] = cal_lib.border_fingerprint(img_third_init)

      # Table ROI in third-person image (excludes background wardrobe/bed/arm base)
      table_roi_third = (110, 140, 440, 440)
      _, blue_uv_third, blue_area = segment_blue_toy(img_third_init, roi=table_roi_third)
      _, plate_uv_third, plate_area = segment_white_plate(img_third_init, roi=(150, 160, 380, 340))
      print(f"Initial third-cam: blue_toy={blue_uv_third} (area={blue_area:.0f}), white_plate={plate_uv_third} (area={plate_area:.0f})")

      # 1. Safe unfold to pre-park, then clear patch (0.20, -0.07)
      bot.unfold(gripper=75.0)
      probe_xy = (0.20, -0.07)
      bot.move_to_xyz(probe_xy[0], probe_xy[1], 0.085, gripper=75.0, speed_deg_s=25.0)

      # 2. Measure gripper empty_closed in free air
      print("Measuring gripper empty_closed...")
      p_now = bot.read_pose()
      p_now["gripper"] = 5.0
      bot.move_joints(p_now, speed_deg_s=35.0, min_duration=0.8)
      time.sleep(0.25)
      empty_closed = bot.read_pose()["gripper"]
      print(f"Measured gripper_empty_closed = {empty_closed:.2f}%")
      cal_data["gripper"] = {
          "open_cmd": 78.0,
          "closed_cmd": max(0.0, empty_closed - 2.0),
          "empty_closed": float(empty_closed),
      }

      # 3. Probe table surface height via bundled probe_surface_z (mode="compliant")
      print(f"Probing table height over clear patch {probe_xy}...")

      def _move_z(z_cmd: float) -> None:
        bot.move_to_xyz(probe_xy[0], probe_xy[1], z_cmd, gripper=empty_closed, speed_deg_s=18.0, min_duration=0.20)
        time.sleep(0.10)

      def _read_z() -> float:
        z_fk = float(bot.read_ee_pos()[2])
        return z_fk

      z_res = cal_lib.probe_surface_z(
          _move_z,
          _read_z,
          z_start=0.015,
          z_min=-0.110,
          mode="compliant",
          step_m=0.004,
          min_upward_err_m=0.005,
          stall_steps=2,
          retreat_m=0.065,
      )
      print("Surface Z probe result:", z_res)
      cal_data["surface_z"] = float(z_res["surface_z"])
      cal_data["surface_z_cmd"] = float(z_res["surface_z_cmd"])
      cal_data["free_air_droop_z"] = float(z_res["free_air_droop_z"])

      # 4. Coarse third-person homography at z_cal = surface_z + 0.030 (safely above plate & toy)
      z_cal = float(z_res["surface_z"]) + 0.030
      cal_pts_xy = [
          (0.19, -0.07),
          (0.28, -0.07),
          (0.28, 0.08),
          (0.19, 0.08),
      ]
      pts_uv = []
      pts_xy_meas = []
      vis_third = img_third_init.copy()

      print(f"Calibrating 4-point coarse homography at z={z_cal:.3f}m...")
      for idx, (tx, ty) in enumerate(cal_pts_xy):
        bot.move_to_xyz(tx, ty, z_cal + 0.04, gripper=empty_closed, speed_deg_s=28.0)
        bot.move_to_xyz(tx, ty, z_cal, gripper=empty_closed, speed_deg_s=22.0)
        time.sleep(0.20)
        ee_meas = bot.read_ee_pos()
        img_c = cams.capture("third", flush=6)

        # Open jaws wide for clean absdiff
        p_open = bot.read_pose()
        p_open["gripper"] = 85.0
        bot.move_joints(p_open, speed_deg_s=45.0, min_duration=0.45)
        time.sleep(0.20)
        img_o = cams.capture("third", flush=6)

        u, v = detect_moving_fingertip(img_c, img_o, roi=(70, 90, 500, 460))
        pts_uv.append([u, v])
        pts_xy_meas.append([float(ee_meas[0]), float(ee_meas[1])])
        print(f"  Pt {idx}: fk=({ee_meas[0]:.3f}, {ee_meas[1]:.3f}, {ee_meas[2]:.3f}) -> uv=({u:.1f}, {v:.1f})")
        cv2.circle(vis_third, (int(round(u)), int(round(v))), 6, (0, 255, 255), -1)
        cv2.putText(vis_third, f"P{idx}", (int(round(u)) + 6, int(round(v))), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        # Lift before transiting to next point
        bot.move_to_xyz(tx, ty, z_cal + 0.04, gripper=empty_closed, speed_deg_s=28.0)

      h_mat = rgb_loc.fit_plane_homography(np.array(pts_uv), np.array(pts_xy_meas))
      cal_data["third_homography_H"] = h_mat
      cal_data["third_homography_z"] = float(z_cal)

      # Predict coarse XY of blue toy and white plate
      if blue_uv_third is not None:
        b_map = rgb_loc.map_homography_xy_and_yaw(blue_uv_third[0], blue_uv_third[1], h_mat)
        print(f"Coarse H -> blue_toy XY = ({b_map['x_m']:.3f}, {b_map['y_m']:.3f})")
        cv2.circle(vis_third, (int(blue_uv_third[0]), int(blue_uv_third[1])), 8, (255, 0, 0), 2)
      else:
        b_map = None
      if plate_uv_third is not None:
        p_map = rgb_loc.map_homography_xy_and_yaw(plate_uv_third[0], plate_uv_third[1], h_mat)
        print(f"Coarse H -> white_plate XY = ({p_map['x_m']:.3f}, {p_map['y_m']:.3f})")
        cv2.circle(vis_third, (int(plate_uv_third[0]), int(plate_uv_third[1])), 8, (0, 255, 0), 2)
      cv2.imwrite(str(SNAP_DIR / "cal_homography.jpg"), vis_third)

      # 5. Wrist camera Jacobian calibration over blue toy (2 orthogonal +2cm nudges)
      if b_map is not None:
        z_hover = float(z_res["surface_z"]) + 0.095
        bx = float(np.clip(b_map["x_m"], 0.17, 0.29))
        by = float(np.clip(b_map["y_m"], -0.12, 0.14))
        print(f"Hovering wrist camera over coarse blue toy ({bx:.3f}, {by:.3f}, {z_hover:.3f})...")
        bot.move_to_xyz(bx, by, z_hover, gripper=78.0, speed_deg_s=26.0)
        time.sleep(0.30)
        ee0 = bot.read_ee_pos()
        w0 = cams.capture("wrist", flush=8)
        _, uv0, a0 = segment_blue_toy(w0)
        vis_w0 = draw_grid(w0, step=80)
        if uv0 is not None:
          cv2.circle(vis_w0, (int(uv0[0]), int(uv0[1])), 7, (0, 0, 255), -1)
        cv2.imwrite(str(SNAP_DIR / "cal_wrist_hover0.jpg"), vis_w0)
        print(f"  Wrist hover0: ee={np.round(ee0, 4)}, blue_uv={uv0}, area={a0:.0f}")

        # Nudge +X by 2.0 cm (or -X if near reach edge)
        dx_cmd = -0.020 if bx > 0.26 else 0.020
        bot.move_to_xyz(bx + dx_cmd, by, z_hover, gripper=78.0, speed_deg_s=22.0)
        time.sleep(0.25)
        ee_x = bot.read_ee_pos()
        wx = cams.capture("wrist", flush=8)
        _, uv_x, ax = segment_blue_toy(wx)
        print(f"  Wrist nudgeX: ee={np.round(ee_x, 4)}, blue_uv={uv_x}, area={ax:.0f}")

        # Return then nudge +Y by 2.0 cm (or -Y if near edge)
        dy_cmd = -0.020 if by > 0.11 else 0.020
        bot.move_to_xyz(bx, by + dy_cmd, z_hover, gripper=78.0, speed_deg_s=22.0)
        time.sleep(0.25)
        ee_y = bot.read_ee_pos()
        wy = cams.capture("wrist", flush=8)
        _, uv_y, ay = segment_blue_toy(wy)
        print(f"  Wrist nudgeY: ee={np.round(ee_y, 4)}, blue_uv={uv_y}, area={ay:.0f}")

        if uv0 is not None and uv_x is not None and uv_y is not None:
          duv_dx = (uv_x[0] - uv0[0], uv_x[1] - uv0[1])
          duv_dy = (uv_y[0] - uv0[0], uv_y[1] - uv0[1])
          step_x_meas = float(ee_x[0] - ee0[0])
          step_y_meas = float(ee_y[1] - ee0[1])
          j_xy_uv = cal_lib.fit_wrist_jacobian(duv_dx, duv_dy, step_x_meas, step_y_meas)
          cal_data["wrist_jacobian_xy_uv"] = j_xy_uv
          cal_data["wrist_hover_z"] = float(z_hover)
          print("Fitted wrist J_xy_uv:\n", j_xy_uv)
        else:
          print("WARNING: Blue toy not detected in all 3 wrist frames; inspect cal_wrist_hover0.jpg!")

      cal_lib.save_calibration(ctrl.CALIBRATION_FILE, cal_data)
      print(f"Saved workspace calibration -> {ctrl.CALIBRATION_FILE}")
  finally:
    cams.close()


if __name__ == "__main__":
  main()
