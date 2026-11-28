"""Location of the 360 probe (printed marker `hardware.probe.marker`) and chair placement instructions.

During the empty calibration the probe is placed where the presenter's head will be: its position gives the
camera -> presenter distance (focus) and the presenter -> screen gap (moire) before the presenter sits down.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from studio.contracts import CameraModel, Config, Instruction, ProbePosition, TVPose
from studio.geometry.calculator import ceil_cm
from studio.geometry.frames import floor_y_m, points_m_to_tv_px
from studio.geometry.optics import gap_for_tv_blur_fixed_tv, tv_blur_px
from studio.geometry.pose import detect_markers, marker_module_px, refine_square_corners

STEP = "placement"


def exclusion_zone_tv_px(center_tv: np.ndarray, radius_m: float, C: np.ndarray, cfg: Config,
                         n_points: int = 48) -> list[list[float]]:
    """Polygon (TV pixels) of the shadow, seen from C, of the sphere (center, radius) on the plane Z = 0.

    The cone from C tangent to the sphere touches it along a circle; each point of that circle is projected onto
    the panel along its ray from C. Empty list when no projection is possible (camera inside the sphere, or a
    tangent ray that does not reach the panel).
    """
    P = np.asarray(center_tv, np.float64)
    C = np.asarray(C, np.float64)
    v = P - C
    d = float(np.linalg.norm(v))
    if d <= radius_m or C[2] <= 0:
        return []
    u = v / d
    circle_center = C + u * (d - radius_m ** 2 / d)
    circle_radius = radius_m * np.sqrt(d * d - radius_m ** 2) / d
    a = np.cross(u, [0.0, 1.0, 0.0])
    if np.linalg.norm(a) < 1e-9:
        a = np.cross(u, [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(u, a)
    th = np.linspace(0, 2 * np.pi, n_points, endpoint=False)[:, None]
    Q = circle_center + circle_radius * (np.cos(th) * a + np.sin(th) * b)
    dz = Q[:, 2] - C[2]
    if np.any(dz >= 0):     # a tangent ray does not go towards the panel
        return []
    s = -C[2] / dz
    pts = C + s[:, None] * (Q - C)
    return points_m_to_tv_px(pts, cfg).tolist()


def stand_zone_tv_px(center_tv: np.ndarray, radius_m: float, C: np.ndarray, cfg: Config) -> list[list[float]]:
    """Quadrilateral (TV pixels) of the shadow, seen from C, of the vertical stand from the probe down to the floor.

    The stand is a vertical cylinder of radius `radius_m` at the probe's depth; its shadow on the panel is the
    projection of the segment probe -> floor, widened by the magnification D / (D - z).
    """
    P = np.asarray(center_tv, np.float64)
    C = np.asarray(C, np.float64)
    if C[2] <= P[2] or C[2] <= 0:
        return []
    F = np.array([P[0], floor_y_m(cfg), P[2]])

    def on_panel(Q: np.ndarray) -> np.ndarray:
        s = C[2] / (C[2] - Q[2])
        return C[:2] + s * (Q[:2] - C[:2])

    p, f = on_panel(P), on_panel(F)
    d = f - p
    if np.linalg.norm(d) < 1e-9:
        return []
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    w = radius_m * C[2] / (C[2] - P[2])
    quad = np.array([p + w * n, f + w * n, f - w * n, p - w * n])
    return points_m_to_tv_px(np.column_stack([quad, np.zeros(4)]), cfg).tolist()


def union_polygon_tv_px(polygons: list[list[list[float]]], cfg: Config, margin_px: int = 64) -> list[list[float]]:
    """Outer contour (TV pixels) of the union of polygons, rasterised on the panel (plus a margin around it)."""
    polys = [np.asarray(p, np.float64).reshape(-1, 2) for p in polygons if len(p) >= 3]
    if not polys:
        return []
    W, H = cfg.hardware.tv.resolution_px
    m = margin_px
    canvas = np.zeros((H + 2 * m, W + 2 * m), np.uint8)
    for p in polys:
        q = np.clip(p + m, -4 * (W + H), 4 * (W + H))
        cv2.fillPoly(canvas, [np.round(q * 16).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=4)
    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    c = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64) - m
    return c.tolist()


def locate_probe(image: np.ndarray, camera: CameraModel, pose: TVPose, cfg: Config) -> Optional[ProbePosition]:
    """Probe position in the TV frame, from its marker (solvePnP IPPE_SQUARE). None when the marker is not visible.

    `camera_distance_m` is the distance from the camera centre to the marker centre and `camera_z_m` its depth (camera
    z: the focus distance, the probe standing where the presenter's head will be); `screen_gap_m` is the Z of the
    marker centre in the TV frame; `exclusion_zone_tv_px` is the shadow, seen from the camera, of a sphere of
    `hardware.probe.exclusion_radius_m` around the marker centre, projected onto the panel, united with the shadow
    of its stand (`hardware.probe.stand_radius_m`, down to the floor).
    """
    mk = cfg.hardware.probe.marker
    dets = [c for i, c in detect_markers(image, mk.dictionary) if i == mk.id]
    if not dets:
        return None
    corners = refine_square_corners(image, dets[0], marker_module_px(dets[0], mk.dictionary))
    s = mk.size_m / 2.0
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)
    K, dist = camera.K_np(), camera.dist_np()
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    center_cam = np.asarray(tvec, np.float64).reshape(3)
    R, t = pose.R(), pose.t()
    center_tv = R.T @ (center_cam - t)
    C = pose.camera_center_tv()
    zone = exclusion_zone_tv_px(center_tv, cfg.hardware.probe.exclusion_radius_m, C, cfg)
    stand = stand_zone_tv_px(center_tv, cfg.hardware.probe.stand_radius_m, C, cfg)
    if zone and stand:
        zone = union_polygon_tv_px([zone, stand], cfg)
    return ProbePosition(position_tv_m=center_tv.tolist(), camera_distance_m=float(np.linalg.norm(center_cam)),
                         screen_gap_m=float(center_tv[2]), exclusion_zone_tv_px=zone,
                         camera_z_m=float(center_cam[2]))


def placement_instructions(position: ProbePosition, cfg: Config,
                           camera_to_tv_m: Optional[float] = None) -> list[Instruction]:
    """Chair placement instructions from the probe position (moire side).

    `camera_to_tv_m` (D, Z component of the camera centre in the TV frame): defaults to probe distance + gap.
    The chair moves, camera and TV stay fixed: D is constant.
    """
    t = cfg.thresholds
    g = position.screen_gap_m
    d_s = position.camera_distance_m
    D = d_s + g if camera_to_tv_m is None else float(camera_to_tv_m)
    if g <= 0:
        return [Instruction(text="The probe seems to be behind the screen plane: check the geometry calibration.",
                            level="alert", step=STEP)]
    blur = float(tv_blur_px(g, cfg, d_s))
    if blur < t.tv_blur_target_px:
        g_target = float(gap_for_tv_blur_fixed_tv(t.tv_blur_target_px, cfg, D))
        level = "alert" if blur < t.tv_blur_min_px else "action"
        return [Instruction(text="Move the chair back by {cm} cm: too close to the screen for moire", level=level,
                            step=STEP, params={"cm": ceil_cm(g_target - g)}),
                Instruction(text="Panel blur: {blur} TV pixels (target {target}, minimum {minimum}).", level="info",
                            step=STEP, params={"blur": round(blur, 1), "target": round(t.tv_blur_target_px, 1),
                                               "minimum": round(t.tv_blur_min_px, 1)})]
    return [Instruction(text="Placement OK: {cm} cm from the screen, panel blur {blur} TV pixels.", level="info",
                        step=STEP, params={"cm": int(round(g * 100)), "blur": round(blur, 1)})]
