"""Setup Calculator: the geometric formulas of the setup, moire verdict and installation instructions.

Heights from the floor, distances in metres. c = camera height, d_s = camera -> presenter, g = presenter -> screen,
D = d_s + g = camera -> screen. Projection on the TV plane of a point at height h and distance d from the camera:
y_TV(h) = c + (h − c)·D/d. Seam (pinhole, horizontal camera): y_px = c_y − f_y·(top_of_screen − c)/D.

Instructions are English templates with parameters (`Instruction.params`), translated at display time
(French catalog: locales/fr/geometry.json). `compute(..., locale=...)` returns them already translated.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from studio.contracts import CameraModel, Config, Instruction, SetupAssumptions, SetupResult, TVPose
from studio.geometry.camera import estimated_camera
from studio.geometry.optics import gap_for_tv_blur, gap_for_tv_blur_fixed_tv, tv_blur_px

STEP = "setup"


def ceil_cm(x_m: float) -> int:
    """Distance in whole centimetres, rounded up (an instruction must be enough), at least 1."""
    return max(1, int(math.ceil(round(x_m * 100.0, 6))))


def project_on_tv(h: float, c: float, D: float, d: float) -> float:
    """Height (from the floor) where the ray camera -> point (height h, distance d) crosses the TV plane."""
    return c + (h - c) * D / d


def _verdict(blur: float, cfg: Config) -> str:
    t = cfg.thresholds
    if blur >= t.tv_blur_target_px:
        return "ok"
    if blur >= t.tv_blur_min_px:
        return "borderline"
    return "risk"


def _numbers(a: SetupAssumptions, cfg: Config, camera: CameraModel) -> dict:
    tv = cfg.hardware.tv
    K = camera.K_np()
    fx, fy, cy = K[0, 0], K[1, 1], K[1, 2]
    c, d_s, g = a.camera_height_m, a.camera_to_presenter_m, a.presenter_to_screen_m
    D = d_s + g
    w_tv, h_tv = tv.active_area_m
    bottom = tv.active_bottom_height_m
    top = bottom + h_tv
    head_on_tv = project_on_tv(a.head_top_height_m, c, D, d_s)
    seam_px = cy - fy * (top - c) / D
    head_px = cy - fy * (a.head_top_height_m - c) / d_s
    blur = float(tv_blur_px(g, cfg, d_s))
    table_on_tv = project_on_tv(a.table_height_m, c, D, a.camera_to_table_m)
    field = (D * camera.width / fx, D * camera.height / fy)
    return dict(c=c, d_s=d_s, g=g, D=D, w_tv=w_tv, h_tv=h_tv, bottom=bottom, top=top, head_on_tv=head_on_tv,
                top_min=head_on_tv + a.head_margin_m, seam_px=seam_px, head_px=head_px, blur=blur,
                table_on_tv=table_on_tv, field=field)


def setup_instructions(assumptions: SetupAssumptions, cfg: Config,
                       camera: Optional[CameraModel] = None) -> list[Instruction]:
    """Installation instructions (English templates + params) for the given assumptions."""
    a = assumptions
    cam = camera if camera is not None else estimated_camera(cfg)
    n = _numbers(a, cfg, cam)
    t = cfg.thresholds
    c, d_s, g, D = n["c"], n["d_s"], n["g"], n["D"]
    out: list[Instruction] = []

    # Moire: the chair moves, camera and TV stay fixed (D constant).
    verdict = _verdict(n["blur"], cfg)
    g_target = float(gap_for_tv_blur_fixed_tv(t.tv_blur_target_px, cfg, D))
    if verdict != "ok":
        out.append(Instruction(text="Move the chair back by {cm} cm: too close to the screen for moire",
                               level="alert" if verdict == "risk" else "action", step=STEP,
                               params={"cm": ceil_cm(g_target - g)}))
        out.append(Instruction(text="Panel blur: {blur} TV pixels (target {target}, minimum {minimum}).",
                               level="info", step=STEP,
                               params={"blur": round(n["blur"], 1), "target": round(t.tv_blur_target_px, 1),
                                       "minimum": round(t.tv_blur_min_px, 1)}))

    # Head: its projection must stay below the top of the screen, with the margin.
    if n["top"] < n["top_min"] - 1e-9:
        missing = n["top_min"] - n["top"]
        out.append(Instruction(
            text="The head projects to {head} m on the TV: the top of the screen must be at least {required} m "
                 "above the floor (it is at {actual} m).",
            level="alert", step=STEP,
            params={"head": round(n["head_on_tv"], 3), "required": round(n["top_min"], 3),
                    "actual": round(n["top"], 3)}))
        out.append(Instruction(text="Raise the TV by {cm} cm", level="action", step=STEP,
                               params={"cm": ceil_cm(missing)}))
        if D / d_s > 1:
            out.append(Instruction(text="Or raise the camera by {cm} cm", level="action", step=STEP,
                                   params={"cm": ceil_cm(missing / (D / d_s - 1))}))
        # Moving the presenter closer to the screen lowers the projection of the head, if moire allows it.
        h_rel = a.head_top_height_m - c
        available = n["top"] - a.head_margin_m - c
        if h_rel > 0 and available > 0:
            g_max = D - h_rel * D / available
            if g_target <= g_max < g:
                out.append(Instruction(text="Or move the chair {cm} cm closer to the screen", level="action",
                                       step=STEP, params={"cm": ceil_cm(g - g_max)}))

    # Head margin in the image, in pixels.
    margin_px = n["head_px"] - n["seam_px"]
    if margin_px < t.head_margin_px:
        out.append(Instruction(text="Head margin below the seam: {px} px (minimum {minimum} px).", level="action",
                               step=STEP, params={"px": int(round(margin_px)), "minimum": int(round(t.head_margin_px))}))

    # Table: it must hide the bottom of the screen.
    if n["table_on_tv"] < n["bottom"]:
        required_h = c + (n["bottom"] - c) * a.camera_to_table_m / D
        out.append(Instruction(text="The table does not hide the bottom of the screen: raise it by {cm} cm",
                               level="action", step=STEP, params={"cm": ceil_cm(required_h - a.table_height_m)}))
        if c > a.table_height_m and c > n["bottom"]:
            required_d = (c - a.table_height_m) * D / (c - n["bottom"])
            if a.camera_to_table_m < required_d < d_s:
                out.append(Instruction(text="Or move the table {cm} cm further from the camera", level="action",
                                       step=STEP, params={"cm": ceil_cm(required_d - a.camera_to_table_m)}))

    if n["field"][0] > n["w_tv"]:
        out.append(Instruction(
            text="The field at the TV plane ({field} m) is wider than the screen ({width} m): a side extension is "
                 "needed, or move the camera closer.",
            level="action", step=STEP, params={"field": round(n["field"][0], 2), "width": round(n["w_tv"], 2)}))

    if not out:
        out.append(Instruction(text="Setup OK: seam, head margin, table and moire are all fine.", level="info",
                               step=STEP))
    return out


def compute(assumptions: SetupAssumptions, cfg: Config, camera: Optional[CameraModel] = None,
            locale: str = "en") -> SetupResult:
    """Compute the setup for the given assumptions (estimated camera of the config by default).

    `instructions` are translated into `locale` (English by default); use `setup_instructions` for the structured
    (untranslated) form.
    """
    from studio.i18n import tr

    a = assumptions
    cam = camera if camera is not None else estimated_camera(cfg)
    n = _numbers(a, cfg, cam)
    t = cfg.thresholds
    seam_pct = 100.0 * (n["seam_px"] + 0.5) / cam.height   # the top edge of the image is at y = -0.5
    instructions = [tr(i.text, locale, **i.params) for i in setup_instructions(a, cfg, cam)]
    return SetupResult(
        head_on_tv_m=float(n["head_on_tv"]), screen_top_min_m=float(n["top_min"]),
        screen_top_actual_m=float(n["top"]), head_margin_on_tv_m=float(n["top"] - n["head_on_tv"]),
        field_at_tv_m=(float(n["field"][0]), float(n["field"][1])),
        seam_px=float(n["seam_px"]), seam_pct=float(seam_pct), tv_blur_px=float(n["blur"]),
        min_gap_2px_m=float(gap_for_tv_blur(t.tv_blur_min_px, cfg, n["d_s"])),
        min_gap_3px_m=float(gap_for_tv_blur(t.tv_blur_target_px, cfg, n["d_s"])),
        table_hides_bottom=bool(n["table_on_tv"] >= n["bottom"]), table_on_tv_m=float(n["table_on_tv"]),
        side_extension_needed=bool(n["field"][0] > n["w_tv"]), moire_verdict=_verdict(n["blur"], cfg),
        instructions=instructions)


def pose_from_assumptions(assumptions: SetupAssumptions, cfg: Config) -> tuple[CameraModel, TVPose]:
    """Estimated camera and "assumed" pose: C = (0, c − (active_bottom + h/2), D), R = diag(1, −1, −1), t = −R·C."""
    tv = cfg.hardware.tv
    a = assumptions
    D = a.camera_to_presenter_m + a.presenter_to_screen_m
    C = np.array([0.0, a.camera_height_m - (tv.active_bottom_height_m + tv.active_area_m[1] / 2.0), D])
    R = np.diag([1.0, -1.0, -1.0])
    t = -R @ C
    return estimated_camera(cfg), TVPose(rvec=[math.pi, 0.0, 0.0], tvec=t.tolist())
