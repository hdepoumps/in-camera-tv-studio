"""Pose of the TV relative to the camera, from the geometry markers shown on the panel.

Convention: X_cam = R · X_tv + t (solvePnP). Detected corners are RAW (distorted) camera pixels; solvePnP accounts
for the distortion through (K, dist).
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from studio.contracts import CameraModel, Config, PoseResult, TVPose
from studio.geometry import GeometryError
from studio.geometry.camera import to_gray, undistort_px
from studio.geometry.frames import tv_px_to_points_m
from studio.image_io import srgb_to_linear

Detection = tuple[int, np.ndarray]   # (id, corners (4, 2) in RAW camera pixels, ArUco order TL, TR, BR, BL)


class PoseError(GeometryError):
    """Not enough markers (or a degenerate configuration) to estimate the TV pose."""


def _detector(dictionary_name: str, window: Optional[int] = None) -> cv2.aruco.ArucoDetector:
    from studio.patterns.layout import dictionary

    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    if window is not None:
        params.cornerRefinementWinSize = int(window)
    params.cornerRefinementMaxIterations = 100
    params.cornerRefinementMinAccuracy = 0.001
    return cv2.aruco.ArucoDetector(dictionary(dictionary_name), params)


def detect_markers(image: np.ndarray, dictionary_name: str, window: Optional[int] = None) -> list[Detection]:
    """Generic ArUco detection with sub-pixel corner refinement. RGB (or grey) image."""
    corners, ids, _ = _detector(dictionary_name, window).detectMarkers(to_gray(image))
    if ids is None:
        return []
    return [(int(i), np.asarray(c, np.float64).reshape(4, 2)) for c, i in zip(corners, np.asarray(ids).ravel())]


def _linear_luma(image: np.ndarray) -> np.ndarray:
    """float32 (H, W) luminance in (approximately) linear light: sRGB decode, then Rec.709 weights."""
    img = np.asarray(image)
    if img.dtype == np.uint8:
        x = img.astype(np.float32) / 255.0
    elif np.issubdtype(img.dtype, np.integer):
        x = img.astype(np.float32) / 65535.0
    else:
        x = img.astype(np.float32)
    lin = srgb_to_linear(x)
    if lin.ndim == 3:
        lin = lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722
    return np.ascontiguousarray(lin, dtype=np.float32)


def refine_square_corners(image: np.ndarray, corners: np.ndarray, module_px: float,
                          iterations: int = 3) -> np.ndarray:
    """Unbiased sub-pixel corners of a dark square on a light background (outer edge of a marker's black border).

    Blur shifts the edge of a dark square inwards in the ENCODED image (the 50 % encoded level is about 20 % in
    light), so the marker looks smaller and its distance is over-estimated (about 1.5 % for a 5 cm marker at 2 m).
    Here each side is located in linear light: along profiles normal to the side, the edge is where the intensity
    equals the mean of the two levels sampled symmetrically about it (exact for a symmetric blur); a line is fitted
    to the edge points of each side and the corners are the intersections of consecutive lines.
    `module_px`: approximate size of one marker module (the black border is one module wide).
    """
    lum = _linear_luma(image)
    c = np.asarray(corners, np.float64).reshape(4, 2)
    centre = c.mean(axis=0)
    h = max(1.5, 0.45 * module_px)            # profile half-length: stays inside the black border
    s = np.arange(-h, h + 1e-9, 0.25)
    n_ref = max(1, int(round(0.3 * h / 0.25)))
    lines: list[tuple[np.ndarray, np.ndarray]] = []   # (point, unit direction) per side
    for k in range(4):
        a, b = c[k], c[(k + 1) % 4]
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 4:
            return c
        t = d / L
        nrm = np.array([t[1], -t[0]])
        if np.dot(nrm, (a + b) / 2 - centre) < 0:
            nrm = -nrm                             # outwards (towards the light background)
        along = np.arange(0.15 * L, 0.85 * L, 0.5)
        offset = 0.0                                # edge position along the normal (line through a, b)
        p0, direction = a, t
        for _ in range(iterations):
            base = p0[None, :] + along[:, None] * direction[None, :] + offset * nrm[None, :]
            pts = base[:, None, :] + s[None, :, None] * nrm[None, None, :]
            prof = cv2.remap(lum, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            lo = prof[:, :n_ref].mean(axis=1)
            hi = prof[:, -n_ref:].mean(axis=1)
            mid = (lo + hi) / 2
            edge = []
            for i in range(len(along)):
                if hi[i] - lo[i] < 1e-3:
                    continue
                above = np.flatnonzero(prof[i] >= mid[i])
                if not len(above) or above[0] == 0:
                    continue
                j = above[0]
                y0, y1 = prof[i, j - 1], prof[i, j]
                f = (mid[i] - y0) / (y1 - y0) if y1 != y0 else 0.5
                edge.append(base[i] + (s[j - 1] + f * (s[j] - s[j - 1])) * nrm)
            if len(edge) < 5:
                return c
            e = np.asarray(edge)
            m = e.mean(axis=0)
            _, _, vt = np.linalg.svd(e - m)
            direction = vt[0] if np.dot(vt[0], t) >= 0 else -vt[0]
            # restart the profiles from the fitted line (offset measured from it)
            p0 = m - np.dot(m - a, direction) * direction
            offset = 0.0
        lines.append((p0, direction))
    out = np.zeros((4, 2))
    for k in range(4):
        (p, u), (q, v) = lines[k - 1], lines[k]   # side k-1 ends at corner k, side k starts there
        A = np.array([u, -v]).T
        if abs(np.linalg.det(A)) < 1e-9:
            return c
        lam = np.linalg.solve(A, q - p)
        out[k] = p + lam[0] * u
    if np.max(np.linalg.norm(out - c, axis=1)) > 0.5 * module_px:   # refinement went astray
        return c
    return out


def marker_module_px(corners: np.ndarray, dictionary_name: str) -> float:
    """Approximate size (px) of one module of a detected marker (bits + 2 border modules per side)."""
    from studio.patterns.layout import dictionary

    c = np.asarray(corners, np.float64).reshape(4, 2)
    side = float(np.mean(np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)))
    return side / (dictionary(dictionary_name).markerSize + 2)


def detect_tv_markers(image: np.ndarray, cfg: Config, window: Optional[int] = None) -> list[Detection]:
    """Geometry markers (dictionary `patterns.geometry_markers`) visible in the RGB camera image.

    Returns [(id, corners (4, 2))] sorted by id; corners in RAW camera pixels, ArUco order TL, TR, BR, BL.
    Only ids of the grid defined by `studio.patterns.layout.geometry_markers` are kept; a duplicated id is
    ambiguous and only its first detection is kept. Corners are refined with `refine_square_corners`.
    """
    g = cfg.patterns.geometry_markers
    count = g.columns * g.rows
    seen: dict[int, np.ndarray] = {}
    for i, c in detect_markers(image, g.dictionary, window):
        if 0 <= i < count and i not in seen:
            seen[i] = c
    # outer edges re-located in linear light (the encoded-image corners are biased inwards by the blur)
    return sorted((i, refine_square_corners(image, c, marker_module_px(c, g.dictionary))) for i, c in seen.items())


# ---------------------------------------------------------------------------
# Angles
# ---------------------------------------------------------------------------

def pose_angles(R: np.ndarray) -> dict[str, float]:
    """Yaw, pitch and roll (degrees) of the TV as seen by the camera; all 0 when the camera faces the panel squarely.

    Computed from the TV normal n = R·(0, 0, 1) and the TV X axis a = R·(1, 0, 0), both in the camera frame
    (x right, y down, z forward). Facing the panel, n = (0, 0, -1) and a = (1, 0, 0).
    - yaw   = atan2(n_x, -n_z): positive when the TV normal points towards the image right (the TV's right side
      is further from the camera, or equivalently the camera looks towards the TV's left);
    - pitch = asin(-n_y): positive when the TV normal points towards the image top (TV tilted backwards, or
      equivalently the camera looks down at it);
    - roll  = atan2(a_y, a_x): positive when the TV's horizontal edges go down towards the image right (the TV
      appears rotated clockwise in the image). Its sign matches `Seam.tilt_deg`.
    """
    R = np.asarray(R, np.float64)
    n = R[:, 2]
    a = R[:, 0]
    yaw = np.degrees(np.arctan2(n[0], -n[2]))
    pitch = np.degrees(np.arcsin(np.clip(-n[1], -1.0, 1.0)))
    roll = np.degrees(np.arctan2(a[1], a[0]))
    return {"yaw": float(yaw), "pitch": float(pitch), "roll": float(roll)}


# ---------------------------------------------------------------------------
# Pose
# ---------------------------------------------------------------------------

def _correspondences(detections: list[Detection], cfg: Config
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    from studio.patterns.layout import geometry_markers

    table = {m.id: np.asarray(m.corners_px, np.float64) for m in geometry_markers(cfg)}
    obj, img, tvpx, ids = [], [], [], []
    for i, corners in detections:
        i = int(i)
        if i not in table or i in ids:
            continue
        tvpx.append(table[i])
        obj.append(tv_px_to_points_m(table[i], cfg))
        img.append(np.asarray(corners, np.float64).reshape(4, 2))
        ids.append(i)
    if not ids:
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2)), []
    return np.vstack(obj), np.vstack(img), np.vstack(tvpx), ids


def _solve(obj: np.ndarray, img: np.ndarray, K: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise PoseError("The TV pose could not be computed (solvePnP did not converge).")
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-12)
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec, criteria=criteria)
    return np.asarray(rvec, np.float64).reshape(3), np.asarray(tvec, np.float64).reshape(3)


def _errors(obj: np.ndarray, img: np.ndarray, rvec, tvec, K, dist) -> np.ndarray:
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    return np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)


def estimate_tv_pose(detections: list[Detection], camera: CameraModel, cfg: Config) -> PoseResult:
    """TV pose from the detected markers.

    solvePnP IPPE (planar) then Levenberg-Marquardt refinement, with (K, dist) of `camera`. Markers whose
    reprojection error exceeds `geometry.max_reprojection_error_px` are discarded one by one (worst first, while
    enough markers remain) and the pose is recomputed. `H_tv_to_cam` (TV pixels -> undistorted camera pixels) is
    fitted with findHomography on all corners. `distance_m` is the Z component of C = -Rᵀt (distance from the
    camera centre to the panel plane, along its normal). Raises PoseError below `geometry.min_markers` markers.
    """
    n_min = cfg.geometry.min_markers
    obj, img, tvpx, ids = _correspondences(detections, cfg)
    if len(ids) < max(n_min, 1):
        raise PoseError("{found} geometry marker(s) recognised, at least {required} are needed: check that the "
                        "pattern is displayed and that the screen is in the frame.", found=len(ids), required=n_min)
    K, dist = camera.K_np(), camera.dist_np()
    rvec, tvec = _solve(obj, img, K, dist)

    # Outlier rejection (partial occlusion, reflection): drop the worst marker while its error exceeds the
    # threshold and enough markers remain, then recompute the pose.
    while len(ids) > n_min:
        err = _errors(obj, img, rvec, tvec, K, dist).reshape(-1, 4).max(axis=1)
        worst = int(np.argmax(err))
        if err[worst] <= cfg.geometry.max_reprojection_error_px:
            break
        keep = np.repeat(np.arange(len(ids)) != worst, 4)
        obj, img, tvpx = obj[keep], img[keep], tvpx[keep]
        ids = ids[:worst] + ids[worst + 1:]
        rvec, tvec = _solve(obj, img, K, dist)

    e = _errors(obj, img, rvec, tvec, K, dist)
    error = float(np.sqrt(np.mean(e ** 2)))

    pose = TVPose(rvec=rvec.tolist(), tvec=tvec.tolist())
    R = pose.R()
    C = -R.T @ tvec

    # Homography TV pixels -> undistorted camera pixels (least squares over all corners).
    und = undistort_px(img, camera)
    H, _ = cv2.findHomography(tvpx, und, 0)
    if H is None:
        raise PoseError("The TV -> camera homography could not be computed (degenerate points).")
    H = H / H[2, 2]

    return PoseResult(pose=pose, H_tv_to_cam=H.tolist(), reprojection_error_px=error, marker_count=len(ids),
                      distance_m=float(C[2]), angles_deg=pose_angles(R))


def project_tv_points(points_m: np.ndarray, camera: CameraModel, pose: TVPose) -> np.ndarray:
    """(N, 3) points of the TV frame (metres) -> (N, 2) RAW camera pixels (distortion applied)."""
    p = np.asarray(points_m, np.float64).reshape(-1, 3)
    if len(p) == 0:
        return np.zeros((0, 2))
    proj, _ = cv2.projectPoints(p, np.asarray(pose.rvec, np.float64), np.asarray(pose.tvec, np.float64),
                                camera.K_np(), camera.dist_np())
    return proj.reshape(-1, 2)


def project_tv_points_undistorted(points_m: np.ndarray, camera: CameraModel, pose: TVPose) -> np.ndarray:
    """(N, 3) points of the TV frame -> (N, 2) undistorted camera pixels (pinhole K)."""
    p = np.asarray(points_m, np.float64).reshape(-1, 3)
    pc = p @ pose.R().T + pose.t()
    uv = pc @ camera.K_np().T
    return uv[:, :2] / uv[:, 2:3]


def homography_from_pose(camera: CameraModel, pose: TVPose, cfg: Config) -> np.ndarray:
    """Analytic homography TV pixels -> undistorted camera pixels, derived from the pose (reference, tests)."""
    W, H = cfg.hardware.tv.resolution_px
    px, py = cfg.hardware.tv.pixel_pitch_m
    A = np.array([[px, 0, -(W - 1) / 2 * px], [0, -py, (H - 1) / 2 * py], [0, 0, 1]], dtype=np.float64)
    R = pose.R()
    M = np.column_stack([R[:, 0], R[:, 1], pose.t()])
    Hm = camera.K_np() @ M @ A
    return Hm / Hm[2, 2]


def pose_from_rt(R: np.ndarray, t: np.ndarray) -> TVPose:
    """TVPose from a rotation matrix and a translation (X_cam = R · X_tv + t)."""
    rvec, _ = cv2.Rodrigues(np.asarray(R, np.float64))
    return TVPose(rvec=rvec.ravel().tolist(), tvec=np.asarray(t, np.float64).ravel().tolist())
