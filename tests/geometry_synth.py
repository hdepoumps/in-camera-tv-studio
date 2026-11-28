"""Synthetic camera images for the studio.geometry tests (independent from the estimators under test).

Own projection: pinhole + OpenCV distortion [k1, k2, p1, p2, k3] written here in numpy, iterative inversion for
ray-casting rendering (cv2.remap). Imports only shared files (config, contracts, image_io, patterns.layout).
Optical blurs are applied in linear light, as in a real camera (an encoded-space blur shifts dark edges).
"""
from __future__ import annotations

import cv2
import numpy as np

from studio.contracts import CameraModel, Config, TVPose
from studio.image_io import linear_to_srgb, srgb_to_linear
from studio.patterns.layout import code_slots, dictionary, geometry_markers, quiet_zone_px

WIDTH, HEIGHT = 1080, 1920


def distort(xn: np.ndarray, yn: np.ndarray, dist) -> tuple[np.ndarray, np.ndarray]:
    k1, k2, p1, p2, k3 = dist
    r2 = xn * xn + yn * yn
    rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    return xd, yd


def undistort(xd: np.ndarray, yd: np.ndarray, dist, iterations: int = 30) -> tuple[np.ndarray, np.ndarray]:
    k1, k2, p1, p2, k3 = dist
    x, y = xd.copy(), yd.copy()
    for _ in range(iterations):
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / rad
        y = (yd - dy) / rad
    return x, y


def project(points: np.ndarray, K: np.ndarray, dist, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(N, 3) object frame -> (N, 2) raw pixels."""
    pc = np.asarray(points, np.float64) @ R.T + t
    xn, yn = pc[:, 0] / pc[:, 2], pc[:, 1] / pc[:, 2]
    xd, yd = distort(xn, yn, dist)
    return np.column_stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]])


def tv_px_to_m3(points_px: np.ndarray, cfg: Config) -> np.ndarray:
    """Own copy of the TV pixel -> metre convention (ARCHITECTURE.md §1), to stay independent from frames.py."""
    W, H = cfg.hardware.tv.resolution_px
    px, py = cfg.hardware.tv.pixel_pitch_m
    p = np.asarray(points_px, np.float64).reshape(-1, 2)
    return np.column_stack([(p[:, 0] - (W - 1) / 2) * px, ((H - 1) / 2 - p[:, 1]) * py, np.zeros(len(p))])


_RAY_CACHE: dict = {}


def camera_rays(K: np.ndarray, dist, size=(WIDTH, HEIGHT)) -> np.ndarray:
    """Directions (H, W, 3) in the camera frame of the rays of the raw pixels (cached)."""
    key = (tuple(np.asarray(K, np.float64).ravel()), tuple(float(d) for d in dist), tuple(size))
    if key not in _RAY_CACHE:
        W, H = size
        u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        xd, yd = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
        xn, yn = undistort(xd, yd, dist)
        rx, ry = distort(xn, yn, dist)
        assert max(np.abs(rx - xd).max(), np.abs(ry - yd).max()) * K[0, 0] < 1e-6   # inversion check
        _RAY_CACHE[key] = np.dstack([xn, yn, np.ones_like(xn)])
    return _RAY_CACHE[key]


def plane_intersection(rays: np.ndarray, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Intersection of the rays (camera frame) with the plane z = 0 of the object frame. Returns object (X, Y)."""
    C = -R.T @ t
    d = rays @ R          # d_obj = Rᵀ d_cam, row by row
    s = -C[2] / d[..., 2]
    P = C + s[..., None] * d
    return P[..., 0], P[..., 1]


def geometry_pattern(cfg: Config, with_codes: bool = True, code_id: int = 7) -> np.ndarray:
    """Geometry pattern: neutral grey background, white quiet zones, ArUco markers in the layout slices."""
    W, H = cfg.hardware.tv.resolution_px
    background = np.asarray(cfg.patterns.neutral_background) * 255
    img = np.empty((H, W, 3), np.uint8)
    img[:] = np.rint(background).astype(np.uint8)

    def draw(markers, dict_name, side, marker_id=None):
        dico = dictionary(dict_name)
        z = quiet_zone_px(side)
        for m in markers:
            c = np.asarray(m.corners_px)
            x0, y0 = int(c[0, 0] + 0.5), int(c[0, 1] + 0.5)
            img[y0 - z:y0 + side + z, x0 - z:x0 + side + z] = 255
            mk = cv2.aruco.generateImageMarker(dico, m.id if marker_id is None else marker_id, side)
            img[y0:y0 + side, x0:x0 + side] = mk[..., None]

    g = cfg.patterns.geometry_markers
    draw(geometry_markers(cfg), g.dictionary, g.size_px)
    if with_codes:
        c = cfg.patterns.codes
        draw(code_slots(cfg), c.dictionary, c.size_px, code_id)
    return img


def blur_linear(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur applied in LINEAR light (optical blur), on an encoded sRGB image 0..255; returns float32."""
    lin = srgb_to_linear(np.asarray(img, np.float32) / 255.0)
    lin = cv2.GaussianBlur(lin, (0, 0), sigma)
    return linear_to_srgb(lin) * 255.0


def render_tv(tv_image: np.ndarray, cfg: Config, K: np.ndarray, dist, R: np.ndarray, t: np.ndarray,
              sigma_tv: float = 1.5, sigma_cam: float = 0.6, noise: float = 1.5, seed: int = 0,
              wall=(200, 190, 170), bezel=(20, 20, 20), objects=None) -> np.ndarray:
    """Raw camera image (H, W, 3) uint8 of the TV showing `tv_image`, pose X_cam = R·X_tv + t.

    `objects`: list of functions (rays, image) -> image applied after the TV (e.g. the probe marker).
    """
    Wt, Ht = cfg.hardware.tv.resolution_px
    px, py = cfg.hardware.tv.pixel_pitch_m
    w, h = cfg.hardware.tv.active_area_m
    b = cfg.hardware.tv.bezel_m
    rays = camera_rays(K, dist)
    X, Y = plane_intersection(rays, R, t)
    u = (X / px + (Wt - 1) / 2).astype(np.float32)
    v = ((Ht - 1) / 2 - Y / py).astype(np.float32)
    src = blur_linear(tv_image, sigma_tv) if sigma_tv > 0 else tv_image.astype(np.float32)
    out = cv2.remap(src, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    in_bezel = (np.abs(X) <= w / 2 + b) & (np.abs(Y) <= h / 2 + b)
    in_active = (np.abs(X) <= w / 2) & (np.abs(Y) <= h / 2)
    out[~in_bezel] = wall
    out[in_bezel & ~in_active] = bezel
    for obj in objects or []:
        out = obj(rays, out)
    out = out.astype(np.float32)
    if sigma_cam > 0:
        out = blur_linear(out, sigma_cam)
    if noise > 0:
        out += np.random.default_rng(seed).normal(0, noise, out.shape).astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def render_textured_plane(plane_image: np.ndarray, pitch_m: float, K: np.ndarray, dist, R: np.ndarray,
                          t: np.ndarray, sigma: float = 1.5, noise: float = 1.0, seed: int = 0,
                          background=(128, 128, 128)) -> np.ndarray:
    """Textured plane (frame: x right, y down, origin at the top-left corner of the image) seen by the camera."""
    rays = camera_rays(K, dist)
    X, Y = plane_intersection(rays, R, t)
    u = (X / pitch_m - 0.5).astype(np.float32)
    v = (Y / pitch_m - 0.5).astype(np.float32)
    src = plane_image if plane_image.ndim == 3 else np.dstack([plane_image] * 3)
    if sigma > 0:
        src = cv2.GaussianBlur(src, (0, 0), sigma)
    out = cv2.remap(src, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=background)
    out = out.astype(np.float32) + np.random.default_rng(seed).normal(0, noise, out.shape).astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def axis_rotation(axis, angle_deg: float) -> np.ndarray:
    v = np.asarray(axis, np.float64)
    v = v / np.linalg.norm(v) * np.radians(angle_deg)
    R, _ = cv2.Rodrigues(v)
    return R


R0 = np.diag([1.0, -1.0, -1.0])   # camera facing the panel, looking towards -Z


def true_pose(cfg: Config, yaw: float = 2.5, pitch: float = -1.5, roll: float = 1.0,
              offset=(0.03, -0.02, -0.04)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground-truth pose near the assumed pose: (R, t, C). Rotations built independently of the code under test.

    The camera is rotated about its own axes (y = yaw, x = pitch, z = roll) from the frontal orientation R0.
    """
    a = cfg.setup_assumptions
    tv = cfg.hardware.tv
    D = a.camera_to_presenter_m + a.presenter_to_screen_m
    C = np.array([0.0, a.camera_height_m - (tv.active_bottom_height_m + tv.active_area_m[1] / 2), D])
    C = C + np.asarray(offset, np.float64)
    R_rel = axis_rotation([0, 0, 1], roll) @ axis_rotation([1, 0, 0], pitch) @ axis_rotation([0, 1, 0], yaw)
    R = R_rel @ R0
    t = -R @ C
    return R, t, C


def make_K(fx: float = 3150.0, cx: float = 541.3, cy: float = 962.7) -> np.ndarray:
    return np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]], dtype=np.float64)


TEST_DIST = [-0.08, 0.05, 0.0005, -0.0003, 0.0]


def marker_object(R: np.ndarray, t: np.ndarray, center_tv, dict_name: str, marker_id: int, size_m: float,
                  R_marker: np.ndarray | None = None, margin_frac: float = 0.25, marker_px: int = 700,
                  fx: float = 3150.0):
    """Object function for `render_tv`: a printed ArUco marker (square + white margin) in space.

    Marker frame: x right, y up, z towards the camera (like the TV), centre `center_tv` (TV frame).
    """
    Rm = np.eye(3) if R_marker is None else R_marker
    P = np.asarray(center_tv, np.float64)
    R_cm = R @ Rm
    t_cm = R @ P + t
    img = cv2.aruco.generateImageMarker(dictionary(dict_name), marker_id, marker_px)
    pitch = size_m / marker_px
    cam_px = abs(t_cm[2]) / fx          # size of one camera pixel on the marker (m)
    img = blur_linear(img, max(0.5, 0.5 * cam_px / pitch))

    def apply(rays: np.ndarray, out: np.ndarray) -> np.ndarray:
        Xm, Ym = plane_intersection(rays, R_cm, t_cm)
        u = ((Xm + size_m / 2) / pitch - 0.5).astype(np.float32)
        v = ((size_m / 2 - Ym) / pitch - 0.5).astype(np.float32)
        val = cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        support = (np.abs(Xm) <= size_m * (0.5 + margin_frac)) & (np.abs(Ym) <= size_m * (0.5 + margin_frac))
        out = out.copy()
        out[support] = val[support][:, None]
        return out

    return apply


def pose_of(R: np.ndarray, t: np.ndarray) -> TVPose:
    return TVPose(rvec=cv2.Rodrigues(np.asarray(R, np.float64))[0].ravel().tolist(),
                  tvec=np.asarray(t, np.float64).ravel().tolist())


_SCENE: dict = {}


def standard_scene() -> dict:
    """Reference scene (cached): cfg, K, dist, R, t, C, TV image, camera image, CameraModel, true TVPose."""
    if not _SCENE:
        from studio.config import load_config
        cfg = load_config(use_local=False)
        K, dist = make_K(), TEST_DIST
        R, t, C = true_pose(cfg)
        tv = geometry_pattern(cfg)
        img = render_tv(tv, cfg, K, dist, R, t)
        cam = CameraModel(width=WIDTH, height=HEIGHT, K=K.tolist(), dist=list(dist), source="simulation")
        _SCENE.update(cfg=cfg, K=K, dist=dist, R=R, t=t, C=C, tv_image=tv, image=img, camera=cam,
                      pose=pose_of(R, t))
    return _SCENE
