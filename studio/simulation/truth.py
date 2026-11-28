"""Ground truth of the virtual studio: camera, pose, optics and the TV -> camera colour chain.

This module is INDEPENDENT from the estimators (ARCHITECTURE.md §9): it has its own projection (pinhole + OpenCV
distortion model written out here), its own optics (thin lens) and its own colorimetry. It only imports
`studio.config` / `studio.contracts` (types), `studio.image_io`, numpy and cv2 (Rodrigues only).

Conventions: TV frame in metres (origin at the centre of the active area, X right, Y up, Z towards the camera),
X_cam = R · X_tv + t, OpenCV pixel convention (integer coordinate = pixel centre).

The numbers below describe the *simulated world* (what the real hardware would be), not hardware settings of the
rig: the hardware description (TV size, resolution, focal length, aperture, setup distances...) is read from `cfg`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from studio.contracts import CameraModel, Config, TVPose
from studio.image_io import srgb_to_linear


def _vec(*values: float):
    return field(default_factory=lambda: np.array(values, dtype=np.float64))


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

@dataclass(kw_only=True)
class GroundTruth:
    """Everything the simulator "knows" and that the estimators must recover.

    Fields without a default come from `cfg` (hardware, setup assumptions): build it with `default_truth(cfg)`.
    Fields with a default describe the simulated world (TV and camera behaviour, room, defects).
    """

    # --- "True" camera ---
    width: int
    height: int
    K: np.ndarray                       # 3x3
    dist: np.ndarray                    # (5,) k1 k2 p1 p2 k3
    rvec: np.ndarray                    # (3,) Rodrigues, X_cam = R X_tv + t
    tvec: np.ndarray                    # (3,) metres

    # --- TV geometry (copied from cfg) ---
    tv_resolution: tuple[int, int]
    active_area_m: tuple[float, float]
    bezel_m: float
    floor_y_m: float                    # floor height in the TV frame

    # --- TV display (encoded sRGB signal -> relative linear emission) ---
    tv_gamma: float = 2.3               # the TV decodes the signal with a pure power law (not the exact sRGB curve)
    tv_white_point: np.ndarray = _vec(1.0, 0.985, 1.03)   # slightly tinted white
    tv_max_luminance: float = 1.0       # white emission relative to the reference exposure

    # --- Camera colour chain ---
    exposure_gain: float = 0.82
    crosstalk_matrix: np.ndarray = field(default_factory=lambda: np.array(
        [[0.88, 0.08, 0.04], [0.06, 0.86, 0.08], [0.03, 0.09, 0.88]]))
    shoulder_start: float = 0.62        # filmic curve: linear up to here, soft shoulder above
    ambient_black_level: float = 0.02   # room light reflected by the panel (relative to TV white)
    ambient_color: np.ndarray = _vec(1.0, 0.96, 0.90)

    # --- Spatial ---
    vignetting_corners: float = 0.15    # relative (linear) loss in the farthest image corner
    panel_nonuniformity: tuple[float, float, float] = (0.012, -0.010, 0.025)  # ax, ay, q (smooth function of X, Y)
    # Colour non-uniformity of the panel: per-channel relative slope along Y (1 at the centre; the top is warmer).
    panel_tint_y: tuple[float, float, float] = (0.015, 0.0, -0.022)
    # Viewing-angle gamma shift of a VA panel: the decoding exponent drops by this much per degree of vertical
    # viewing angle (camera seen from the panel point), relative to the panel centre.
    gamma_per_deg: float = 0.008
    overscan: float = 0.0               # HDMI picture zoomed by (1 + overscan) about the centre (cropped edges)

    # --- Optics (thin lens, full-frame equivalent values) ---
    focal_m: float                      # cfg: hardware.camera.focal_mm_equiv
    f_number: float                     # cfg: hardware.camera.aperture_equiv
    focus_m: float                      # focus distance (camera z), from cfg.render.focus
    sigma_per_coc_diameter: float = 0.25  # Gaussian with the same second moment as a disc: sigma = diameter / 4
    pixel_sigma_px: float = float(1.0 / np.sqrt(12.0))  # integration over the photosite area

    # --- Noise (encoded domain): sigma² = a + b · level ---
    noise_a: float = (0.8 / 255.0) ** 2
    noise_b: float = (2.6 / 255.0) ** 2 - (0.8 / 255.0) ** 2

    # --- Options ---
    flicker: bool = False
    flicker_amplitude: float = 0.03     # relative band amplitude (TV light)
    flicker_cycles_per_frame: float = 3.0
    flicker_cycles_per_second: float = 1.5  # rolling speed of the bands
    moire: bool = True                  # point-sampled TV pixel grid (attenuated by the blur MTF)
    grid_contrast: float = 0.5
    latency_frames: int = 2
    outdoor_light: float = 1.0          # factor on the room light and on the ambient reflection of the panel
    ring_light: bool = False            # ring light hitting the screen
    ring_black_lift: float = 0.03       # uniform black lift (linear)
    ring_spot_amplitude: float = 0.10
    ring_spot_center_m: tuple[float, float] = (-0.30, 0.10)
    ring_spot_radius_m: float = 0.18
    ring_color: np.ndarray = _vec(1.0, 0.97, 0.93)

    # --- Room ---
    wall_z_m: float = -0.06
    ceiling_height_m: float = 2.50      # from the floor
    skirting_height_m: float = 0.08
    picture_rect_m: tuple[float, float, float, float]   # x0, y0, x1, y1 (TV frame), above the TV
    picture_frame_width_m: float = 0.03
    room_illuminance: float = 0.50
    wall_color: tuple[float, float, float] = (0.85, 0.78, 0.66)      # encoded sRGB reflectances
    ceiling_color: tuple[float, float, float] = (0.93, 0.92, 0.89)
    floor_color: tuple[float, float, float] = (0.58, 0.45, 0.33)
    skirting_color: tuple[float, float, float] = (0.94, 0.93, 0.90)
    frame_wood_color: tuple[float, float, float] = (0.46, 0.33, 0.22)
    picture_top_color: tuple[float, float, float] = (0.62, 0.75, 0.86)
    picture_bottom_color: tuple[float, float, float] = (0.86, 0.80, 0.62)
    bezel_reflectance: float = 0.035    # slightly lifted matte black (linear)

    # --- Presenter (planar silhouette facing the camera) ---
    presenter_z_m: float                # cfg: setup_assumptions.presenter_to_screen_m
    head_top_y_m: float                 # cfg: setup_assumptions.head_top_height_m (TV frame)
    head_semi_axes_m: tuple[float, float] = (0.075, 0.11)
    shoulder_width_m: float = 0.46
    subject_illuminance: float = 0.70
    skin_color: tuple[float, float, float] = (0.87, 0.68, 0.56)
    hair_color: tuple[float, float, float] = (0.42, 0.30, 0.22)
    shirt_color: tuple[float, float, float] = (0.45, 0.60, 0.78)

    # --- Probe (grey cylinder + card carrying the marker, facing the camera) ---
    probe_position_m: np.ndarray        # centre of the marker, TV frame
    probe_radius_m: float = 0.023
    probe_marker_dictionary: str        # cfg: hardware.probe.marker
    probe_marker_id: int
    probe_marker_size_m: float
    probe_card_margin: float = 0.25     # white quiet zone around the marker (fraction of its size)
    probe_color: tuple[float, float, float] = (0.55, 0.56, 0.58)

    # --- Table (box in the foreground) ---
    table_half_width_m: float = 0.65
    table_top_y_m: float                # cfg: setup_assumptions.table_height_m (TV frame)
    table_front_z_m: float              # cfg: setup_assumptions.camera_to_table_m
    table_back_z_m: float
    table_top_color: tuple[float, float, float] = (0.58, 0.41, 0.27)
    table_front_color: tuple[float, float, float] = (0.46, 0.32, 0.20)

    # --- TV page clock (animated loops, ARCHITECTURE.md §12) ---
    # page time (s) = page_clock_offset_s + page_clock_rate × studio time (s); the studio clock is the frame clock.
    page_clock_offset_s: float = 8642.137
    page_clock_rate: float = 1.0
    tv_message_delay_s: float = 0.004   # one-way network delay of the /ws/tv messages (page <-> server)

    # --- Automatic brightness limiting of the panel (off by default: the calibration assumes an additive panel) ---
    # Constant-power model: factor = min(1, abl_full_white_factor / APL), APL = mean linear luminance of the
    # displayed picture relative to full white. Full white is dimmed to abl_full_white_factor.
    abl: bool = False
    abl_full_white_factor: float = 0.55

    # --- Room seen from the head (head-position HDRI, ARCHITECTURE.md §13); radiances relative to TV white ---
    room_half_width_m: float = 2.2      # side walls at X = ±room_half_width_m
    room_front_z_m: float = 4.5         # wall behind the camera
    # Ring light (key light on the presenter): disc facing the head. Azimuth from the head: 0 = towards the camera
    # (+Z), positive towards +X; elevation positive upwards.
    ring_source_on: bool = True
    ring_source_azimuth_deg: float = -40.0
    ring_source_elevation_deg: float = 15.0
    ring_source_distance_m: float = 0.9
    ring_source_radius_m: float = 0.17
    ring_source_cct_k: float = 5600.0
    ring_source_luminance: float = 60.0
    # Ceiling light: disc on the ceiling.
    ceiling_light_on: bool = True
    ceiling_light_xz_m: tuple[float, float] = (0.0, 1.6)
    ceiling_light_radius_m: float = 0.20
    ceiling_light_cct_k: float = 3000.0
    ceiling_light_luminance: float = 15.0
    # Window on the +X side wall: (z0, y0, z1, y1) in the TV frame; luminance × outdoor_light.
    window_on: bool = False
    window_rect_m: tuple[float, float, float, float] = (0.4, -0.1, 2.0, 1.3)
    window_cct_k: float = 6500.0
    window_luminance: float = 6.0
    # First bounce of the TV light on the room surfaces (coarse grid of TV patches, columns × rows).
    tv_bounce: bool = True
    tv_bounce_grid: tuple[int, int] = (16, 9)

    # --- 360° probe (bracketed LDR captures of the head-position HDRI) ---
    probe_sensitivity: float = 40.0     # sensor value (1 = clipping) per unit radiance per second of exposure
    probe_noise_sigma: float = 0.8 / 255.0   # encoded domain
    probe_bracket_times_s: tuple[float, ...] = (1 / 4000, 1 / 1000, 1 / 250, 1 / 60, 1 / 15)

    # ------------------------------------------------------------------
    def R(self) -> np.ndarray:
        R, _ = cv2.Rodrigues(np.asarray(self.rvec, dtype=np.float64).reshape(3, 1))
        return R

    def t(self) -> np.ndarray:
        return np.asarray(self.tvec, dtype=np.float64).reshape(3)

    def center(self) -> np.ndarray:
        """Camera centre in the TV frame: C = -Rᵀ t."""
        return -self.R().T @ self.t()

    def tv_pitch_m(self) -> tuple[float, float]:
        return (self.active_area_m[0] / self.tv_resolution[0], self.active_area_m[1] / self.tv_resolution[1])

    def copy(self, **changes) -> "GroundTruth":
        return replace(self, **changes)


# ---------------------------------------------------------------------------
# Default construction
# ---------------------------------------------------------------------------

def _rotation_ypr(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Perturbation expressed in the camera frame (radians): roll about z, pitch about x, yaw about y."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cx, sx = np.cos(pitch), np.sin(pitch)
    cz, sz = np.cos(roll), np.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def _sign(rng: np.random.Generator) -> float:
    return 1.0 if rng.random() < 0.5 else -1.0


# The simulated world departs from what cfg assumes, so that the estimators must MEASURE these values:
CAMERA_DISTANCE_OFFSET_M = (-0.35, -0.25)  # the camera stands this much closer than the setup assumptions (focus)
APERTURE_TRUTH_FACTOR = 0.8               # true equivalent f-number = cfg.hardware.camera.aperture_equiv × this


def default_truth(cfg: Config, seed: int = 0) -> GroundTruth:
    """A plausible truth, slightly different from the assumptions of cfg (perturbations drawn from `seed`).

    Camera placed at the "assumed" pose of ARCHITECTURE.md (C = (0, c - (active_bottom + h/2), D),
    R = diag(1, -1, -1)), then perturbed by 1-2° in yaw/pitch/roll and 2-3 cm along X and Y; along Z it stands
    25-35 cm closer than assumed (the presenter and the table keep their assumed places relative to the screen), so
    the focus distance (camera -> presenter) differs from `setup_assumptions.camera_to_presenter_m` and must be
    measured. The true f-number is 0.8 × the configured one.
    """
    rng = np.random.default_rng(seed)
    tv = cfg.hardware.tv
    cam = cfg.hardware.camera
    setup = cfg.setup_assumptions
    W, H = cam.resolution_px
    w, h = tv.active_area_m
    floor_y = -(tv.active_bottom_height_m + h / 2)

    # "True" K: focal length about 1.6 % below the estimate, principal point off by a few pixels.
    fx_est = cam.focal_px_estimate * H / 1920.0
    fx = fx_est * (3150.0 / 3200.0) * (1.0 + rng.uniform(-0.003, 0.003))
    cx = (W - 1) / 2 + _sign(rng) * rng.uniform(2.0, 5.0)
    cy = (H - 1) / 2 + _sign(rng) * rng.uniform(2.0, 5.0)
    K = np.array([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]])
    dist = np.array([-0.03 + rng.uniform(-0.005, 0.005), 0.01 + rng.uniform(-0.003, 0.003),
                     rng.uniform(-2e-4, 2e-4), rng.uniform(-2e-4, 2e-4), 0.0])

    # Assumed pose, then perturbation.
    D = setup.camera_to_presenter_m + setup.presenter_to_screen_m
    C_nominal = np.array([0.0, setup.camera_height_m + floor_y, D])
    R_nominal = np.diag([1.0, -1.0, -1.0])
    angles = np.deg2rad([_sign(rng) * rng.uniform(1.0, 2.0) for _ in range(3)])
    R = _rotation_ypr(*angles) @ R_nominal
    C = C_nominal + np.array([_sign(rng) * rng.uniform(0.02, 0.03) for _ in range(2)]
                             + [rng.uniform(*CAMERA_DISTANCE_OFFSET_M)])
    t = -R @ C
    rvec, _ = cv2.Rodrigues(R)

    # Scene: presenter, probe, table, room (positions derived from the setup assumptions).
    head_a, head_b = 0.075, 0.11
    head_top_y = setup.head_top_height_m + floor_y
    presenter_z = setup.presenter_to_screen_m
    probe_pos = np.array([0.0, head_top_y - head_b, presenter_z])     # the probe stands where the head will be
    table_front_z = presenter_z + (setup.camera_to_presenter_m - setup.camera_to_table_m)
    # The table stops just in front of the presenter (at most 30 cm deep).
    table_depth = max(0.05, min(0.30, table_front_z - presenter_z - 0.02))
    picture = (-0.34, h / 2 + 0.13, 0.16, h / 2 + 0.53)
    marker = cfg.hardware.probe.marker

    truth = GroundTruth(
        width=W, height=H, K=K, dist=dist, rvec=rvec.reshape(3), tvec=t,
        tv_resolution=tuple(tv.resolution_px), active_area_m=(w, h), bezel_m=tv.bezel_m, floor_y_m=floor_y,
        focal_m=cam.focal_mm_equiv / 1000.0, f_number=cam.aperture_equiv * APERTURE_TRUTH_FACTOR,
        focus_m=float("nan"),
        presenter_z_m=presenter_z, head_top_y_m=head_top_y, head_semi_axes_m=(head_a, head_b),
        probe_position_m=probe_pos,
        probe_marker_dictionary=marker.dictionary, probe_marker_id=marker.id, probe_marker_size_m=marker.size_m,
        table_top_y_m=setup.table_height_m + floor_y,
        table_front_z_m=table_front_z, table_back_z_m=table_front_z - table_depth,
        picture_rect_m=picture,
    )
    truth.focus_m = focus_distance(truth, cfg)
    return truth


def focus_distance(truth: GroundTruth, cfg: Config) -> float:
    """Focus distance (camera z): on the presenter (centre of the head) or a numeric value from cfg.render.focus."""
    mode = str(cfg.render.focus).strip().lower()
    if mode == "presenter":
        b = truth.head_semi_axes_m[1]
        p = np.array([0.0, truth.head_top_y_m - b, truth.presenter_z_m])
        return float((truth.R() @ p + truth.t())[2])
    return float(mode)


# ---------------------------------------------------------------------------
# Own projection (pinhole + OpenCV distortion, written out here)
# ---------------------------------------------------------------------------

def distort_normalized(truth: GroundTruth, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Undistorted normalised coordinates -> distorted normalised coordinates (OpenCV k1 k2 p1 p2 k3 model)."""
    k1, k2, p1, p2, k3 = [float(a) for a in truth.dist]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return xd, yd


def undistort_pixels(truth: GroundTruth, u: np.ndarray, v: np.ndarray, iterations: int = 50,
                     tolerance: float = 1e-13) -> tuple[np.ndarray, np.ndarray]:
    """Distorted (raw) camera pixels -> undistorted normalised coordinates (iterative fixed-point inversion)."""
    K = truth.K
    xd = (np.asarray(u, dtype=np.float64) - K[0, 2]) / K[0, 0]
    yd = (np.asarray(v, dtype=np.float64) - K[1, 2]) / K[1, 1]
    k1, k2, p1, p2, k3 = [float(a) for a in truth.dist]
    x, y = xd.copy(), yd.copy()
    for _ in range(iterations):
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x_new = (xd - dx) / radial
        y_new = (yd - dy) / radial
        change = max(float(np.max(np.abs(x_new - x), initial=0.0)), float(np.max(np.abs(y_new - y), initial=0.0)))
        x, y = x_new, y_new
        if change < tolerance:
            break
    return x, y


def project(truth: GroundTruth, points_tv: np.ndarray) -> np.ndarray:
    """Points (N, 3) in the TV frame -> RAW (distorted) camera pixels, (N, 2)."""
    P = np.asarray(points_tv, dtype=np.float64).reshape(-1, 3)
    Xc = P @ truth.R().T + truth.t()
    x = Xc[:, 0] / Xc[:, 2]
    y = Xc[:, 1] / Xc[:, 2]
    xd, yd = distort_normalized(truth, x, y)
    K = truth.K
    return np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], axis=1)


def rays_tv(truth: GroundTruth, xn: np.ndarray, yn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directions (TV frame) of the rays with normalised coordinates (xn, yn); camera-z component = 1.

    A point C + s·d therefore lies at camera depth z = s.
    """
    Rt = truth.R().T
    dX = Rt[0, 0] * xn + Rt[0, 1] * yn + Rt[0, 2]
    dY = Rt[1, 0] * xn + Rt[1, 1] * yn + Rt[1, 2]
    dZ = Rt[2, 0] * xn + Rt[2, 1] * yn + Rt[2, 2]
    return dX, dY, dZ


def tv_m_to_px(truth: GroundTruth, X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Metres on the panel -> TV pixels (OpenCV convention)."""
    W, H = truth.tv_resolution
    px, py = truth.tv_pitch_m()
    return np.asarray(X) / px + (W - 1) / 2, (H - 1) / 2 - np.asarray(Y) / py


def tv_px_to_m(truth: GroundTruth, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TV pixels (OpenCV convention) -> metres on the panel."""
    W, H = truth.tv_resolution
    px, py = truth.tv_pitch_m()
    return (np.asarray(u, dtype=np.float64) - (W - 1) / 2) * px, ((H - 1) / 2 - np.asarray(v, dtype=np.float64)) * py


# ---------------------------------------------------------------------------
# Optics (thin lens)
# ---------------------------------------------------------------------------

def coc_diameter_px(truth: GroundTruth, z: np.ndarray) -> np.ndarray:
    """Circle-of-confusion diameter in camera pixels for an object at depth z (metres, camera z).

    Thin lens: c = f²·|z − s| / (N·z·(s − f)) on the sensor; in pixels: × fx / f (equivalent focal length).
    """
    f, N, s = truth.focal_m, truth.f_number, truth.focus_m
    z = np.maximum(np.asarray(z, dtype=np.float64), 1e-3)
    return float(truth.K[0, 0]) * f * np.abs(z - s) / (N * z * (s - f))


def blur_sigma_px(truth: GroundTruth, z: np.ndarray, include_pixel: bool = True) -> np.ndarray:
    """Gaussian standard deviation of the blur in camera pixels (optics, plus photosite area if requested)."""
    s_opt = truth.sigma_per_coc_diameter * coc_diameter_px(truth, z)
    if not include_pixel:
        return s_opt
    return np.sqrt(s_opt ** 2 + truth.pixel_sigma_px ** 2)


def metres_per_camera_px(truth: GroundTruth, z: np.ndarray) -> np.ndarray:
    return np.asarray(z, dtype=np.float64) / float(truth.K[0, 0])


def panel_blur_tv_px(truth: GroundTruth, panel_z: float) -> float:
    """Diameter of the optical blur of the panel in TV pixels (≈ f·g / (N·(d_s − f)·p_TV))."""
    return float(coc_diameter_px(truth, panel_z) * metres_per_camera_px(truth, panel_z) / truth.tv_pitch_m()[0])


# ---------------------------------------------------------------------------
# Colour chain
# ---------------------------------------------------------------------------

def tv_emission(truth: GroundTruth, rgb_srgb: np.ndarray, gamma_shift: np.ndarray | float = 0.0) -> np.ndarray:
    """Encoded sRGB signal (0..1) sent to the TV -> relative linear emission (tinted white, max luminance).

    `gamma_shift`: change of the decoding exponent (viewing angle, see `viewing_gamma_shift`), broadcast over the
    pixels (shape (...,) or (..., 1))."""
    x = np.clip(np.asarray(rgb_srgb, dtype=np.float64), 0.0, 1.0)
    g = truth.tv_gamma + np.asarray(gamma_shift, dtype=np.float64)
    if g.ndim and g.shape[-1] != 1 and x.ndim == g.ndim + 1:
        g = g[..., None]
    return (x ** g) * (np.asarray(truth.tv_white_point) * truth.tv_max_luminance)


def vertical_view_angle_deg(truth: GroundTruth, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Vertical angle (degrees) under which the camera is seen from the panel point (X, Y, 0) (0 = on the normal)."""
    C = truth.center()
    return np.degrees(np.arctan2(C[1] - np.asarray(Y, dtype=np.float64), C[2] + 0.0 * np.asarray(X)))


def viewing_gamma_shift(truth: GroundTruth, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Exponent change of the panel at (X, Y) relative to the panel centre: −gamma_per_deg × (|θ| − |θ_centre|)."""
    theta = np.abs(vertical_view_angle_deg(truth, X, Y))
    theta_c = float(np.abs(vertical_view_angle_deg(truth, np.zeros(1), np.zeros(1)))[0])
    return -truth.gamma_per_deg * (theta - theta_c)


def camera_matrix(truth: GroundTruth) -> np.ndarray:
    """Exposure gain × crosstalk (applied in linear light, RGB)."""
    return np.asarray(truth.crosstalk_matrix, dtype=np.float64) * truth.exposure_gain


def camera_curve(truth: GroundTruth, lin: np.ndarray) -> np.ndarray:
    """Camera linear -> encoded: soft-shoulder filmic curve then Rec.709 OETF."""
    x = np.clip(np.asarray(lin, dtype=np.float64), 0.0, None)
    s0 = truth.shoulder_start
    y = np.where(x <= s0, x, s0 + (1 - s0) * (1 - np.exp(-(x - s0) / (1 - s0))))
    return np.where(y < 0.018, 4.5 * y, 1.099 * np.power(y, 0.45) - 0.099)


def panel_ambient(truth: GroundTruth) -> np.ndarray:
    """Room light reflected by the panel (linear, before the camera)."""
    return truth.ambient_black_level * truth.outdoor_light * np.asarray(truth.ambient_color, dtype=np.float64)


def color_chain(truth: GroundTruth, rgb_srgb: np.ndarray) -> np.ndarray:
    """Encoded sRGB sent to the TV -> encoded RGB recorded by the camera (centre, no spatial effect, no noise)."""
    a = np.asarray(rgb_srgb, dtype=np.float64)
    lin = tv_emission(truth, a) + panel_ambient(truth)
    lin = lin @ camera_matrix(truth).T
    return camera_curve(truth, lin).astype(np.float32)


_LUMA = np.array([0.2126, 0.7152, 0.0722])                       # Rec.709 luminance of linear sRGB
_XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                         [-0.9692660, 1.8760108, 0.0415560],
                         [0.0556434, -0.2040259, 1.0572252]])


def cct_to_linear_rgb(cct_k: float) -> np.ndarray:
    """Planckian colour of temperature `cct_k` (Kim / Kang 2002 approximation of the locus, 1667-25000 K) as linear
    sRGB with luminance 1 (negative components clipped)."""
    T = float(np.clip(cct_k, 1667.0, 25000.0))
    if T <= 4000.0:
        x = -0.2661239e9 / T ** 3 - 0.2343589e6 / T ** 2 + 0.8776956e3 / T + 0.179910
    else:
        x = -3.0258469e9 / T ** 3 + 2.1070379e6 / T ** 2 + 0.2226347e3 / T + 0.240390
    if T <= 2222.0:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    elif T <= 4000.0:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    XYZ = np.array([x / y, 1.0, (1.0 - x - y) / y])
    rgb = np.clip(_XYZ_TO_SRGB @ XYZ, 0.0, None)
    return rgb / float(_LUMA @ rgb)


def luminance(rgb_lin: np.ndarray) -> np.ndarray:
    """Rec.709 luminance of linear RGB (..., 3)."""
    return np.asarray(rgb_lin, dtype=np.float64) @ _LUMA


def abl_factor(truth: GroundTruth, apl: float) -> float:
    """Automatic brightness limiting: emission factor for a picture of mean linear luminance `apl` (white = 1)."""
    if not truth.abl:
        return 1.0
    return float(min(1.0, truth.abl_full_white_factor / max(float(apl), 1e-9)))


def page_time_s(truth: GroundTruth, t_studio: float) -> float:
    """TV page clock (seconds) at a studio (frame clock) time."""
    return truth.page_clock_offset_s + truth.page_clock_rate * float(t_studio)


def studio_time_from_page_s(truth: GroundTruth, t_page: float) -> float:
    """Inverse of `page_time_s`."""
    return (float(t_page) - truth.page_clock_offset_s) / truth.page_clock_rate


def panel_gain(truth: GroundTruth, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Smooth panel non-uniformity, defined over the whole plane Z = 0 (1 at the centre of the active area)."""
    w, h = truth.active_area_m
    ax, ay, q = truth.panel_nonuniformity
    xn, yn = 2 * np.asarray(X) / w, 2 * np.asarray(Y) / h
    return 1.0 + ax * xn + ay * yn - q * (xn * xn + yn * yn) / 2


def panel_tint(truth: GroundTruth, Y: np.ndarray) -> np.ndarray:
    """Per-channel colour non-uniformity (..., 3), 1 at the centre: 1 + panel_tint_y · (2Y / h)."""
    yn = 2 * np.asarray(Y, dtype=np.float64) / truth.active_area_m[1]
    return 1.0 + yn[..., None] * np.asarray(truth.panel_tint_y, dtype=np.float64)


def vignetting(truth: GroundTruth) -> np.ndarray:
    """Linear gain map (H, W) float32 of the lens: 1 at the principal point, 1 − vignetting_corners at the farthest corner."""
    H, W = truth.height, truth.width
    cx, cy = truth.K[0, 2], truth.K[1, 2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    corners = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], dtype=np.float64)
    r2max = float(np.max((corners[:, 0] - cx) ** 2 + (corners[:, 1] - cy) ** 2))
    return (1.0 - truth.vignetting_corners * r2 / r2max).astype(np.float32)


def noise_sigma(truth: GroundTruth, level: np.ndarray) -> np.ndarray:
    """Noise standard deviation (encoded 0..1) at an encoded level: sqrt(a + b · level)."""
    return np.sqrt(truth.noise_a + truth.noise_b * np.clip(level, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Ground-truth helpers
# ---------------------------------------------------------------------------

def true_pose(truth: GroundTruth) -> TVPose:
    return TVPose(rvec=[float(a) for a in np.asarray(truth.rvec).reshape(3)],
                  tvec=[float(a) for a in np.asarray(truth.tvec).reshape(3)])


def true_camera(truth: GroundTruth) -> CameraModel:
    return CameraModel(width=truth.width, height=truth.height, K=np.asarray(truth.K, dtype=float).tolist(),
                       dist=[float(a) for a in truth.dist], source="simulation")


def true_seam(truth: GroundTruth, samples: int = 8193) -> tuple[np.ndarray, float]:
    """Top edge of the active area projected to RAW camera pixels: (points (N, 2) at integer columns, mean y)."""
    w, h = truth.active_area_m
    X = np.linspace(-w / 2, w / 2, samples)
    P = np.stack([X, np.full_like(X, h / 2), np.zeros_like(X)], axis=1)
    uv = project(truth, P)
    uv = uv[np.argsort(uv[:, 0])]
    cols = np.arange(int(np.ceil(max(uv[0, 0], 0.0))), int(np.floor(min(uv[-1, 0], truth.width - 1))) + 1)
    ys = np.interp(cols, uv[:, 0], uv[:, 1])
    keep = (ys >= -0.5) & (ys <= truth.height - 0.5)
    pts = np.stack([cols[keep].astype(np.float64), ys[keep]], axis=1)
    mean_y = float(pts[:, 1].mean()) if len(pts) else float("nan")
    return pts, mean_y


def true_probe_position(truth: GroundTruth) -> np.ndarray:
    """Centre of the probe marker, TV frame (metres)."""
    return np.asarray(truth.probe_position_m, dtype=np.float64).copy()


def probe_card_basis(truth: GroundTruth) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(right, up, normal) unit vectors of the probe card, TV frame; the normal points to the camera centre."""
    n = truth.center() - true_probe_position(truth)
    n /= np.linalg.norm(n)
    up = np.array([0.0, 1.0, 0.0]) - n[1] * n
    up /= np.linalg.norm(up)
    right = np.cross(up, n)
    return right, up, n


def probe_marker_corners_tv(truth: GroundTruth) -> np.ndarray:
    """4 marker corners (outer edge of the black border), ArUco order TL, TR, BR, BL, TV frame (metres)."""
    P = true_probe_position(truth)
    right, up, _ = probe_card_basis(truth)
    d = truth.probe_marker_size_m / 2
    return np.array([P - d * right + d * up, P + d * right + d * up, P + d * right - d * up, P - d * right - d * up])


def linear_color(rgb_srgb: tuple[float, float, float], illuminance: float) -> np.ndarray:
    """Encoded sRGB reflectance × illuminance -> linear radiance."""
    return srgb_to_linear(np.asarray(rgb_srgb, dtype=np.float32)).astype(np.float64) * illuminance


__all__ = [
    "GroundTruth", "default_truth", "focus_distance", "project", "panel_tint", "viewing_gamma_shift",
    "vertical_view_angle_deg", "undistort_pixels", "distort_normalized",
    "rays_tv", "tv_m_to_px", "tv_px_to_m", "coc_diameter_px", "blur_sigma_px", "panel_blur_tv_px",
    "metres_per_camera_px", "tv_emission", "camera_matrix", "camera_curve", "panel_ambient", "color_chain",
    "panel_gain", "vignetting", "noise_sigma", "true_pose", "true_camera", "true_seam", "true_probe_position",
    "probe_card_basis", "probe_marker_corners_tv", "linear_color", "cct_to_linear_rgb", "luminance", "abl_factor",
    "page_time_s", "studio_time_from_page_s",
]
