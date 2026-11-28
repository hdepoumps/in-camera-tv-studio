"""Shared data models used by every module (see ARCHITECTURE.md).

Do not duplicate these models elsewhere: import them from here.
Convention: X_cam = R · X_tv + t ; TV frame in metres, origin at the centre of the active area,
X right, Y up, Z towards the camera.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


# ---------------------------------------------------------------------------
# Configuration (mirror of config/studio.yaml)
# ---------------------------------------------------------------------------

class TVConfig(Model):
    name: str = "TV"
    resolution_px: tuple[int, int] = (3840, 2160)
    active_area_m: tuple[float, float] = (1.660, 0.934)
    bezel_m: float = 0.008
    active_bottom_height_m: float = 0.53
    refresh_hz: float = 50
    orientation: Literal["landscape", "portrait"] = "landscape"

    @property
    def pixel_pitch_m(self) -> tuple[float, float]:
        return (self.active_area_m[0] / self.resolution_px[0], self.active_area_m[1] / self.resolution_px[1])


class CameraConfig(Model):
    name: str = "Camera"
    resolution_px: tuple[int, int] = (1080, 1920)
    fps: float = 25
    shutter_s: float = 0.02
    focal_mm_equiv: float = 60.0
    aperture_equiv: float = 6.3
    focal_px_estimate: float = 3200.0
    stream_rotation_deg: int = 0
    sensor_diagonal_equiv_mm: float = 43.27


class MarkerConfig(Model):
    dictionary: str = "DICT_6X6_50"
    id: int = 0
    size_m: float = 0.05


class ProbeConfig(Model):
    name: str = "360 probe"
    marker: MarkerConfig = MarkerConfig()
    exclusion_radius_m: float = 0.12
    stand_radius_m: float = 0.02      # half width of the stand under the probe (+ margin), also excluded


class HardwareConfig(Model):
    tv: TVConfig = TVConfig()
    camera: CameraConfig = CameraConfig()
    probe: ProbeConfig = ProbeConfig()


class UIConfig(Model):
    locale: str = "en"


class NetworkConfig(Model):
    host: str = "0.0.0.0"
    port: int = 8765
    require_token: bool = True             # access key on every API route / WebSocket (studio.orchestrator.access)
    access_token: Optional[str] = None     # fixed key (config/local.yaml); default: kept in token_file
    token_file: str = "data/access_token.txt"
    allowed_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])
    max_upload_mb: float = 1024.0          # largest bracket upload (POST /api/lighting/brackets)


class CaptureConfig(Model):
    source: Literal["opencv", "file", "relay", "simulation"] = "relay"
    opencv: dict[str, Any] = Field(default_factory=lambda: {"index": 0, "backend": "dshow"})
    file: dict[str, Any] = Field(default_factory=lambda: {"path": None})
    relay: dict[str, Any] = Field(default_factory=lambda: {"jpeg_quality": 95})
    max_latency_s: float = 2.0
    stream_timeout_s: float = 1.0
    fps_tolerance: float = 0.02


class MarkerGridConfig(Model):
    dictionary: str = "DICT_5X5_250"
    columns: int = 6
    rows: int = 4
    size_px: int = 300
    margin_px: int = 120


class CodesConfig(Model):
    dictionary: str = "DICT_4X4_250"
    size_px: int = 220
    margin_px: int = 40


class CharucoConfig(Model):
    dictionary: str = "DICT_5X5_1000"
    squares_x: int = 14
    squares_y: int = 8
    marker_ratio: float = 0.72


class PatternsConfig(Model):
    geometry_markers: MarkerGridConfig = MarkerGridConfig()
    codes: CodesConfig = CodesConfig()
    charuco: CharucoConfig = CharucoConfig()
    neutral_background: tuple[float, float, float] = (0.5, 0.5, 0.5)
    frames_per_pattern: int = 8
    hidden_bottom_fraction: float = 0.25
    settle_time_s: float = 0.35


class GeometryConfig(Model):
    max_reprojection_error_px: float = 2.0
    min_markers: int = 4
    max_seam_edge_offset_px: float = 1.0


class ColorConfig(Model):
    patch_grid: int = 9
    gray_ramp: int = 33
    lut_size: int = 33
    max_patches_per_page: int = 243
    patch_size_px: int = 120
    top_band_repeats: int = 27
    lut_smoothing: float = 0.002
    seam_correction_prior: float = 0.05


class ThresholdsConfig(Model):
    delta_e_mean_max: float = 2.0
    delta_e_max: float = 4.0
    tv_blur_min_px: float = 2.0
    tv_blur_target_px: float = 3.0
    moire_score_max: float = 0.15
    flicker_amplitude_max: float = 0.008
    black_lift_max: float = 0.03
    head_margin_px: float = 40
    camera_drift_px: float = 1.5
    light_drift_delta_e: float = 2.0
    seam_sharpness_ratio_max: float = 1.3


class CompositingConfig(Model):
    seam_feather_px: float = 6
    seam_inset_px: float = 6
    grain_enabled: bool = True
    seam_check_band_px: tuple[float, float] = (10, 40)


class BlenderConfig(Model):
    executable: str = "blender"
    device: Literal["HIP", "CPU", "CUDA", "OPTIX", "ONEAPI", "METAL"] = "HIP"
    timeout_s: float = 7200
    presets: dict[str, dict[str, Any]] = Field(default_factory=lambda: {
        "draft": {"engine": "BLENDER_EEVEE", "samples": 32, "scale": 1.0, "timeout_s": 600},
        "final": {"engine": "CYCLES", "samples": 256, "denoise": True, "scale": 1.0},
        "preview": {"engine": "BLENDER_EEVEE", "samples": 8, "scale": 0.25, "timeout_s": 300},
    })


class RenderConfig(Model):
    focus: str = "presenter"
    infinite_depth_m: float = 1000.0
    blur_layers: int = 12
    blur_sigma_per_coc: float = 0.25
    blur_sigma_per_coc_range: tuple[float, float] = (0.12, 0.6)
    pixel_sigma_px: float = 0.29
    tv_guard_sigmas: float = 3.0
    blender: BlenderConfig = BlenderConfig()


class AnimationConfig(Model):
    seam_calm_band_px: float = 60
    seam_max_motion_px_per_frame: float = 0.5
    seam_max_luma_change_per_frame: float = 0.004
    reuse_max_parallax_px: float = 1.0     # render / TV loop reuse: worst eye-shift parallax (TV px / blur)
    relight_reuse_angle_deg: float = 5.0
    relight_reuse_cct_k: float = 150.0
    relight_reuse_intensity_rel: float = 0.1
    sync_search_frames: int = 3
    sync_max_offset_share: float = 0.2     # per-frame sync check: refined frames off the prediction (share)
    patterns_via_video: bool = False
    tv_loop_crf: int = 10
    backdrops_folder: str = "data/backdrops"
    keep_renders: int = 3                  # window renders kept per scene (plus those a prepared backdrop uses)


class LightingConfig(Model):
    mirror: bool = True                    # equirect handedness of the 360 export (studio.lighting.analysis)
    tv_zones: tuple[int, int] = (3, 2)
    tv_zone_level: float = 0.75
    aeb_brackets: int = 0                  # photos per AEB burst of the 360 camera (0: the first burst's count)
    burst_settle_s: float = 5.0            # a burst counts once its files stayed unchanged this long
    capture_timeout_s: float = 900.0       # waiting for one bracket burst (folder mode)
    relight_iterations: int = 3
    test_thresholds: dict[str, float] = Field(default_factory=lambda: {
        "direction_deg": 15.0, "intensity_ratio": 0.25, "cct_k": 400.0})


class AudioConfig(Model):
    enabled: bool = False
    device: Optional[str | int] = None
    sample_rate_hz: int = 48000
    offset_s: float = 0.25


class RecordingConfig(Model):
    folder: str = "data/recordings"
    codec: str = "libx264"
    crf: int = 16
    preset: str = "medium"
    max_gap_fill_s: float = 10.0
    keyframe_interval_s: float = 2.0
    audio: AudioConfig = AudioConfig()


class SessionConfig(Model):
    warmup_min: float = 25
    calibrations_folder: str = "data/calibrations"
    lighting_folder: str = "data/lighting"


class SetupAssumptions(Model):
    """Heights from the floor, distances in metres."""
    camera_height_m: float = 1.15
    camera_to_presenter_m: float = 2.0
    presenter_to_screen_m: float = 0.35
    head_top_height_m: float = 1.37
    head_margin_m: float = 0.05
    table_height_m: float = 0.75
    camera_to_table_m: float = 1.70


class ScenesConfig(Model):
    folder: str = "scenes"
    min_lstar: float = 30.0
    max_dark_fraction: float = 0.01
    min_mean_lstar: float = 50.0


class Config(Model):
    hardware: HardwareConfig = HardwareConfig()
    ui: UIConfig = UIConfig()
    network: NetworkConfig = NetworkConfig()
    capture: CaptureConfig = CaptureConfig()
    patterns: PatternsConfig = PatternsConfig()
    geometry: GeometryConfig = GeometryConfig()
    color: ColorConfig = ColorConfig()
    thresholds: ThresholdsConfig = ThresholdsConfig()
    compositing: CompositingConfig = CompositingConfig()
    render: RenderConfig = RenderConfig()
    recording: RecordingConfig = RecordingConfig()
    session: SessionConfig = SessionConfig()
    setup_assumptions: SetupAssumptions = SetupAssumptions()
    scenes: ScenesConfig = ScenesConfig()
    animation: AnimationConfig = AnimationConfig()
    lighting: LightingConfig = LightingConfig()
    root: str = "."  # project folder, filled in by load_config


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

class CameraModel(Model):
    width: int
    height: int
    K: list[list[float]]                      # 3x3
    dist: list[float] = Field(default_factory=lambda: [0.0] * 5)  # k1 k2 p1 p2 k3
    rms_px: Optional[float] = None            # ChArUco calibration error when measured
    source: Literal["estimate", "charuco", "simulation"] = "estimate"

    def K_np(self) -> np.ndarray:
        return np.asarray(self.K, dtype=np.float64)

    def dist_np(self) -> np.ndarray:
        return np.asarray(self.dist, dtype=np.float64)


class TVPose(Model):
    """X_cam = R · X_tv + t."""
    rvec: list[float]   # Rodrigues, 3
    tvec: list[float]   # metres, 3

    def R(self) -> np.ndarray:
        import cv2
        R, _ = cv2.Rodrigues(np.asarray(self.rvec, dtype=np.float64).reshape(3, 1))
        return R

    def t(self) -> np.ndarray:
        return np.asarray(self.tvec, dtype=np.float64).reshape(3)

    def camera_center_tv(self) -> np.ndarray:
        """Camera position in the TV frame: C = -Rᵀ t."""
        return -self.R().T @ self.t()


class TVMarker(Model):
    id: int
    dictionary: str
    corners_px: list[list[float]]   # 4 corners in TV pixels, ArUco order: TL, TR, BR, BL


class PoseResult(Model):
    pose: TVPose
    H_tv_to_cam: list[list[float]]   # TV pixels -> UNDISTORTED camera pixels
    reprojection_error_px: float
    marker_count: int
    distance_m: float                # camera -> TV plane distance (along the normal)
    angles_deg: dict[str, float]     # yaw, pitch, roll of the TV as seen by the camera


class Seam(Model):
    points_px: list[list[float]]   # top edge of the active area, RAW camera pixels, left to right
    mean_y_px: float
    tilt_deg: float
    side_edges_visible: bool = False


class ProbePosition(Model):
    position_tv_m: list[float]
    camera_distance_m: float                  # Euclidean distance camera centre -> marker centre
    screen_gap_m: float
    exclusion_zone_tv_px: list[list[float]]   # polygon in TV pixels hidden by the probe
    camera_z_m: Optional[float] = None        # depth (camera z) of the marker centre: the focus distance


class BodyAnalysis(Model):
    method: str
    head_top_px: Optional[float] = None
    margin_px: Optional[float] = None
    tv_bottom_hidden: Optional[bool] = None
    person_detected: bool = False


class SetupResult(Model):
    head_on_tv_m: float
    screen_top_min_m: float
    screen_top_actual_m: float
    head_margin_on_tv_m: float
    field_at_tv_m: tuple[float, float]     # width, height of the field of view at the TV plane
    seam_px: float                         # from the top of the image
    seam_pct: float
    tv_blur_px: float
    min_gap_2px_m: float
    min_gap_3px_m: float
    table_hides_bottom: bool
    table_on_tv_m: float
    side_extension_needed: bool
    moire_verdict: Literal["ok", "borderline", "risk"]
    instructions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Color, analysis, lighting
# ---------------------------------------------------------------------------

@dataclass
class NoiseModel:
    levels: np.ndarray        # (N,) encoded levels 0..1
    sigma_rgb: np.ndarray     # (N, 3) per-channel standard deviation at that level
    correlation_px: float = 0.0  # spatial correlation radius of the grain (0 = white)


class FlickerResult(Model):
    amplitude: float
    band_cycles_per_frame: float
    ok: bool


class MoireResult(Model):
    score: float
    ok: bool
    instruction: Optional[str] = None


class BlackResult(Model):
    mean_level: float
    lift: float
    blotches: bool
    ok: bool
    instruction: Optional[str] = None


class DriftState(Model):
    camera_moved: bool
    shift_px: float
    light_changed: bool
    gray_card_delta_e: Optional[float] = None


class Instruction(Model):
    """A message for the presenter. `text` is English; it is translated by studio.i18n at display time."""
    text: str
    level: Literal["info", "action", "alert"] = "info"
    step: Optional[str] = None
    params: dict[str, Any] = Field(default_factory=dict)   # values interpolated into `text` ({cm}, {iso}...)


class LightingAnalysis(Model):
    cct_k: float
    duv: float
    dominant_direction_tv: list[float]   # unit vector, TV frame, pointing TO the light
    azimuth_deg: float                   # 0 = towards the camera (+Z), positive towards +X
    elevation_deg: float
    directional_fraction: float          # 0 = diffuse, 1 = single source
    ambient_rgb_lin: list[float]
    sources: list[dict[str, Any]] = Field(default_factory=list)


class TVLightTransport(Model):
    """Light reaching the head position: room alone + one response per TV zone (ARCHITECTURE.md §13)."""
    date: str
    zones: tuple[int, int]                 # columns, rows
    zone_level: float                      # encoded level shown in each white zone
    files: dict[str, str] = Field(default_factory=dict)   # room_hdr, transport_npz (relative paths)
    equirect_size: tuple[int, int] = (0, 0)               # width, height of the stored HDRIs
    equirect_mirror: Optional[bool] = None                # `lighting.mirror` checked on these captures
    notes: list[str] = Field(default_factory=list)


class RelightParams(Model):
    """Backdrop lighting applied inside Blender (ARCHITECTURE.md §13)."""
    key_direction_tv: list[float]          # unit vector towards the key light, TV frame
    key_color_temperature_k: float
    key_intensity: float                   # multiplier of the scene's authored key light
    ambient_rgb_lin: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    ambient_intensity: float = 1.0         # multiplier of the scene's authored world light
    iterations: int = 0
    residual: Optional[float] = None
    source: Literal["authored", "measured", "manual"] = "authored"

    def cache_key(self) -> str:
        """Short identity of the parameters (logs, file names). Reuse decisions compare the parameters with
        tolerances (`studio.render.loops.relight_reusable`), never this key: values on either side of a rounding
        edge would differ."""
        d = [round(v * 20) / 20 for v in self.key_direction_tv]
        return (f"d{d[0]:+.2f}{d[1]:+.2f}{d[2]:+.2f}_k{round(self.key_color_temperature_k / 100) * 100:.0f}"
                f"_i{round(self.key_intensity, 1):.1f}_a{round(self.ambient_intensity, 1):.1f}")


class WindowGeometry(Model):
    """Extended window on the TV plane rendered by Blender (ARCHITECTURE.md §11).

    The window is a rectangle of the plane Z = 0 sampled at the TV pixel pitch; its pixel (i, j) is the TV pixel
    (u, v) = (i + u0, j + v0) (OpenCV convention, v0 is negative when the window extends above the panel).
    """
    u0: int
    v0: int
    width: int
    height: int


class SequenceResult(Model):
    """A rendered window sequence (one frame for a static backdrop)."""
    scene_id: str
    folder: str
    window: WindowGeometry
    frames: int
    fps: float
    color_paths: list[str]                 # 16-bit sRGB PNG per frame
    position_paths: list[str]              # OpenEXR world-position pass per frame (Blender world axes)
    pose: TVPose                           # pose used for the render (reuse check)
    relight: Optional[RelightParams] = None
    preset: str = "draft"
    render_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

class Criterion(Model):
    name: str
    ok: bool
    value: Optional[float | str] = None
    threshold: Optional[float | str] = None
    message: str = ""


class Calibration(Model):
    version: int = 1
    date: str
    mode: Literal["real", "simulation"] = "real"
    camera: CameraModel
    pose: Optional[PoseResult] = None
    seam: Optional[Seam] = None
    probe: Optional[ProbePosition] = None
    files: dict[str, str] = Field(default_factory=dict)   # lut_cube, lut_npy, gain_npy, mask_png, plate_png, noise_json…
    flicker: Optional[FlickerResult] = None
    moire: Optional[MoireResult] = None
    blacks: Optional[BlackResult] = None
    delta_e: dict[str, float] = Field(default_factory=dict)  # mean, max, top_band_mean…
    noise: dict[str, Any] = Field(default_factory=dict)
    lighting: Optional[LightingAnalysis] = None
    optics: dict[str, Any] = Field(default_factory=dict)   # measured blur model (focus_m, panel_sigma_px...)
    seam_edge_offset_px: Optional[float] = None             # lit edge measured on the flat minus the seam
    criteria: list[Criterion] = Field(default_factory=list)
    ready: bool = False


# ---------------------------------------------------------------------------
# Frames, patterns, interfaces
# ---------------------------------------------------------------------------

@dataclass
class Frame:
    image: np.ndarray   # RGB uint8 (H, W, 3), portrait
    t: float            # seconds, monotonic clock
    index: int


@dataclass
class Pattern:
    id: int                      # = id of the displayed ArUco code
    name: str
    kind: str                    # flash, geometry, charuco, flat, moire, patches, ramp, black, flicker
    image: np.ndarray            # RGB uint8 3840x2160
    duration_s: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)   # see ARCHITECTURE.md §4


@dataclass
class Plate:
    rgb: np.ndarray        # float32 (H, W, 3) camera-encoded, 0..1
    mask: np.ndarray       # float32 (H, W), 1 = extension


@runtime_checkable
class FrameSource(Protocol):
    def open(self) -> None: ...
    def read(self) -> Optional[Frame]: ...
    def close(self) -> None: ...


@runtime_checkable
class Display(Protocol):
    """Optional capabilities (TV page, `studio.orchestrator.tv.SimulatedLoopDisplay`): `async play_loop(url, frames,
    fps, first_image=None) -> loop id`, `async idle()`, `loop_clock`, `server_time()` (ARCHITECTURE.md §5)."""
    async def show(self, image: np.ndarray, pattern_id: int) -> None: ...


@runtime_checkable
class RenderEngine(Protocol):
    async def render(self, scene_id: str, view: Literal["tv", "camera"], camera: CameraModel,
                     pose: TVPose, margin_px: int = 0) -> tuple[np.ndarray, np.ndarray]: ...
