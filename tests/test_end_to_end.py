"""End-to-end test: the virtual studio (independent ground truth) against the real calibration chain.

Simulator (`studio.simulation.VirtualStudio`, default truth, probe in place during the empty calibration)
+ `SimulatedDisplay` + `SimulatedSource` + `PlanarEngine`, driven by the real
`studio.orchestrator.sequence.CalibrationSequence`:

1. lens calibration (ChArUco board filmed from several camera positions, as the presenter does by hand);
2. full empty calibration (patterns -> pose, seam, probe, uniformity, LUT, noise, flicker, moire, blacks);
3. backdrop preparation on a planar test scene (`tests/scenes/e2e-planar`: unlit planes at several depths and a
   gradient background);
4. composite (filmed TV + extension plate) compared with what the camera would see if the backdrop were real
   (`VirtualStudio.expected_camera_view` of a camera-view render with the TRUE camera), in two 40 px bands just
   below and just above the seam, outside the feather.

The chain runs once (module fixture, a few minutes); each requirement is a separate test.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":   # run by hand from the project root: python tests/test_end_to_end.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from studio.color.delta_e import delta_e_2000, srgb_to_lab
from studio.config import load_config
from studio.geometry.camera import calibrate_charuco
from studio.geometry.pose import pose_angles
from studio.orchestrator.app import simulation_stage
from studio.orchestrator.distribution import Distributor
from studio.orchestrator.sequence import CalibrationSequence, light_for
from studio.orchestrator.storage import Storage
from studio.patterns import charuco_pattern
from studio.render.engines import PlanarEngine
from studio.render.planar import render_planar_scene
from studio.simulation import SimulatedDisplay, SimulatedSource, VirtualStudio

SCENES = Path(__file__).resolve().parent / "scenes"
SCENE_ID = "e2e-planar"
BAND_PX = 40
BAND_GAP_PX = 2          # extra distance from the feather
COMPOSITE_FRAMES = 8     # composites averaged (noise and grain average out)

# Lens calibration views: (camera centre offset from the TV centre [X, Y, Z] in metres, look-at offset, roll deg).
LENS_VIEWS = [
    ([0.00, 0.00, 1.55], [0.00, 0.00], 0.0),
    ([-0.35, 0.05, 1.60], [0.05, 0.00], 6.0),
    ([0.35, -0.05, 1.60], [-0.05, 0.02], -6.0),
    ([0.00, 0.25, 1.70], [0.00, -0.05], 3.0),
    ([0.00, -0.25, 1.70], [0.02, 0.05], -3.0),
    ([-0.30, -0.20, 1.80], [0.10, 0.05], 10.0),
    ([0.30, 0.20, 1.80], [-0.10, -0.05], -10.0),
    ([0.20, 0.00, 1.45], [-0.15, 0.00], 0.0),
    ([-0.20, 0.10, 1.50], [0.15, -0.05], 4.0),
]


def _look_at(C: np.ndarray, target: np.ndarray, roll_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV pose (R, t) of a camera at C (TV frame) looking at `target`, image x along +X, y down."""
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(np.array([0.0, -1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    a = np.radians(roll_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    R = Rz @ R
    return R, -R @ C


def _lens_calibration(studio: VirtualStudio, cfg) -> tuple:
    """Film the ChArUco board from LENS_VIEWS (the truth's camera is moved, then restored)."""
    import cv2
    truth = studio.truth
    rvec0, tvec0 = truth.rvec.copy(), truth.tvec.copy()
    board = charuco_pattern(cfg)
    images = []
    try:
        for offset, look, roll in LENS_VIEWS:
            C = np.asarray(offset, dtype=np.float64)
            R, t = _look_at(C, np.array([look[0], look[1], 0.0]), roll)
            truth.rvec = cv2.Rodrigues(R)[0].reshape(3)
            truth.tvec = t
            studio.refresh()
            studio.show(board.image, board.id)
            for _ in range(int(truth.latency_frames) + 1):
                frame = studio.capture()
            images.append(frame.image)
    finally:
        truth.rvec, truth.tvec = rvec0, tvec0
        studio.refresh()
    return calibrate_charuco(images, cfg)


def _seam_rows(points: np.ndarray, width: int) -> np.ndarray:
    """Seam y (raw camera px) at every integer column 0..width-1."""
    pts = np.asarray(points, dtype=np.float64)
    order = np.argsort(pts[:, 0])
    return np.interp(np.arange(width), pts[order, 0], pts[order, 1])


def _band_pixels(img: np.ndarray, seam_y: np.ndarray, start: np.ndarray, length: int) -> np.ndarray:
    """Pixels (N, 3) of the band of `length` rows starting at row `start(x)` in every column."""
    h, w = img.shape[:2]
    out = []
    for x in range(w):
        r0 = int(np.ceil(start[x]))
        rows = np.arange(r0, r0 + length)
        rows = rows[(rows >= 0) & (rows < h)]
        out.append(img[rows, x])
    return np.concatenate(out, axis=0)


def run_chain(tmp: Path) -> dict:
    """The whole chain (also used by hand to print the measured errors)."""
    cfg = load_config(use_local=False, overrides={
        "ui": {"locale": "en"},
        "scenes": {"folder": str(SCENES)},
        "session": {"calibrations_folder": str(tmp / "calibrations"), "lighting_folder": str(tmp / "lighting")},
        "recording": {"folder": str(tmp / "recordings")},
    })
    studio = VirtualStudio(cfg, seed=0)
    lens, lens_rms = _lens_calibration(studio, cfg)
    storage = Storage(cfg)
    storage.save_camera(lens, "simulation")

    events: list[dict] = []
    distributor = Distributor(SimulatedSource(studio), cfg, step_mode=True)
    seq = CalibrationSequence(cfg, distributor, SimulatedDisplay(studio), PlanarEngine(cfg), storage,
                              events.append, mode="simulation",
                              on_stage=lambda stage: simulation_stage(studio, stage))
    scene = json.loads((SCENES / SCENE_ID / "scene.json").read_text(encoding="utf-8"))
    recalibrations = {}
    distributor.start()
    try:
        # the "empty_calibration" stage puts the 360 probe in place in the virtual studio
        calib = asyncio.run(seq.empty_calibration())
        empty_lights = [e["color"] for e in events if e.get("type") == "light"]
        compositor = asyncio.run(seq.prepare_backdrop(SCENE_ID))

        # Composite: the presenter has taken the probe away; the TV shows the backdrop (after the latency).
        studio.probe_present = False
        for _ in range(int(studio.truth.latency_frames) + 1):
            studio.capture()
        composite = np.mean([compositor.compose(studio.capture().image).astype(np.float64)
                             for _ in range(COMPOSITE_FRAMES)], axis=0) / 255.0
        rgb, depth = render_planar_scene(scene, studio.true_camera(), studio.true_pose(), "camera", cfg,
                                         folder=SCENES / SCENE_ID)
        expected = studio.expected_camera_view(rgb, depth, noise=False).astype(np.float64) / 255.0

        # Presenter seated, short recalibration: without, then with the ring light lighting the screen.
        for ring in (False, True):
            studio.ring_light = ring
            n_events = len(events)
            recal = asyncio.run(seq.seating_and_recalibration())
            lights = [e["color"] for e in events[n_events:] if e.get("type") == "light"]
            recalibrations[ring] = (recal, lights[-1] if lights else None)
    finally:
        distributor.stop()
        studio.ring_light = False
    return {"cfg": cfg, "studio": studio, "lens": lens, "lens_rms": lens_rms, "calib": calib, "events": events,
            "composite": composite, "expected": expected, "plate": seq.plate, "recalibrations": recalibrations,
            "empty_light": empty_lights[-1] if empty_lights else None}


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    return run_chain(tmp_path_factory.mktemp("e2e"))


def test_lens_calibration(chain):
    true_K = np.asarray(chain["studio"].truth.K)
    K = np.asarray(chain["lens"].K)
    assert chain["lens_rms"] < 0.5
    assert abs(K[0, 0] / true_K[0, 0] - 1) < 0.002


def test_pose_recovered(chain):
    calib, studio = chain["calib"], chain["studio"]
    import cv2
    R = cv2.Rodrigues(np.asarray(calib.pose.pose.rvec, np.float64))[0]
    t = np.asarray(calib.pose.pose.tvec, np.float64)
    R0 = studio.truth.R()
    t0 = studio.truth.t()
    C, C0 = -R.T @ t, -R0.T @ t0
    assert np.linalg.norm(C - C0) <= 0.005, f"camera centre error {np.linalg.norm(C - C0) * 1000:.2f} mm"
    a, a0 = pose_angles(R), pose_angles(R0)
    for k in ("yaw", "pitch", "roll"):
        assert abs(a[k] - a0[k]) <= 0.2, f"{k}: {a[k]:.3f} vs {a0[k]:.3f}"
    geodesic = np.degrees(np.arccos(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1)))
    assert geodesic <= 0.2


def test_seam_recovered(chain):
    calib, studio = chain["calib"], chain["studio"]
    width = studio.truth.width
    est = _seam_rows(calib.seam.points_px, width)
    true_pts, _ = studio.true_seam()
    true = _seam_rows(true_pts, width)
    assert np.max(np.abs(est - true)) <= 1.0, f"seam error max {np.max(np.abs(est - true)):.3f} px"


def test_probe_located(chain):
    calib, studio = chain["calib"], chain["studio"]
    assert calib.probe is not None, "360 probe marker not found"
    err = np.linalg.norm(np.asarray(calib.probe.position_tv_m) - studio.true_probe_position())
    assert err <= 0.01, f"probe error {err * 100:.2f} cm"


def test_lut_cross_validation(chain):
    de = chain["calib"].delta_e
    assert de["mean"] < 2.0, de


def test_green_light(chain):
    calib = chain["calib"]
    failed = [(c.name, c.value, c.threshold) for c in calib.criteria if not c.ok]
    assert not failed, failed
    assert light_for(calib.criteria) == "green"
    assert chain["empty_light"] == "green"


def _bands(chain):
    cfg, studio = chain["cfg"], chain["studio"]
    width = studio.truth.width
    true_pts, _ = studio.true_seam()
    seam = _seam_rows(true_pts, width)
    boundary = seam + cfg.compositing.seam_inset_px
    half = cfg.compositing.seam_feather_px / 2
    below_start = boundary + half + BAND_GAP_PX
    above_start = boundary - half - BAND_GAP_PX - BAND_PX
    out = {}
    for name, start in (("below", below_start), ("above", above_start)):
        comp = _band_pixels(chain["composite"], seam, start, BAND_PX)
        exp = _band_pixels(chain["expected"], seam, start, BAND_PX)
        out[name] = (comp, exp)
    return out


def test_composite_matches_reality_on_both_sides_of_the_seam(chain):
    bands = _bands(chain)
    means = {}
    for name, (comp, exp) in bands.items():
        de = np.asarray(delta_e_2000(comp, exp), dtype=np.float64)
        means[name] = float(de.mean())
    assert means["below"] < 2.0 and means["above"] < 2.0, means


def test_no_colour_step_across_the_seam(chain):
    bands = _bands(chain)
    bias = {}
    for name, (comp, exp) in bands.items():
        bias[name] = np.asarray(srgb_to_lab(comp), np.float64).mean(axis=0) - np.asarray(srgb_to_lab(exp),
                                                                                        np.float64).mean(axis=0)
    step = float(np.linalg.norm(bias["above"] - bias["below"]))
    # measured 0.48 with the per-channel input-domain gain (panel tint and viewing-angle gamma of the simulated
    # panel's top edge); an achromatic gain applied to camera-encoded values gave 0.68 (rig with the camera farther)
    assert step < COLOUR_STEP_MAX, {k: v.round(3).tolist() for k, v in bias.items()}


STRIPED_WALL = "striped-wall"   # textured wall just behind the panel, across the seam (tests/scenes/e2e-planar)
COLOUR_STEP_MAX = 0.6           # ΔE between the mean colour errors just above and just below the seam
SHARPNESS_TOLERANCE = 1.25      # filmed TV, extension and reality must have the same detail (ratio of edge energy)


def _stripe_columns(chain) -> np.ndarray:
    """Camera columns where the striped wall is seen on both sides of the seam (10 px margin)."""
    studio = chain["studio"]
    scene = json.loads((SCENES / SCENE_ID / "scene.json").read_text(encoding="utf-8"))
    wall = next(o for o in scene["objects"] if o["id"] == STRIPED_WALL)
    (x, y, z), (w, _h) = wall["position"], wall["size"]
    top = studio.truth.active_area_m[1] / 2
    pts = studio.project(np.array([[x - w / 2, top, z], [x + w / 2, top, z]]))
    c0, c1 = sorted(pts[:, 0])
    return np.arange(int(np.ceil(c0)) + 10, int(np.floor(c1)) - 10)


def _edge_energy(img: np.ndarray, rows_start: np.ndarray, cols: np.ndarray) -> float:
    """Mean squared horizontal difference of the luminance in the band (vertical stripes: their edges)."""
    lum = img @ np.array([0.2126, 0.7152, 0.0722])
    out = []
    for x in cols:
        r0 = int(np.ceil(rows_start[x]))
        rows = np.arange(r0, r0 + BAND_PX)
        out.append((lum[rows, x + 1] - lum[rows, x]) ** 2)
    return float(np.mean(np.concatenate(out)))


def sharpness(chain) -> dict[str, float]:
    """Edge energy of the composite relative to reality, just below (filmed TV) and above (extension) the seam."""
    cfg, studio = chain["cfg"], chain["studio"]
    width = studio.truth.width
    true_pts, _ = studio.true_seam()
    seam = _seam_rows(true_pts, width)
    boundary = seam + cfg.compositing.seam_inset_px
    half = cfg.compositing.seam_feather_px / 2
    starts = {"below": boundary + half + BAND_GAP_PX, "above": boundary - half - BAND_GAP_PX - BAND_PX}
    cols = _stripe_columns(chain)
    out = {}
    for name, start in starts.items():
        out[name] = _edge_energy(chain["composite"], start, cols) / _edge_energy(chain["expected"], start, cols)
    return out


def test_same_sharpness_on_both_sides_of_the_seam(chain):
    """Textured content just behind the panel: the extension must be as sharp as the filmed TV and as reality
    (focus distance measured, panel blur measured). Before: the 2 m assumed focus and sigma = d/2.5 made the
    extension visibly softer or sharper than the filmed TV just below the seam."""
    r = sharpness(chain)
    for name, ratio in r.items():
        assert 1 / SHARPNESS_TOLERANCE < ratio < SHARPNESS_TOLERANCE, r
    assert 1 / SHARPNESS_TOLERANCE < r["above"] / r["below"] < SHARPNESS_TOLERANCE, r


def _criterion(calib, name):
    return next((c for c in calib.criteria if c.name == name), None)


def test_focus_and_panel_blur_are_measured(chain):
    """The simulated camera stands farther than the setup assumptions and its f-number differs from cfg: the
    calibration measures the focus distance (probe depth) and the blur per CoC diameter (marker edges). Before: the
    2 m assumption and sigma = d / 2.5 were used whatever the rig."""
    optics, truth, cfg = chain["calib"].optics, chain["studio"].truth, chain["cfg"]
    assert optics["focus_source"] == "probe" and abs(optics["focus_m"] - truth.focus_m) < 0.03, optics
    assert abs(truth.focus_m - cfg.setup_assumptions.camera_to_presenter_m) > 0.2
    # truth: sigma = d_true / 4 with d_true = d_cfg * N_cfg / N_true
    k_true = truth.sigma_per_coc_diameter * cfg.hardware.camera.aperture_equiv / truth.f_number
    assert optics["sigma_per_coc_source"] == "panel"
    assert optics["sigma_per_coc"] == pytest.approx(k_true, rel=0.1), optics


def test_seam_checks_pass(chain):
    """The lit edge matches the computed seam, and the filmed backdrop matches the plate below the seam (presenter
    seated, ring light off)."""
    calib = chain["calib"]
    edge = _criterion(calib, "seam_edge")
    assert edge is not None and edge.ok and abs(edge.value) < 0.5
    calm, _ = chain["recalibrations"][False]
    match = _criterion(calm, "seam_match")
    assert match is not None and match.ok, (match.value, match.threshold)


def test_recalibration_blacks_against_the_empty_set(chain):
    """Ring light off: the black matches the empty-set black. Ring light on: lifted blacks, no green light."""
    calm, calm_light = chain["recalibrations"][False]
    lit, lit_light = chain["recalibrations"][True]
    off, on = _criterion(calm, "blacks"), _criterion(lit, "blacks")
    assert off is not None and on is not None
    assert off.ok, (off.value, off.threshold)
    failed = [(c.name, c.value, c.threshold) for c in calm.criteria if not c.ok]
    assert calm.ready and calm_light == "green", failed
    assert not on.ok and on.value > on.threshold
    assert not lit.ready and lit_light != "green"


if __name__ == "__main__":   # measured errors, by hand: python tests/test_end_to_end.py
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        c = run_chain(Path(tmp))
        print("criteria:", [(x.name, x.ok, x.value) for x in c["calib"].criteria])
        print("delta_e:", c["calib"].delta_e)
        print("optics:", c["calib"].optics, "truth focus", c["studio"].truth.focus_m)
        for name, (comp, exp) in _bands(c).items():
            de = np.asarray(delta_e_2000(comp, exp), dtype=np.float64)
            bias = np.asarray(srgb_to_lab(comp), np.float64).mean(0) - np.asarray(srgb_to_lab(exp), np.float64).mean(0)
            print(name, "dE mean", round(float(de.mean()), 3), "p95", round(float(np.percentile(de, 95)), 3),
                  "Lab bias", bias.round(3))
        print("sharpness:", sharpness(c))
        for ring, (recal, light) in c["recalibrations"].items():
            print("recal ring", ring, light, [(x.name, x.ok, x.value) for x in recal.criteria if not x.ok])
