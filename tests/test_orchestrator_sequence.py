"""CalibrationSequence chaining with doubles (no module of another agent is imported)."""
from __future__ import annotations

import asyncio
import importlib
import json
import time
import types

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.contracts import (BlackResult, BodyAnalysis, CameraModel, DriftState, FlickerResult, Frame, Instruction,
                              LightingAnalysis, MoireResult, NoiseModel, Pattern, Plate, PoseResult, ProbePosition,
                              Seam, TVPose)
from studio.orchestrator import sequence as seq_mod
from studio.orchestrator.distribution import Distributor
from studio.orchestrator.sequence import CalibrationError, CalibrationSequence, ConsoleNotifier, light_for
from studio.orchestrator.session import Session
from studio.orchestrator.storage import Storage

CAM = (60, 100)    # camera width, height (small for the tests)
TV = (192, 108)
SX, SY = CAM[0] / TV[0], 40 / TV[1]   # the TV occupies the camera rows 30..70, full width


@pytest.fixture
def cfg(tmp_path):
    scenes = tmp_path / "scenes"
    (scenes / "fanfa-test").mkdir(parents=True)
    (scenes / "fanfa-test" / "scene.json").write_text(json.dumps(
        {"id": "fanfa-test", "name": "Test", "brand": "fanfa", "description": "",
         "key_light": {"direction": [-0.6, 0.4, 0.7], "color_temperature_k": 5600}}), encoding="utf-8")
    return load_config(use_local=False, overrides={
        "root": str(tmp_path),
        "ui": {"locale": "en"},
        "hardware": {"camera": {"resolution_px": list(CAM)}, "tv": {"resolution_px": list(TV)}},
        "patterns": {"frames_per_pattern": 3},
        "scenes": {"folder": "scenes"},
        "session": {"calibrations_folder": "calib", "lighting_folder": "lighting"},
        "recording": {"folder": "videos"},
    })


# ---------------------------------------------------------------------------
# Fake studio: the camera sees the TV image squeezed into rows 30..70
# ---------------------------------------------------------------------------

class FakeStudio:
    def __init__(self):
        self.tv_image = np.full((TV[1], TV[0], 3), 128, np.uint8)
        self.ids: list[int] = []
        self.index = 0
        self.probe_present = True
        self.presenter_present = False
        self.stream_down = False       # the camera stream delivers nothing (USB drop)
        self.frame_size = CAM          # (width, height) delivered by the camera


class FakeSource:
    def __init__(self, studio):
        self.studio = studio

    def open(self):
        pass

    def read(self):
        if self.studio.stream_down:
            time.sleep(0.005)
            return None
        if self.studio.frame_size != CAM:
            w, h = self.studio.frame_size
            return Frame(image=np.zeros((h, w, 3), np.uint8), t=self.studio.index / 25.0, index=self.studio.index)
        img = np.full((CAM[1], CAM[0], 3), 90, np.uint8)
        img[30:70] = cv2.resize(self.studio.tv_image, (CAM[0], 40), interpolation=cv2.INTER_AREA)
        self.studio.index += 1
        return Frame(image=img, t=self.studio.index / 25.0, index=self.studio.index)

    def close(self):
        pass


class FakeDisplay:
    def __init__(self, studio):
        self.studio = studio

    async def show(self, image, pattern_id):
        self.studio.tv_image = np.asarray(image)
        self.studio.ids.append(pattern_id)


class FakeEngine:
    def __init__(self):
        self.calls = []

    async def render(self, scene_id, view, camera, pose, margin_px=0):
        self.calls.append((scene_id, view))
        w, h = TV if view == "tv" else (camera.width, camera.height)
        return np.full((h, w, 3), 0.7, np.float32), np.full((h, w), 3.0, np.float32)


def _img(rgb=(0.5, 0.5, 0.5)):
    return np.broadcast_to((np.asarray(rgb) * 255).astype(np.uint8), (TV[1], TV[0], 3)).copy()


def _patches_pattern(pid, n=40, seed=0):
    rng = np.random.default_rng(seed)
    meta = []
    for i in range(n):
        meta.append({"center_px": [10 + (i % 10) * 18, 10 + (i // 10) * 15], "half_side_px": 4.0,
                     "rgb": rng.random(3).round(3).tolist(), "index": i, "top_band": i < 10})
    return Pattern(id=pid, name=f"patches {pid}", kind="patches", image=_img(), meta={"patches": meta})


def color_chain(x, offset=0.05):
    return 0.9 * np.asarray(x, dtype=np.float64) + offset


def make_fakes(state):
    """Fake studio modules. `state` holds knobs and records calls."""
    cam = CameraModel(width=CAM[0], height=CAM[1], K=[[100, 0, 29.5], [0, 100, 49.5], [0, 0, 1]], source="estimate")
    H = np.array([[SX, 0, 0], [0, SY, 30], [0, 0, 1]], dtype=np.float64)
    pose = TVPose(rvec=[np.pi, 0, 0], tvec=[0, 0.2, 2.3])

    def empty_calibration_sequence(cfg, exclusion_tv_px=None, visible_tv_px=None):
        state["sequences"].append(exclusion_tv_px)
        base = [Pattern(0, "flash", "flash", _img((0.9,) * 3)),
                Pattern(1, "geometry", "geometry", _img()),
                Pattern(2, "flat 50", "flat", _img(), meta={"rgb": [0.5] * 3}),
                Pattern(3, "flat 18", "flat", _img((0.18,) * 3), meta={"rgb": [0.18] * 3}),
                Pattern(4, "flicker", "flicker", _img()),
                Pattern(5, "moire h", "moire", _img(), meta={"period_px": 2, "orientation": "h"}),
                _patches_pattern(6 if exclusion_tv_px is None else 16),
                Pattern(7, "black", "black", _img((0,) * 3)),
                Pattern(0, "flash", "flash", _img((0.9,) * 3))]
        return base

    def recalibration_sequence(cfg, zones=None, visible_tv_px=None):
        return [Pattern(20, "flat", "flat", _img(), meta={"rgb": [0.5] * 3}),
                Pattern(21, "moire", "moire", _img()), _patches_pattern(22, seed=1)]

    def wait_for_pattern(source, pattern_id, cfg, n_frames=None, timeout=None, code_required=True):
        if state.get("pattern_timeout") == pattern_id:
            raise TimeoutError("code never seen")
        return [source.read() for _ in range(n_frames or cfg.patterns.frames_per_pattern)]

    def extract_patches(images, pattern, camera, H_tv_to_cam, cfg, exclusion_cam=None):
        state["extract_H"] = np.asarray(H_tv_to_cam)
        state["exclusion_cam"] = exclusion_cam
        rgb = np.asarray([p["rgb"] for p in pattern.meta["patches"]])
        offset = state.get("offset", 0.05)
        values = color_chain(rgb, offset)
        valid = np.ones(len(rgb), dtype=bool)
        valid[-1] = False
        return values, valid

    def fit_lut(inputs, outputs, cfg, weights=None):
        state["fits"].append(len(inputs))
        return np.zeros((3, 3, 3, 3), np.float32)

    def apply_lut(image, lut):
        return color_chain(image).astype(np.float32)

    def delta_e_2000(a, b):
        return np.linalg.norm(np.asarray(a, float) - np.asarray(b, float), axis=-1) * 100

    def locate_probe(image, camera, pose_, cfg):
        if not state["studio"].probe_present:
            return None
        return ProbePosition(position_tv_m=[0, 0, 0.35], camera_distance_m=2.0, screen_gap_m=0.35, camera_z_m=1.98,
                             exclusion_zone_tv_px=[[80, 40], [110, 40], [110, 80], [80, 80]])

    def project_tv_points(points_m, camera, pose_):
        W, Ht = TV
        px, py = 1.660 / W, 0.934 / Ht
        p = np.asarray(points_m).reshape(-1, 3)
        u = p[:, 0] / px + (W - 1) / 2
        v = (Ht - 1) / 2 - p[:, 1] / py
        return np.stack([u * SX, v * SY + 30], axis=1)

    def analyze_body(image, seam, camera, pose_, cfg, expected_tv_image=None):
        if not state["studio"].presenter_present:
            return BodyAnalysis(method="fake", person_detected=False)
        return BodyAnalysis(method="fake", person_detected=True, head_top_px=50.0,
                            margin_px=state.get("margin", 80.0), tv_bottom_hidden=True)

    class Compositor:
        def __init__(self, plate, cfg, noise_model=None, seed=0):
            state["compositor_args"] = (plate, noise_model, seed)

        def compose(self, frame):
            assert isinstance(frame, np.ndarray)
            return frame

    class Recorder:
        def __init__(self, path, width, height, fps, cfg):
            state["recorder"] = self
            self.path, self.size, self.frames, self.closed = path, (width, height), 0, False

        def write(self, image, t=None):
            if state.get("recorder_fails"):
                raise IOError("disk full")
            self.frames += 1

        def close(self):
            self.closed = True
            if state.get("recorder_close_fails"):
                raise IOError("ffmpeg failed (1): no space left on device")
            from pathlib import Path
            Path(self.path).write_bytes(b"video")

    class DriftMonitor:
        def __init__(self, reference, fixed_mask, gray_card_roi, cfg):
            pass

        def check(self, image):
            return DriftState(camera_moved=state.get("moved", False), shift_px=3.0, light_changed=False)

    def write_hdr(path, hdr):
        state["hdr_path"] = path

    mods = {
        "studio.patterns": types.SimpleNamespace(
            empty_calibration_sequence=empty_calibration_sequence, recalibration_sequence=recalibration_sequence,
            charuco_pattern=lambda cfg: Pattern(30, "charuco", "charuco", _img())),
        "studio.patterns.layout": types.SimpleNamespace(dictionary=lambda name: None),
        "studio.capture": types.SimpleNamespace(wait_for_pattern=wait_for_pattern),
        "studio.geometry.camera": types.SimpleNamespace(
            estimated_camera=lambda cfg: cam,
            calibrate_charuco=lambda images, cfg: (cam.model_copy(update={"source": "charuco"}), 0.42)),
        "studio.geometry.pose": types.SimpleNamespace(
            detect_tv_markers=lambda image, cfg: ["markers"],
            estimate_tv_pose=lambda det, camera, cfg: PoseResult(
                pose=pose, H_tv_to_cam=H.tolist(), reprojection_error_px=state.get("reproj", 0.3), marker_count=20,
                distance_m=2.3, angles_deg={"yaw": 0, "pitch": 0, "roll": 0}),
            project_tv_points=project_tv_points),
        "studio.geometry.seam": types.SimpleNamespace(
            compute_seam=lambda camera, pose_, cfg: Seam(points_px=[[0, 30], [59, 30]], mean_y_px=30.0, tilt_deg=0),
            extension_mask=lambda seam, camera, cfg: np.r_[np.ones((30, CAM[0])), np.zeros((70, CAM[0]))]),
        "studio.geometry.probe": types.SimpleNamespace(
            locate_probe=locate_probe,
            placement_instructions=lambda position, cfg, camera_to_tv_m=None: [Instruction(
                text="Move the chair back by {cm} cm (away from the screen): too close to the screen for moire "
                     "(panel blur {blur} px, minimum {min} px).", level="action", params={"cm": 8, "blur": 1, "min": 2})]),
        "studio.geometry.optics": types.SimpleNamespace(
            tv_blur_px=lambda gap, cfg, camera_to_presenter_m=None: state.get("blur", 3.0),
            panel_depth_at_seam=lambda pose_, cfg: 2.3,
            sigma_per_coc_from_panel=lambda sigma, depth, focus, cfg, camera=None: 0.3,
            blur_model=lambda cfg, camera, pose_, optics: types.SimpleNamespace(tv_margin_px=lambda: 0,
                                                                              optics=optics)),
        "studio.geometry.psf": types.SimpleNamespace(
            measure_panel_blur=lambda image, markers, camera, pose_, cfg, valid_mask=None, to_light=None: None),
        "studio.geometry.edge": types.SimpleNamespace(
            lit_edge_offset=lambda flat, black, seam, to_light=None: types.SimpleNamespace(
                offset_px=state.get("edge_offset", 0.1), spread_px=0.05, columns=60)),
        "studio.analysis.seam_check": types.SimpleNamespace(
            check_seam=lambda frames, plate, seam, cfg, exclude=None: types.SimpleNamespace(
                delta_e_mean=state.get("seam_de", 0.5), delta_e_p95=1.0, lab_bias=[0, 0, 0], sharpness_ratio=1.0,
                pixels=500),
            seam_check_ok=lambda r, cfg: r.delta_e_mean < cfg.thresholds.delta_e_mean_max),
        "studio.color.model": importlib.import_module("studio.color.model"),
        "studio.geometry.body": types.SimpleNamespace(analyze_body=analyze_body),
        "studio.color.patches": types.SimpleNamespace(extract_patches=extract_patches),
        "studio.color.lut": types.SimpleNamespace(fit_lut=fit_lut, apply_lut=apply_lut,
                                                  normalize_by_gain=lambda v, g: np.asarray(v) / 1.0),
        "studio.color.delta_e": types.SimpleNamespace(delta_e_2000=delta_e_2000),
        "studio.color.uniformity": types.SimpleNamespace(
            gain_map=lambda img, mask, cfg, **kw: np.ones(img.shape[:2], np.float32),
            combine=lambda maps: np.mean(np.stack(maps), axis=0)),
        "studio.color.noise": types.SimpleNamespace(
            measure_noise=lambda frames, mask, cfg: NoiseModel(levels=np.linspace(0, 1, 3),
                                                               sigma_rgb=np.full((3, 3), 0.01))),
        "studio.analysis.flicker": types.SimpleNamespace(
            analyze=lambda frames, mask, cfg: FlickerResult(amplitude=0.001, band_cycles_per_frame=0, ok=True)),
        "studio.analysis.moire": types.SimpleNamespace(
            analyze=lambda img, ref, mask, cfg: MoireResult(score=state.get("moire", 0.05),
                                                            ok=state.get("moire", 0.05) < 0.15)),
        "studio.analysis.blacks": types.SimpleNamespace(
            analyze=lambda img, mask, cfg, reference_image=None: BlackResult(mean_level=0.02, lift=0.01,
                                                                             blotches=False, ok=True)),
        "studio.analysis.exposure": types.SimpleNamespace(exposure_advice=lambda image, roi, cfg: []),
        "studio.analysis.drift": types.SimpleNamespace(DriftMonitor=DriftMonitor),
        "studio.render.plate": types.SimpleNamespace(
            build_tv_image=lambda rgb, depth, cfg, *, camera, pose, **kw: (rgb * 255).astype(np.uint8),
            build_extension_plate=lambda rgb, depth, cfg, *, camera, lut, gain, mask, **kw: Plate(
                rgb=rgb, mask=np.asarray(mask, np.float32))),
        "studio.compositing": types.SimpleNamespace(Compositor=Compositor, Recorder=Recorder,
                                                    PreviewStream=lambda: types.SimpleNamespace(
                                                        publish=lambda img: None)),
        "studio.lighting.hdr": types.SimpleNamespace(
            merge_brackets=lambda paths, times: np.ones((8, 16, 3), np.float32), write_hdr=write_hdr),
        "studio.lighting.analysis": types.SimpleNamespace(
            analyze_hdri=lambda hdr, cfg: LightingAnalysis(cct_k=5600, duv=0.001, dominant_direction_tv=[0, 0, 1],
                                                           azimuth_deg=-35, elevation_deg=20,
                                                           directional_fraction=0.6, ambient_rgb_lin=[0.1] * 3)),
        "studio.lighting.advice": types.SimpleNamespace(
            ring_light_advice=lambda analysis, key_light, cfg: Instruction(
                text="Place the ring light {side}, about {deg} degrees.", level="action",
                params={"side": "left", "deg": 35})),
    }
    return mods


@pytest.fixture
def rig(cfg, monkeypatch):
    studio = FakeStudio()
    state = {"studio": studio, "sequences": [], "fits": []}
    mods = make_fakes(state)
    monkeypatch.setattr(seq_mod, "_module", lambda name: mods[name])
    session = Session(cfg, "simulation")
    msgs = []
    session.subscribe(msgs.append)
    distributor = Distributor(FakeSource(studio), cfg, step_mode=True)
    distributor.start()
    stages = []

    def on_stage(stage):
        stages.append(stage)
        if stage == "remove_probe":
            studio.probe_present = False
        elif stage == "seating":
            studio.presenter_present = True

    engine = FakeEngine()
    seq = CalibrationSequence(cfg, distributor, FakeDisplay(studio), engine, Storage(cfg), session,
                              mode="simulation", on_stage=on_stage,
                              params={"probe_removal_timeout_s": 2.0, "seating_timeout_s": 2.0})
    yield types.SimpleNamespace(seq=seq, session=session, msgs=msgs, studio=studio, state=state, stages=stages,
                                engine=engine, cfg=cfg, distributor=distributor)
    seq.stop_now()
    distributor.stop()


def test_empty_calibration_chain(rig):
    calib = asyncio.run(rig.seq.empty_calibration())
    # the probe exclusion regenerated the sequence, resumed after the geometry pattern
    assert rig.state["sequences"][0] is None and rig.state["sequences"][1] is not None
    assert rig.studio.ids == [0, 1, 2, 3, 4, 5, 16, 7, 0]
    assert rig.state["exclusion_cam"] is not None and rig.state["exclusion_cam"].any()
    np.testing.assert_allclose(rig.state["extract_H"], np.array([[SX, 0, 0], [0, SY, 30], [0, 0, 1]]))
    names = [c.name for c in calib.criteria]
    for n in ("geometry", "flicker", "moire", "delta_e_mean", "delta_e_max", "delta_e_top_band", "reflections",
              "placement"):
        assert n in names
    assert calib.ready and calib.delta_e["mean"] < 1e-3
    # first estimate of the centre response on everything, cross-validation on ~80 %, then everything
    assert rig.state["fits"][0] == 39 and rig.state["fits"][1] < rig.state["fits"][2] == 39
    assert {"seam_edge"} <= set(names) and calib.optics["focus_source"] == "probe"
    assert calib.version == seq_mod.CALIBRATION_VERSION
    assert calib.delta_e["validation_count"] == pytest.approx(round(10 * 0.2) + round(29 * 0.2))
    assert rig.seq.calibration_path is not None and (rig.seq.calibration_path / "calibration.json").exists()
    st = rig.session.state_json()
    # no backdrop on the TV yet: the light is not green (backdrop criterion), whatever the calibration says
    assert st["light"] == "orange" and st["state"] == "empty_calibration" and st["seam_y_px"] == 30.0
    assert next(c for c in st["criteria"] if c["name"] == "backdrop")["ok"] is False
    assert next(s for s in st["steps"] if s["key"] == "empty_calibration")["status"] == "ok"
    texts = [m["text"] for m in rig.msgs if m["type"] == "instruction"]
    assert any(t.startswith("Move the chair back by 8 cm") for t in texts)
    assert "lut" in rig.seq.arrays and "tv_mask" in rig.seq.arrays


def test_color_failure_gives_red_light(rig):
    rig.state["offset"] = 0.3   # measured colours far from the LUT prediction
    calib = asyncio.run(rig.seq.empty_calibration())
    assert not calib.ready
    assert rig.session.light == "red"
    failed = {c.name for c in calib.criteria if not c.ok}
    assert {"delta_e_mean", "delta_e_max"} <= failed
    assert all(c.message for c in calib.criteria if not c.ok)


def test_moire_only_gives_orange(rig):
    rig.state["moire"] = 0.5
    calib = asyncio.run(rig.seq.empty_calibration())
    assert not calib.ready and rig.session.light == "orange"
    assert light_for(calib.criteria) == "orange"


def test_pattern_not_seen_alerts(rig):
    rig.state["pattern_timeout"] = 3
    with pytest.raises(CalibrationError):
        asyncio.run(rig.seq.empty_calibration())
    alerts = [m for m in rig.msgs if m["type"] == "alert"]
    assert alerts and "uniform grey 18 %" in alerts[-1]["text"] and "flat 18" not in alerts[-1]["text"]
    assert rig.session.light == "red"


def test_full_chain_backdrop_seating_ready(rig):
    async def run():
        await rig.seq.empty_calibration()
        await rig.seq.prepare_backdrop("fanfa-test")
        return await rig.seq.seating_and_recalibration()

    calib = asyncio.run(run())
    assert rig.engine.calls == [("fanfa-test", "tv"), ("fanfa-test", "camera")]
    assert rig.stages == ["empty_calibration", "remove_probe", "seating"]
    assert rig.studio.ids[-1] == -1          # final backdrop shown last
    assert 20 in rig.studio.ids and 22 in rig.studio.ids
    names = {c.name for c in calib.criteria}
    assert {"head_margin", "tv_bottom_hidden", "moire_presenter", "stray_light", "delta_e_top_band_presenter"} <= names
    assert calib.ready
    assert {"type": "ready_to_shoot"} in rig.msgs
    assert rig.session.state == "ready"
    assert any(m.get("text") == "You can start recording." for m in rig.msgs)
    plate, noise, seed = rig.state["compositor_args"]
    assert isinstance(plate, Plate) and isinstance(noise, NoiseModel)


def test_seating_head_too_high(rig):
    rig.state["margin"] = 5.0
    rig.seq.params["seating_timeout_s"] = 0.3

    async def run():
        await rig.seq.empty_calibration()
        return await rig.seq.seating_and_recalibration()

    calib = asyncio.run(run())
    assert not calib.ready
    texts = [m["text"] for m in rig.msgs if m["type"] == "instruction"]
    assert any(t.startswith("Your head is too high (5 px below the seam") for t in texts)


def test_probe_removal_timeout_and_confirm(rig):
    async def run(confirm):
        await rig.seq.empty_calibration()
        rig.seq.on_stage = lambda stage: None   # the probe stays in place
        rig.seq.params["probe_removal_timeout_s"] = 0.3
        if confirm:
            rig.seq.confirm("remove_probe")
        return await rig.seq.seating_and_recalibration()

    with pytest.raises(CalibrationError):
        asyncio.run(run(False))
    assert any(m["type"] == "alert" and "still in the frame" in m["text"] for m in rig.msgs)
    rig.seq.calibration = None
    calib = asyncio.run(run(True))   # confirm_step releases the wait
    assert calib is not None


def test_shoot_and_stop(rig):
    async def run():
        await rig.seq.empty_calibration()
        await rig.seq.prepare_backdrop("fanfa-test")
        rig.distributor.capture()
        file = await rig.seq.shoot()
        await asyncio.sleep(0.3)
        assert rig.seq.shooting
        return file, await rig.seq.stop()

    file, stopped = asyncio.run(run())
    assert file == stopped and file.endswith("_fanfa-test.mp4")
    rec = rig.state["recorder"]
    assert rec.closed and rec.frames > 0 and rec.size == CAM
    assert rig.session.recording["active"] is False
    assert rig.session.state == "ready"


def test_shoot_requires_backdrop(rig):
    with pytest.raises(CalibrationError):
        asyncio.run(rig.seq.shoot())


def test_drift_alert_while_shooting(rig):
    rig.state["moved"] = True
    rig.seq.params["drift_period_s"] = 0.04   # one frame at 25 fps

    async def run():
        await rig.seq.empty_calibration()
        await rig.seq.prepare_backdrop("fanfa-test")
        rig.distributor.capture()
        await rig.seq.shoot()
        await asyncio.sleep(0.3)
        await rig.seq.stop()

    asyncio.run(run())
    assert any(m["type"] == "alert" and m["code"] == "camera_moved" for m in rig.msgs)


def test_lens_calibration_saved_and_reused(rig, monkeypatch):
    monkeypatch.setattr(rig.seq, "_collect_charuco_views", lambda n: [np.zeros((CAM[1], CAM[0], 3), np.uint8)] * n)
    cam = asyncio.run(rig.seq.calibrate_lens())
    assert cam.source == "charuco" and cam.rms_px == pytest.approx(0.42)
    assert Storage(rig.cfg).load_camera("simulation").source == "charuco"
    lens = next(s for s in rig.session.state_json()["steps"] if s["key"] == "lens")
    assert lens["status"] == "ok" and lens["detail"] == "15 views, error 0.42 px"
    rig.seq.camera = None
    assert rig.seq.current_camera().source == "charuco"


def test_process_brackets(rig, tmp_path):
    paths = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    analysis, advice = asyncio.run(rig.seq.process_brackets(paths, [0.01, 0.04], "fanfa-test"))
    assert analysis.cct_k == 5600 and advice.params["side"] == "left"
    assert rig.state["hdr_path"].parent == tmp_path / "lighting"
    assert any(m["type"] == "instruction" and "ring light" in m["text"] for m in rig.msgs)
    with pytest.raises(CalibrationError):
        asyncio.run(rig.seq.process_brackets(paths[:1], [0.01]))


def test_instructions_follow_session_locale(rig):
    rig.session.set_locale("fr")
    asyncio.run(rig.seq.empty_calibration())
    texts = [m["text"] for m in rig.msgs if m["type"] == "instruction"]
    assert any(t.startswith("Recule la chaise de 8 cm") for t in texts)
    assert any(t.startswith("Mire 1/9") for t in texts)


def test_console_notifier_translates():
    out = []
    n = ConsoleNotifier(out.append, "fr")
    n({"type": "instruction", "instruction": Instruction(text="You can start recording.", level="action")})
    n({"type": "step", "key": "lens", "status": "ok", "detail": "{n} views, error {rms} px",
       "params": {"n": 3, "rms": "0.5"}})
    assert out == ["> Tu peux lancer l'enregistrement.", "[lens] ok (3 vues, erreur 0.5 px)"]


def test_expected_camera_view_matches_homography():
    cam = CameraModel(width=60, height=100, K=[[100, 0, 29.5], [0, 100, 49.5], [0, 0, 1]])
    H = np.array([[SX, 0, 0], [0, SY, 30], [0, 0, 1]], dtype=np.float64)
    tv = np.zeros((TV[1], TV[0], 3), np.uint8)
    tv[:, : TV[0] // 2] = 200
    view = seq_mod.expected_camera_view(tv, cam, H)
    assert view.shape == (100, 60, 3)
    assert view[50, 10, 0] == 200 and view[50, 50, 0] == 0   # left half bright, right half dark
    assert view[5, 10, 0] == 0                               # above the TV: outside


def test_undistorted_to_raw_round_trip():
    cam = CameraModel(width=60, height=100, K=[[100, 0, 29.5], [0, 100, 49.5], [0, 0, 1]], dist=[0.1, 0, 0, 0, 0])
    pts = np.array([[10.0, 20.0], [50.0, 90.0]])
    raw = seq_mod.undistorted_to_raw(pts, cam)
    back = cv2.undistortPoints(raw.reshape(-1, 1, 2), cam.K_np(), cam.dist_np(), P=cam.K_np()).reshape(-1, 2)
    np.testing.assert_allclose(back, pts, atol=1e-3)


def test_abort_releases_waits(rig):
    async def run():
        await rig.seq.empty_calibration()
        rig.seq.on_stage = lambda stage: None   # the probe stays in place
        rig.seq.params["probe_removal_timeout_s"] = 60.0
        task = asyncio.create_task(rig.seq.seating_and_recalibration())
        await asyncio.sleep(0.2)
        t0 = time.monotonic()
        rig.seq.abort()
        with pytest.raises(CalibrationError):
            await task
        return time.monotonic() - t0

    assert asyncio.run(run()) < 5.0


def test_calibration_of_other_mode_is_ignored(rig, cfg):
    asyncio.run(rig.seq.empty_calibration())
    real = CalibrationSequence(cfg, rig.distributor, FakeDisplay(rig.studio), FakeEngine(), Storage(cfg), mode="real")
    assert real.current_calibration() is None
    sim = CalibrationSequence(cfg, rig.distributor, FakeDisplay(rig.studio), FakeEngine(), Storage(cfg),
                              mode="simulation")
    assert sim.current_calibration() is not None and "lut" in sim.arrays


def test_simulation_uses_short_waits(cfg):
    seq = CalibrationSequence(cfg, None, None, None, Storage(cfg), mode="simulation")
    assert seq.param("seating_timeout_s") == seq_mod.SIMULATION_PARAMS["seating_timeout_s"]
    real = CalibrationSequence(cfg, None, None, None, Storage(cfg), mode="real")
    assert real.param("seating_timeout_s") == seq_mod.DEFAULT_PARAMS["seating_timeout_s"]


def test_stream_loss_while_shooting_is_reported(rig):
    """Before: when no frame came, the shooting loop silently `continue`d, the light stayed green."""
    rig.cfg.capture.stream_timeout_s = 0.2

    async def run():
        await rig.seq.empty_calibration()
        await rig.seq.prepare_backdrop("fanfa-test")
        rig.distributor.capture()
        await rig.seq.shoot()
        await asyncio.sleep(0.2)
        rig.studio.stream_down = True
        await asyncio.sleep(0.8)
        lost = [m for m in rig.msgs if m["type"] == "alert" and m["code"] == "stream_lost"]
        light_when_lost = rig.session.light
        rig.studio.stream_down = False
        await asyncio.sleep(0.3)
        await rig.seq.stop()
        return lost, light_when_lost

    lost, light = asyncio.run(run())
    assert lost and light == "red"
    assert rig.session.state == "alert" or any(m.get("text", "").startswith("Camera stream back")
                                               for m in rig.msgs if m["type"] == "instruction")
    assert any(m.get("text", "").startswith("Camera stream back") for m in rig.msgs if m["type"] == "instruction")


def test_recorder_failure_is_not_announced_as_saved(rig):
    """Before: an IOError at close was only logged and "Video saved" was still sent."""
    rig.state["recorder_close_fails"] = True

    async def run():
        await rig.seq.empty_calibration()
        await rig.seq.prepare_backdrop("fanfa-test")
        rig.distributor.capture()
        await rig.seq.shoot()
        await asyncio.sleep(0.2)
        return await rig.seq.stop()

    asyncio.run(run())
    texts = [m.get("text", "") for m in rig.msgs]
    assert not any(t.startswith("Video saved") for t in texts)
    assert any(m["type"] == "alert" and m["code"] == "recording" and "no space left" in m["text"] for m in rig.msgs)
    assert rig.session.light == "red"


def test_recorder_notices_reach_the_presenter(rig):
    from studio.contracts import Instruction as Ins

    async def run():
        await rig.seq.empty_calibration()
        await rig.seq.prepare_backdrop("fanfa-test")
        rig.distributor.capture()
        orig = rig.seq.distributor.subscribe   # noqa: F841
        await rig.seq.shoot()
        rig.state["recorder"].notices = [Ins(text="Audio recording unavailable: {reason}", level="alert",
                                             params={"reason": "no input device"})]
        await asyncio.sleep(0.2)
        await rig.seq.stop()

    asyncio.run(run())
    texts = [m.get("text", "") for m in rig.msgs if m["type"] == "instruction"]
    assert any("no input device" in t for t in texts)
    assert any(t.startswith("This take is recorded without sound") for t in texts)


def test_wrong_frame_size_stops_with_a_clear_instruction(rig):
    """Before: a landscape stream failed later with "valid_mask must have the size of the image"."""
    rig.studio.frame_size = (CAM[1], CAM[0])          # landscape
    rig.distributor.capture()
    with pytest.raises(CalibrationError) as e:
        asyncio.run(rig.seq.empty_calibration())
    assert e.value.text == seq_mod.TEXT_WRONG_FRAME_SIZE and e.value.params["w"] == CAM[1]
    assert rig.studio.ids == []                         # refused before showing any pattern
    alerts = [m for m in rig.msgs if m["type"] == "alert"]
    assert "stream_rotation_deg" in alerts[-1]["text"]


def test_presenter_messages_have_no_raw_technical_text(rig):
    rig.state["pattern_timeout"] = 3
    rig.session.set_locale("fr")
    with pytest.raises(CalibrationError):
        asyncio.run(rig.seq.empty_calibration())
    alert = [m for m in rig.msgs if m["type"] == "alert"][-1]["text"]
    assert "gris uniforme 18 %" in alert and "flat" not in alert and "Pattern" not in alert
    progress = [m["text"] for m in rig.msgs if m["type"] == "instruction" and m["text"].startswith("Mire")]
    assert progress and not any("flat_" in t or "moire h" in t for t in progress)
