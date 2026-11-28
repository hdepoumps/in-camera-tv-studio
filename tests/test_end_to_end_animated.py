"""Animated end-to-end test: the virtual studio plays a seamless loop and the real chain keeps the seam invisible.

Simulator (`studio.simulation.VirtualStudio`: display latency of 3 frames, TV page clock offset by 8642 s and running
50 ppm fast) + `SimulatedSource` + `studio.orchestrator.tv.SimulatedLoopDisplay` (the simulator plays the decoded
`tv_loop.mp4` and sends the `tv.ping` / `tv.loop_frame` messages of the TV page), driven by the real
`CalibrationSequence`:

1. lens calibration and full empty calibration (as `tests/test_end_to_end.py`), display-to-capture latency measured;
2. static backdrop `tests/scenes/e2e-planar` (planar engine), then the same scene as a ONE-FRAME loop
   (`e2e-planar-loop`) through the loop path: same plate, same composite;
3. animated backdrop `tests/scenes/e2e-animated`, an 8-frame loop (pennants moving high in the extension, a banner
   moving low on the filmed panel, the seam band static) rendered WITHOUT Blender: a stand-in of `BlenderEngine`
   renders every frame of the scene animated in Python into the extended window with the pure-Python window reference
   (`studio.render.window.render_planar_window`); then the real `loops.post_window_sequence` (parallel processes, TV
   loop video), the loop clock fed by the simulated page messages, the plate index selector and the compositor;
4. several loop passes are composited (the loop starts a third of a frame after a camera frame: the prediction alone
   is off by one frame half of the time, the refinement must fix it). Per loop index (the wrap included): composite
   against `VirtualStudio.expected_camera_view` of the TRUE camera view of that loop frame, in 40 px bands below and
   above the seam and in the moving areas.

The chain runs once (module fixture, several minutes); each requirement is a separate test.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":   # run by hand from the project root: python tests/test_end_to_end_animated.py
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncio
import copy
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from studio.color.delta_e import delta_e_2000, srgb_to_lab
from studio.config import load_config
from studio.contracts import SequenceResult
from studio.image_io import write_image
from studio.orchestrator.app import simulation_stage
from studio.orchestrator.distribution import Distributor
from studio.orchestrator.sequence import CalibrationSequence
from studio.orchestrator.storage import Storage
from studio.orchestrator.tv import SimulatedLoopDisplay
from studio.render.engines import PlanarEngine
from studio.render.planar import render_planar_scene
from studio.simulation import SimulatedSource, VirtualStudio

from test_end_to_end import BAND_GAP_PX, BAND_PX, _band_pixels, _lens_calibration, _seam_rows

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on PATH (TV loop video)")

SCENES = Path(__file__).resolve().parent / "scenes"
STATIC = "e2e-planar"
LOOP1 = "e2e-planar-loop"
ANIMATED = "e2e-animated"
LATENCY_FRAMES = 3
PAGE_CLOCK_RATE = 1.00005        # the TV page clock runs 50 ppm fast
START_PHASE_FRAMES = 0.37        # the loop starts 0.37 frame after a camera frame
LOOP_PASSES = 6                  # composites per loop index (noise and grain average out)
WARMUP_FRAMES = 30               # frames composited before the measurement (the selector settles)
STATIC_FRAMES = 8
POST_WORKERS = 4
DELTA_E_MAX = 2.0
COLOUR_STEP_MAX = 2.0            # this test's requirement; the static test asserts 0.6
MOVING_THRESHOLD = 0.03          # a pixel "moves" when two loop frames differ by more than this (encoded, 0..1)
MOVING_DELTA_E_MAX = 3.0         # moving areas are mostly sharp pennant / banner edges (measured 1.95-2.01 above,
                                 # 0.75-0.82 below, against about 6 with the next loop frame)


def animate_scene(scene: dict, k: int, n: int) -> dict:
    """Loop frame k of n (periodic: frame n = frame 0). Pennants sway high above the panel, the banner slides low
    on the panel; nothing moves near the seam."""
    s = copy.deepcopy(scene)
    ph = 2.0 * math.pi * k / n
    for o in s["objects"]:
        if o["id"].startswith("pennant-"):
            i = int(o["id"].split("-")[1])
            o["position"][0] += 0.035 * math.sin(ph + 0.9 * i)
            o["position"][1] += 0.025 * math.cos(ph + 0.9 * i)
        elif o["id"] == "banner":   # a circle: every loop frame looks different on the filmed panel
            o["position"][0] += 0.07 * math.sin(ph)
            o["position"][1] += 0.04 * math.cos(ph)
    return s


class PlanarBlender:
    """Stands in for `studio.render.blender.BlenderEngine` (same call and output files): every loop frame of the
    scene, animated by `animate_scene`, rendered into the extended window by the pure-Python window reference.
    Positions are stored as .npy (this OpenCV build writes no OpenEXR)."""

    def __init__(self, cfg, scenes: Path, out: Path):
        self.cfg, self.scenes, self.out = cfg, scenes, out
        self.on_progress = None
        self.calls: list[dict] = []

    def available(self) -> bool:
        return True

    def render_window_sequence(self, scene_id, camera, pose, frames=None, preset="draft", relight=None,
                               out_folder=None, *, margin_px=None, scale=None, timeout_s=None) -> SequenceResult:
        from studio.render.window import render_planar_window, window_geometry
        t0 = time.monotonic()
        scene = json.loads((self.scenes / scene_id / "scene.json").read_text(encoding="utf-8"))
        n = int(scene["blender"]["loop_frames"])
        geom = window_geometry(camera, pose, self.cfg, margin_px=int(margin_px or 0))
        folder = self.out / f"{scene_id}-{len(self.calls)}"
        folder.mkdir(parents=True, exist_ok=True)

        def one(k: int) -> tuple[str, str]:
            s = animate_scene(scene, k, n) if n > 1 else scene
            rgb, pos = render_planar_window(s, pose, geom, self.cfg, folder=self.scenes / scene_id)
            c, p = folder / f"frame_{k:05d}.png", folder / f"frame_{k:05d}_position.npy"
            write_image(c, np.clip(np.rint(rgb * 65535), 0, 65535).astype(np.uint16))
            np.save(p, pos.astype(np.float32))
            if self.on_progress is not None:
                self.on_progress(k + 1, n)
            return str(c), str(p)

        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = list(pool.map(one, range(n)))
        self.calls.append({"scene": scene_id, "frames": n, "seconds": time.monotonic() - t0, "window": geom})
        return SequenceResult(scene_id=scene_id, folder=str(folder), window=geom, frames=n,
                              fps=float(scene["blender"]["fps"]), color_paths=[c for c, _ in paths],
                              position_paths=[p for _, p in paths], pose=pose, relight=relight, preset=preset,
                              render_seconds=time.monotonic() - t0)


def _bands(cfg, studio, composite: np.ndarray, expected: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """40 px bands just below and just above the TRUE seam, outside the feather (as tests/test_end_to_end.py)."""
    width = studio.truth.width
    true_pts, _ = studio.true_seam()
    seam = _seam_rows(true_pts, width)
    boundary = seam + cfg.compositing.seam_inset_px
    half = cfg.compositing.seam_feather_px / 2
    starts = {"below": boundary + half + BAND_GAP_PX, "above": boundary - half - BAND_GAP_PX - BAND_PX}
    return {name: (_band_pixels(composite, seam, s, BAND_PX), _band_pixels(expected, seam, s, BAND_PX))
            for name, s in starts.items()}


def band_metrics(cfg, studio, composite: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    out, bias = {}, {}
    for name, (comp, exp) in _bands(cfg, studio, composite, expected).items():
        out[name] = float(np.asarray(delta_e_2000(comp, exp), np.float64).mean())
        bias[name] = (np.asarray(srgb_to_lab(comp), np.float64).mean(0) - np.asarray(srgb_to_lab(exp), np.float64).mean(0))
    out["step"] = float(np.linalg.norm(bias["above"] - bias["below"]))
    return out


def _side_masks(cfg, studio) -> dict[str, np.ndarray]:
    """Camera pixels above the extension side of the feather and below the TV side of it."""
    h, w = studio.truth.height, studio.truth.width
    true_pts, _ = studio.true_seam()
    seam = _seam_rows(true_pts, w) + cfg.compositing.seam_inset_px
    half = cfg.compositing.seam_feather_px / 2 + BAND_GAP_PX
    rows = np.arange(h)[:, None]
    return {"above": rows < (seam - half)[None, :], "below": rows > (seam + half)[None, :]}


def _expected_views(cfg, studio, scene: dict, n: int) -> list[np.ndarray]:
    out = []
    for i in range(n):
        s = animate_scene(scene, i, n) if n > 1 else scene
        rgb, depth = render_planar_scene(s, studio.true_camera(), studio.true_pose(), "camera", cfg,
                                         folder=SCENES / scene["id"])
        out.append(studio.expected_camera_view(rgb, depth, noise=False).astype(np.float32) / 255.0)
    return out


def _static_composite(studio, compositor) -> np.ndarray:
    for _ in range(int(studio.truth.latency_frames) + 1):
        studio.capture()
    return np.mean([compositor.compose(studio.capture()).astype(np.float64) for _ in range(STATIC_FRAMES)],
                   axis=0) / 255.0


def run_chain(tmp: Path) -> dict:
    cfg = load_config(use_local=False, overrides={
        "ui": {"locale": "en"},
        "scenes": {"folder": str(SCENES)},
        "session": {"calibrations_folder": str(tmp / "calibrations"), "lighting_folder": str(tmp / "lighting")},
        "recording": {"folder": str(tmp / "recordings")},
        "animation": {"backdrops_folder": str(tmp / "backdrops")},
    })
    fps = float(cfg.hardware.camera.fps)
    studio = VirtualStudio(cfg, seed=1)
    studio.latency_frames = LATENCY_FRAMES
    studio.truth.page_clock_rate = PAGE_CLOCK_RATE
    lens, _ = _lens_calibration(studio, cfg)
    storage = Storage(cfg)
    storage.save_camera(lens, "simulation")

    events: list[dict] = []
    display = SimulatedLoopDisplay(studio, cfg, start_offset_s=START_PHASE_FRAMES / fps)
    blender = PlanarBlender(cfg, SCENES, tmp / "renders")
    distributor = Distributor(SimulatedSource(studio), cfg, step_mode=True)
    seq = CalibrationSequence(cfg, distributor, display, PlanarEngine(cfg), storage, events.append,
                              mode="simulation", on_stage=lambda stage: simulation_stage(studio, stage),
                              blender_engine=blender, params={"post_workers": POST_WORKERS})
    out: dict = {"cfg": cfg, "studio": studio, "events": events, "seq": seq, "blender": blender}
    distributor.start()
    try:
        calib = asyncio.run(seq.empty_calibration())
        out["calib"] = calib
        out["latency_s"] = seq.display_latency()

        # 1. static backdrop (planar engine), probe in place during its seam check as in tests/test_end_to_end.py
        comp = asyncio.run(seq.prepare_backdrop(STATIC))
        studio.probe_present = False
        static_scene = json.loads((SCENES / STATIC / "scene.json").read_text(encoding="utf-8"))
        expected_static = _expected_views(cfg, studio, static_scene, 1)[0]
        out["static"] = {"composite": _static_composite(studio, comp), "plate": seq.plate.rgb.copy(),
                         "mask": np.asarray(seq.plate.mask).copy(), "tv": np.asarray(seq.backdrop_image).copy()}
        out["expected_static"] = expected_static

        # 2. the same scene as a one-frame loop (Blender path, post-processing, TV video)
        t0 = time.monotonic()
        comp = asyncio.run(seq.prepare_backdrop(LOOP1))
        out["loop1"] = {"composite": _static_composite(studio, comp), "plate": seq.plate.rgb.copy(),
                        "tv": np.asarray(seq.backdrop_image).copy(), "seconds": time.monotonic() - t0,
                        "animated": bool(getattr(comp, "animated", False))}

        # 3. animated loop
        t0 = time.monotonic()
        comp = asyncio.run(seq.prepare_backdrop(ANIMATED))
        out["prepare_s"] = time.monotonic() - t0
        n = int(seq.backdrop.frames)
        anim_scene = json.loads((SCENES / ANIMATED / "scene.json").read_text(encoding="utf-8"))
        expected = _expected_views(cfg, studio, anim_scene, n)
        sums = [np.zeros_like(expected[0], dtype=np.float64) for _ in range(n)]
        counts = [0] * n
        records = []
        compose_s = []
        for k in range(WARMUP_FRAMES + LOOP_PASSES * n):
            f = studio.capture()
            t1 = time.perf_counter()
            img = comp.compose(f)
            compose_s.append(time.perf_counter() - t1)
            true = studio.last_loop_index
            chosen = int(comp.last_plate_index)
            if k >= WARMUP_FRAMES:
                records.append((true, chosen))
                sums[true] += img
                counts[true] += 1
        out["records"] = records
        out["composites"] = [s / max(1, c) / 255.0 for s, c in zip(sums, counts)]
        out["counts"] = counts
        out["expected"] = expected
        out["compose_ms"] = 1000.0 * float(np.median(compose_s))
        out["meta"] = dict(seq.backdrop.meta)
        out["frames"] = int(seq.backdrop.frames)
        out["seam_motion"], out["closure"] = seq.backdrop.seam_motion, seq.backdrop.closure
        out["still"] = bool(seq.selector.still)
    finally:
        distributor.stop()
        seq._release_backdrop()   # Windows: the plates memmap keeps the temporary folder locked
    return out


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    return run_chain(tmp_path_factory.mktemp("e2e-animated"))


def _circular(a: int, b: int, n: int) -> int:
    d = (a - b) % n
    return min(d, n - d)


def test_calibration_is_green_and_latency_measured(chain):
    calib = chain["calib"]
    failed = [(c.name, c.value, c.threshold) for c in calib.criteria if not c.ok]
    assert not failed, failed
    fps = float(chain["cfg"].hardware.camera.fps)
    # measured on the server (studio) clock: the display latency plus one frame of transport (the frame clock
    # map includes it too, so it cancels in the index prediction), half a frame removed
    assert chain["latency_s"] == pytest.approx((LATENCY_FRAMES + 0.5) / fps, abs=0.5 / fps)


def test_one_frame_loop_reproduces_the_static_backdrop(chain):
    cfg, studio = chain["cfg"], chain["studio"]
    s, l1 = chain["static"], chain["loop1"]
    m = s["mask"] > 0
    diff = np.abs(l1["plate"].astype(np.float64) - s["plate"].astype(np.float64))[m]
    assert diff.mean() < 1.0 / 255.0 and np.percentile(diff, 99) < 3.0 / 255.0, (diff.mean() * 255,
                                                                               np.percentile(diff, 99) * 255)
    tv = np.abs(l1["tv"].astype(np.int16) - s["tv"].astype(np.int16))
    assert tv.mean() < 0.5 and tv.max() <= 2, (tv.mean(), tv.max())
    a = band_metrics(cfg, studio, s["composite"], chain["expected_static"])
    b = band_metrics(cfg, studio, l1["composite"], chain["expected_static"])
    assert b["below"] < DELTA_E_MAX and b["above"] < DELTA_E_MAX and b["step"] < COLOUR_STEP_MAX, b
    # the one-frame loop goes through the TV video (H.264 4:2:0) instead of a PNG: same result within noise
    assert abs(b["below"] - a["below"]) < 0.3 and abs(b["above"] - a["above"]) < 0.3, (a, b)
    assert abs(b["step"] - a["step"]) < 0.3, (a, b)


def test_loop_is_played_and_closed(chain):
    assert chain["frames"] == 8 and not chain["still"]
    assert (chain["seam_motion"] or {}).get("ok", True), chain["seam_motion"]
    assert (chain["closure"] or {}).get("ok", True), chain["closure"]
    assert chain["counts"] == [LOOP_PASSES] * chain["frames"], chain["counts"]


def test_plate_index_within_one_frame_including_the_wrap(chain):
    n = chain["frames"]
    errs = [_circular(t, c, n) for t, c in chain["records"]]
    assert max(errs) <= 1, errs
    wraps = [_circular(t, c, n) for t, c in chain["records"] if t in (n - 1, 0)]
    assert wraps and max(wraps) <= 1
    exact = sum(e == 0 for e in errs) / len(errs)
    assert exact >= 0.9, exact


def test_composite_matches_reality_at_every_loop_phase(chain):
    cfg, studio = chain["cfg"], chain["studio"]
    for i, (comp, exp) in enumerate(zip(chain["composites"], chain["expected"])):
        m = band_metrics(cfg, studio, comp, exp)
        assert m["below"] < DELTA_E_MAX and m["above"] < DELTA_E_MAX, (i, m)
        assert m["step"] < COLOUR_STEP_MAX, (i, m)


def moving_area_metrics(chain) -> dict[str, list[float]]:
    """Mean ΔE in the moving areas on each side of the seam, with the right loop frame and with the next one
    (what a one-frame sync error would cost)."""
    cfg, studio = chain["cfg"], chain["studio"]
    expected = chain["expected"]
    n = len(expected)
    stack = np.stack(expected)
    moving = (stack.max(0) - stack.min(0)).max(-1) > MOVING_THRESHOLD
    out: dict[str, list[float]] = {}
    for side, mask in _side_masks(cfg, studio).items():
        sel = moving & mask
        right, wrong = [], []
        for i in range(n):
            comp = chain["composites"][i][sel]
            right.append(float(np.asarray(delta_e_2000(comp, expected[i][sel]), np.float64).mean()))
            wrong.append(float(np.asarray(delta_e_2000(comp, expected[(i + 1) % n][sel]), np.float64).mean()))
        out[side] = right
        out[side + "_next_frame"] = wrong
        out[side + "_pixels"] = [float(sel.sum())]
    return out


def test_moving_areas_follow_the_loop(chain):
    m = moving_area_metrics(chain)
    for side in ("above", "below"):
        assert m[side + "_pixels"][0] > 500, m[side + "_pixels"]
        assert max(m[side]) < MOVING_DELTA_E_MAX, (side, m[side])
        # the measurement is sensitive: one frame off is clearly worse
        assert np.mean(m[side + "_next_frame"]) > 2.0 * np.mean(m[side]), (side, m)


if __name__ == "__main__":   # measured errors, by hand: python tests/test_end_to_end_animated.py
    import tempfile
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        c = run_chain(Path(tmp))
        cfg, studio = c["cfg"], c["studio"]
        n = c["frames"]
        print("latency_s", c["latency_s"], "prepare_s", round(c["prepare_s"], 1), "compose_ms", round(c["compose_ms"], 2))
        print("blender stand-in", [(x["scene"], x["frames"], round(x["seconds"], 1)) for x in c["blender"].calls])
        print("timings", c["meta"].get("timings"))
        print("seam_motion", c["seam_motion"])
        print("closure", c["closure"])
        print("loop1 prepare_s", round(c["loop1"]["seconds"], 1), "animated", c["loop1"]["animated"])
        errs = [_circular(t, ch, n) for t, ch in c["records"]]
        print("index errors", np.bincount(errs), "exact", sum(e == 0 for e in errs) / len(errs))
        print("static", band_metrics(cfg, studio, c["static"]["composite"], c["expected_static"]))
        print("loop1", band_metrics(cfg, studio, c["loop1"]["composite"], c["expected_static"]))
        for i in range(n):
            print("phase", i, {k: round(v, 3) for k, v in band_metrics(cfg, studio, c["composites"][i],
                                                                        c["expected"][i]).items()})
        print("moving", {k: np.round(v, 3).tolist() for k, v in moving_area_metrics(c).items()})
