"""Live compositor: output = frame·(1 − m) + clip(plate + grain)·m (ARCHITECTURE.md §3, §12).

Static plate (`Plate`): the plate and the mask are fixed (computed once per calibration). To keep up with the frame
rate:
- work is restricted to the rows where m > 0;
- rows where m = 1 everywhere are copied from a precomputed uint8 version of clip(plate + grain)
  (identical to the float formula, which reduces to the plate there);
- only "mixed" rows (seam feather) are blended in float32;
- grain is precomputed for a pool of frames, cycled frame after frame.

Animated plate (a `studio.render.loops.PreparedBackdrop`, or any object with `plates` (N, rows, W, 3) uint8, usually
a memmap, `row_offset`, `mask_rows` (rows, W), `height` and `width`): for each camera frame the plate index comes
from `index_selector(t, image)` (`studio.orchestrator.sync.PlateIndexSelector`; without one the index advances by
one per frame), then the same formula with the uint8 plate of that frame: full rows = saturated uint8 add of an
additive grain pool (split into its positive and negative parts, exact for clip(plate + grain)), mixed rows blended
in float32. A loop of one frame takes the same path (index 0).
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import cv2
import numpy as np

from studio.contracts import Config, Frame, NoiseModel, Plate

GRAIN_POOL_FRAMES = 16
IndexSelector = Callable[[Optional[float], Optional[np.ndarray]], int]


class Compositor:
    def __init__(self, plate: Plate | Any, cfg: Config, noise_model: Optional[NoiseModel] = None, seed: int = 0,
                 generate_grain_fn: Optional[Callable] = None, *, grain_frames: int = GRAIN_POOL_FRAMES,
                 index_selector: Optional[IndexSelector] = None, warm: bool = True):
        """`generate_grain_fn(shape, model, reference_image, seed) -> ndarray`: additive grain in encoded values;
        default `studio.color.noise.generate_grain` (imported only when grain is needed: a noise model is given
        and `cfg.compositing.grain_enabled`). `plate`: a `Plate` (static) or an animated plate source (see the
        module docstring), whose frame is chosen by `index_selector(t, image) -> index`; `warm`: read the plate
        memmap once so that the first frames do not wait for the disk."""
        self.cfg = cfg
        self.index = 0
        self.index_selector = index_selector
        self.last_plate_index = 0
        if not isinstance(plate, Plate) and hasattr(plate, "plates"):
            self._init_animated(plate, noise_model, seed, generate_grain_fn, grain_frames, warm)
            return
        self.animated = False
        self.frames = 1
        m = np.asarray(plate.mask)
        m = m.astype(np.float32) / 255.0 if m.dtype == np.uint8 else m.astype(np.float32)
        m = np.clip(m[..., 0] if m.ndim == 3 else m, 0, 1)
        rgb = np.asarray(plate.rgb, dtype=np.float32)
        if m.shape != rgb.shape[:2]:
            raise ValueError(f"Mask {m.shape} != plate {rgb.shape[:2]}")
        self.height, self.width = m.shape

        active = np.flatnonzero(m.max(axis=1) > 0)
        full = m.min(axis=1) >= 1.0
        self.full_rows = np.ascontiguousarray(active[full[active]])
        self.mixed_rows = np.ascontiguousarray(active[~full[active]])
        self._full_slices = _slices(self.full_rows)

        grain_on = noise_model is not None and cfg.compositing.grain_enabled and active.size > 0
        n = max(1, int(grain_frames)) if grain_on else 1
        if grain_on and generate_grain_fn is None:
            from studio.color.noise import generate_grain as generate_grain_fn  # lazy import

        ref = rgb[active]
        self._full_u8: list[np.ndarray] = []
        self._mixed_255: list[np.ndarray] = []
        pos_full = np.searchsorted(active, self.full_rows)
        pos_mixed = np.searchsorted(active, self.mixed_rows)
        for i in range(n):
            if grain_on:
                g = np.asarray(generate_grain_fn(ref.shape, noise_model, ref, int(seed) + i), dtype=np.float32)
                pg = np.clip(ref + g.reshape(ref.shape), 0, 1)
            else:
                pg = np.clip(ref, 0, 1)
            pg255 = pg * np.float32(255.0)
            self._full_u8.append(np.rint(pg255[pos_full]).astype(np.uint8))
            self._mixed_255.append(np.ascontiguousarray(pg255[pos_mixed]))
        self._m_mixed = np.ascontiguousarray(m[self.mixed_rows][..., None])
        self._one_minus_m = np.ascontiguousarray(1.0 - self._m_mixed)

    # ------------------------------------------------------------------ animated plates
    def _init_animated(self, source: Any, noise_model: Optional[NoiseModel], seed: int,
                       generate_grain_fn: Optional[Callable], grain_frames: int, warm: bool) -> None:
        self.animated = True
        self.source = source
        self.plates = source.plates
        n, rows, W = int(self.plates.shape[0]), int(self.plates.shape[1]), int(self.plates.shape[2])
        self.frames = n
        self.height, self.width = int(source.height), int(source.width)
        if W != self.width or self.plates.dtype != np.uint8:
            raise ValueError(f"Plates {self.plates.shape} {self.plates.dtype} do not match a {self.width} px wide "
                             "uint8 camera image")
        self.row_offset = int(source.row_offset)
        m = np.clip(np.asarray(source.mask_rows, dtype=np.float32), 0, 1)
        if m.shape != (rows, W):
            raise ValueError(f"Mask rows {m.shape} != plate rows {(rows, W)}")
        active = np.flatnonzero(m.max(axis=1) > 0)          # relative to row_offset
        full = m.min(axis=1) >= 1.0
        self._a_full = np.ascontiguousarray(active[full[active]])
        self._a_mixed = np.ascontiguousarray(active[~full[active]])
        self.full_rows = self._a_full + self.row_offset
        self.mixed_rows = self._a_mixed + self.row_offset
        self._a_full_slices = _slices(self._a_full)
        grain_on = noise_model is not None and self.cfg.compositing.grain_enabled and active.size > 0
        pool = max(1, int(grain_frames)) if grain_on else 1
        if grain_on and generate_grain_fn is None:
            from studio.color.noise import generate_grain as generate_grain_fn  # lazy import
        ref = np.asarray(self.plates[0], dtype=np.float32)[active] / np.float32(255.0)   # grain level of frame 0
        pos_full = np.searchsorted(active, self._a_full)
        pos_mixed = np.searchsorted(active, self._a_mixed)
        self._g_pos: list[np.ndarray] = []
        self._g_neg: list[np.ndarray] = []
        self._g_mixed: list[np.ndarray] = []
        for i in range(pool):
            if grain_on:
                g = np.asarray(generate_grain_fn(ref.shape, noise_model, ref, int(seed) + i), dtype=np.float32)
                g255 = g.reshape(ref.shape) * np.float32(255.0)
            else:
                g255 = np.zeros(ref.shape, np.float32)
            gi = np.clip(np.rint(g255[pos_full]), -255, 255).astype(np.int16)
            self._g_pos.append(np.ascontiguousarray(np.clip(gi, 0, 255).astype(np.uint8)))
            self._g_neg.append(np.ascontiguousarray(np.clip(-gi, 0, 255).astype(np.uint8)))
            self._g_mixed.append(np.ascontiguousarray(g255[pos_mixed]))
        self._full_u8 = self._g_pos             # the pool (its length is `grain_frames`)
        self._m_mixed = np.ascontiguousarray(m[self._a_mixed][..., None])
        self._one_minus_m = np.ascontiguousarray(1.0 - self._m_mixed)
        if warm and isinstance(self.plates, np.memmap):
            step = max(1, 4096 // max(1, W * 3))
            for i in range(n):
                int(self.plates[i, ::step, 0, 0].sum())   # about one byte per page: the file comes into the cache

    @property
    def grain_frames(self) -> int:
        """Size of the precomputed grain pool (1 without grain)."""
        return len(self._full_u8)

    def select_index(self, t: Optional[float], img: Optional[np.ndarray]) -> int:
        """Plate frame for a camera frame (0 for a static plate or a loop of one frame)."""
        if self.frames == 1:
            return 0
        if self.index_selector is not None:
            return int(self.index_selector(t, img)) % self.frames
        return (self.index - 1) % self.frames

    # ------------------------------------------------------------------ composition
    def compose(self, image_or_frame: np.ndarray | Frame, t: Optional[float] = None) -> np.ndarray:
        """Compose an RGB uint8 (H, W, 3) camera frame → new uint8 image. `t`: capture time (frame clock) when a
        bare image is given (an animated plate needs it to pick its frame; a `Frame` carries it)."""
        if isinstance(image_or_frame, Frame):
            img, t = image_or_frame.image, image_or_frame.t
        else:
            img = image_or_frame
        if img.shape[:2] != (self.height, self.width):
            raise ValueError(f"Frame {img.shape[1]}x{img.shape[0]} != plate {self.width}x{self.height}")
        if self.animated:
            return self._compose_animated(img, t)
        k = self.index % len(self._full_u8)
        self.index += 1
        out = np.array(img, dtype=np.uint8, copy=True)
        full = self._full_u8[k]
        start = 0
        for a, b in self._full_slices:
            out[a:b] = full[start:start + (b - a)]
            start += b - a
        if self.mixed_rows.size:
            t = img[self.mixed_rows].astype(np.float32)
            t *= self._one_minus_m
            t += self._mixed_255[k] * self._m_mixed
            t += 0.5
            out[self.mixed_rows] = t.astype(np.uint8)
        return out

    def _compose_animated(self, img: np.ndarray, t: Optional[float]) -> np.ndarray:
        k = self.index % len(self._g_pos)
        self.index += 1
        i = self.select_index(t, img)
        self.last_plate_index = i
        p = self.plates[i]
        out = np.array(img, dtype=np.uint8, copy=True)
        r0 = self.row_offset
        gp, gn = self._g_pos[k], self._g_neg[k]
        start = 0
        for a, b in self._a_full_slices:
            n = b - a
            block = np.ascontiguousarray(p[a:b])
            out[r0 + a:r0 + b] = cv2.subtract(cv2.add(block, gp[start:start + n]), gn[start:start + n])
            start += n
        if self._a_mixed.size:
            tt = img[self.mixed_rows].astype(np.float32)
            tt *= self._one_minus_m
            pm = p[self._a_mixed].astype(np.float32)
            pm += self._g_mixed[k]
            np.clip(pm, 0.0, 255.0, out=pm)
            pm *= self._m_mixed
            tt += pm
            tt += 0.5
            out[self.mixed_rows] = tt.astype(np.uint8)
        return out


def _slices(rows: np.ndarray) -> list[tuple[int, int]]:
    """Sorted rows → contiguous slices [a, b)."""
    if rows.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(rows) > 1)
    starts = np.concatenate([[rows[0]], rows[cuts + 1]])
    ends = np.concatenate([rows[cuts], [rows[-1]]]) + 1
    return [(int(a), int(b)) for a, b in zip(starts, ends)]
