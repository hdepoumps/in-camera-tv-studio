"""Pattern sequences: empty-set calibration, short recalibration with the presenter, PNG export (ARCHITECTURE.md §4)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional

from studio.contracts import Config, Pattern
from studio.image_io import write_image
from studio.patterns.codes import dictionary_size
from studio.patterns.generators import (Polygons, black, capture_duration_s, charuco_pattern, flash, flat,
                                        geometry_pattern, gray_ramp, moire_pattern, patch_pages)

# Values fixed by the project brief, without a key in config/studio.yaml (see contract gaps).
UNIFORMITY_LEVELS = (0.18, 0.50)     # uniformity grey flats, encoded sRGB
FLICKER_LEVEL = 0.50                 # flat filmed to detect backlight (PWM) bands
FLICKER_DURATION_S = 3.0             # "a few seconds"
RECALIBRATION_STEPS = ("moire", "flat", "top_band", "black")


def flicker_pattern(cfg: Config, id: int) -> Pattern:
    """50 % flat shown `FLICKER_DURATION_S` seconds (kind "flicker"); meta["n_frames"] = frames to keep."""
    p = flat(cfg, FLICKER_LEVEL, id, name="flicker", kind="flicker", duration_s=FLICKER_DURATION_S)
    p.meta["n_frames"] = int(math.ceil(FLICKER_DURATION_S * cfg.hardware.camera.fps))
    return p


def _check_ids(cfg: Config, patterns: list[Pattern]) -> None:
    n = dictionary_size(cfg.patterns.codes.dictionary)
    too_high = [p.id for p in patterns if p.id >= n]
    if too_high:
        raise ValueError(f"Too many patterns for the code dictionary {cfg.patterns.codes.dictionary}: "
                         f"ids {too_high} >= {n}")


def empty_calibration_sequence(cfg: Config, exclusion_tv_px: Polygons = None,
                               visible_tv_px: Polygons = None) -> list[Pattern]:
    """Full calibration sequence, with the presenter out of frame.

    Order: flash(0), geometry, flat 18 %, flat 50 %, flicker, moire h, moire v, patch pages, grey ramp, black,
    flash(0). Unique ids from 1 (except the flash). `exclusion_tv_px`: polygon(s) in TV pixels hidden by the probe
    where no patch is placed; `visible_tv_px`: polygon(s) of the panel area seen by the camera (known once the
    geometry pattern gave the pose): every patch goes inside, so all of them are measured. The closing flash shares
    the (read-only) image of the opening one.
    """
    patterns: list[Pattern] = []
    next_id = 1

    def take() -> int:
        nonlocal next_id
        next_id += 1
        return next_id - 1

    opening = flash(cfg)
    patterns.append(opening)
    patterns.append(geometry_pattern(cfg, take()))
    for level in UNIFORMITY_LEVELS:
        patterns.append(flat(cfg, level, take()))
    patterns.append(flicker_pattern(cfg, take()))
    patterns.append(moire_pattern(cfg, take(), orientation="h"))
    patterns.append(moire_pattern(cfg, take(), orientation="v"))
    pages = patch_pages(cfg, next_id, exclusion_tv_px=exclusion_tv_px, visible_tv_px=visible_tv_px)
    next_id += len(pages)
    patterns.extend(pages)
    patterns.append(gray_ramp(cfg, take(), exclusion_tv_px=exclusion_tv_px, visible_tv_px=visible_tv_px))
    patterns.append(black(cfg, take()))
    opening.image.setflags(write=False)
    patterns.append(Pattern(id=opening.id, name=opening.name, kind=opening.kind, image=opening.image,
                            duration_s=opening.duration_s, meta=dict(opening.meta)))
    _check_ids(cfg, patterns)
    return patterns


def _split_zones(zones: Any) -> tuple[tuple[str, ...], Polygons]:
    """`zones` is either an iterable of step names (subset of RECALIBRATION_STEPS) or exclusion polygon(s)."""
    if zones is None:
        return RECALIBRATION_STEPS, None
    if isinstance(zones, str):
        return (zones,), None
    items = list(zones)
    if items and all(isinstance(z, str) for z in items):
        return tuple(items), None
    return RECALIBRATION_STEPS, zones


def recalibration_sequence(cfg: Config, zones: Optional[Iterable[Any]] = None, *, exclusion_tv_px: Polygons = None,
                           first_id: int = 1, visible_tv_px: Polygons = None) -> list[Pattern]:
    """Short recalibration with the presenter seated: moire (h and v), 50 % flat, top-band patches only, black.

    `zones`: None (every step), an iterable of step names among `RECALIBRATION_STEPS` to keep, or exclusion
    polygon(s) in TV pixels (for instance the presenter's silhouette) that the patches avoid.
    `exclusion_tv_px` gives the polygons explicitly; `visible_tv_px`: polygon(s) of the panel area seen by the
    camera (patches only inside). Ids start at `first_id`.
    """
    steps, polygons = _split_zones(zones)
    if exclusion_tv_px is not None:
        polygons = exclusion_tv_px
    unknown = [s for s in steps if s not in RECALIBRATION_STEPS]
    if unknown:
        raise ValueError(f"Unknown recalibration steps: {unknown} (expected {RECALIBRATION_STEPS})")
    patterns: list[Pattern] = []
    next_id = int(first_id)
    for step in RECALIBRATION_STEPS:
        if step not in steps:
            continue
        if step == "moire":
            patterns.append(moire_pattern(cfg, next_id, orientation="h"))
            patterns.append(moire_pattern(cfg, next_id + 1, orientation="v"))
            next_id += 2
        elif step == "flat":
            patterns.append(flat(cfg, UNIFORMITY_LEVELS[1], next_id))
            next_id += 1
        elif step == "top_band":
            pages = patch_pages(cfg, next_id, exclusion_tv_px=polygons, top_band_only=True,
                                visible_tv_px=visible_tv_px)
            patterns.extend(pages)
            next_id += len(pages)
        elif step == "black":
            patterns.append(black(cfg, next_id))
            next_id += 1
    _check_ids(cfg, patterns)
    return patterns


def _jsonable(x: Any) -> Any:
    if hasattr(x, "model_dump"):
        return x.model_dump()
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def describe_pattern(p: Pattern) -> dict[str, Any]:
    """JSON description of a pattern (without its image)."""
    return {"id": p.id, "name": p.name, "kind": p.kind, "duration_s": p.duration_s, "meta": _jsonable(p.meta)}


def export_patterns(cfg: Config, folder: str | Path, exclusion_tv_px: Polygons = None) -> list[Path]:
    """Write the calibration sequence, the ChArUco board and the recalibration as PNG, plus `index.json`.

    For manual tests on the TV. Returns the paths of the PNG files written.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    index: list[dict[str, Any]] = []

    def write(prefix: str, patterns: list[Pattern]) -> None:
        for k, p in enumerate(patterns):
            path = folder / f"{prefix}_{k:02d}_{p.name}.png"
            write_image(path, p.image)
            paths.append(path)
            index.append({"file": path.name, **describe_pattern(p)})

    write("calibration", empty_calibration_sequence(cfg, exclusion_tv_px))
    write("lens", [charuco_pattern(cfg)])
    write("recalibration", recalibration_sequence(cfg))
    (folder / "index.json").write_text(json.dumps({"capture_duration_s": capture_duration_s(cfg), "patterns": index},
                                                  indent=1), encoding="utf-8")
    return paths
