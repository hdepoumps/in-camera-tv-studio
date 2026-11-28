"""Ring light placement advice from the backdrop's key light.

Rule: the ring light goes on the SAME SIDE as the backdrop's key light (`scene["key_light"]`, unit direction in the
TV frame pointing TO the source). Everything is said "as seen from the camera": X > 0 = right of the frame.
Announced angle = |atan2(x, z)| (0 deg = on the presenter -> camera axis), rounded to `lighting.angle_step_deg`.
A backdrop light coming from behind the presenter (z < 0, backlight) cannot be reproduced: the ring light would light
the screen. It is then placed as far to the side as possible (90 deg).
A backdrop light from below face level is treated as face height (a ring light below the face is never advised).

Translation: every message is an English template (the translation key) with `{placeholders}` in `params`, translated
at display time by `studio.i18n.tr(text, locale, **params)`. The combined advice is the concatenation of whole
sentences; `advice_templates()` lists every text this module can produce (the French catalog
`locales/fr/lighting.json` must contain all of them, checked by the tests).
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Optional

import numpy as np

from studio.contracts import Config, Instruction, LightingAnalysis
from studio.lighting import lighting_settings

STEP = "lighting"

_SIDE = {
    "left": "on the left of the frame as seen from the camera (on your right when you face the lens)",
    "right": "on the right of the frame as seen from the camera (on your left when you face the lens)",
}
_HEIGHT = {
    "face": "at the height of your face",
    "above": "slightly above your head",
    "well_above": "well above your head, tilted down towards you",
}

PLACEMENT_SIDE = {(s, h): f"Place the ring light {_SIDE[s]}, about {{angle}}° off axis, {_HEIGHT[h]}."
                  for s in _SIDE for h in _HEIGHT}
PLACEMENT_AXIS = {h: f"Place the ring light in line with the camera, just beside the lens, {_HEIGHT[h]}."
                  for h in _HEIGHT}
PLACEMENT_BACKLIT = {(s, h): ("The backdrop light comes from behind you: place the ring light "
                              f"{_SIDE[s]}, as far to the side as possible (about {{angle}}° off axis), {_HEIGHT[h]}.")
                     for s in _SIDE for h in _HEIGHT}
PLACEMENT_UNKNOWN = ("The backdrop does not say where its light comes from: place the ring light to one side, "
                     "about {angle}° off the camera axis, slightly above your head.")

WHITE_BALANCE = {
    "cooler": ("The room light ({room_k} K) is cooler (bluer) than the backdrop light ({backdrop_k} K), "
               "{diff_k} K apart: adjust the white balance. Bring the ring light closer to {backdrop_k} K if it is "
               "adjustable, block the daylight (curtains), then capture the lighting again."),
    "warmer": ("The room light ({room_k} K) is warmer (more orange) than the backdrop light ({backdrop_k} K), "
               "{diff_k} K apart: adjust the white balance. Bring the ring light closer to {backdrop_k} K if it is "
               "adjustable, block the daylight (curtains), then capture the lighting again."),
}
SCREEN_REMINDER = "Aim it at yourself, never at the screen (otherwise the blacks turn grey and the seam shows)."


def placement_templates() -> list[str]:
    return [*PLACEMENT_SIDE.values(), *PLACEMENT_AXIS.values(), *PLACEMENT_BACKLIT.values(), PLACEMENT_UNKNOWN]


def advice_templates() -> list[str]:
    """Every text `ring_light_advice` / `ring_light_instructions` can produce (translation keys)."""
    singles = [*placement_templates(), *WHITE_BALANCE.values(), SCREEN_REMINDER]
    combined = [" ".join(p for p in (pl, wb, SCREEN_REMINDER) if p)
                for pl, wb in itertools.product(placement_templates(), [None, *WHITE_BALANCE.values()])]
    return list(dict.fromkeys([*singles, *combined]))


def _round(x: float, step: float) -> float:
    return float(round(x / step) * step) if step > 0 else float(x)


def ring_light_placement(direction: list[float] | np.ndarray, cfg: Optional[Config] = None) -> dict[str, Any]:
    """Advised placement: side ("left" / "right" of the frame as seen from the camera, or "axis"), angle, height."""
    p = lighting_settings(cfg)
    d = np.asarray(direction, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(d))
    if not math.isfinite(n) or n < 1e-9:
        raise ValueError("The backdrop light direction is null")
    x, y, z = d / n
    signed = math.degrees(math.atan2(x, z))          # -180..180, positive towards +X (right of the frame)
    angle = abs(signed)
    backlit = bool(z < 0)
    announced = _round(min(angle, 90.0), p.angle_step_deg)
    side = "axis" if angle <= p.on_axis_tolerance_deg else ("left" if x < 0 else "right")
    elevation = math.degrees(math.asin(float(np.clip(y, -1.0, 1.0))))
    if elevation > p.high_elevation_deg:
        height = "well_above"
    elif elevation > p.level_elevation_deg:
        height = "above"
    else:
        height = "face"
    return {"side": side, "angle_deg": announced, "signed_angle_deg": float(signed), "elevation_deg": float(elevation),
            "height": height, "backlit": backlit}


def _placement_instruction(backdrop_light: Optional[dict[str, Any]], cfg: Optional[Config]) -> Instruction:
    p = lighting_settings(cfg)
    direction = (backdrop_light or {}).get("direction")
    if direction is None or not np.all(np.isfinite(np.asarray(direction, dtype=np.float64))) \
            or float(np.linalg.norm(np.asarray(direction, dtype=np.float64))) < 1e-9:
        return Instruction(text=PLACEMENT_UNKNOWN, params={"angle": int(round(p.default_angle_deg))},
                           level="action", step=STEP)
    pl = ring_light_placement(direction, cfg)
    params = {"angle": int(round(pl["angle_deg"]))}
    if pl["side"] == "axis":
        text = PLACEMENT_AXIS[pl["height"]]
        params = {}
    elif pl["backlit"]:
        text = PLACEMENT_BACKLIT[(pl["side"], pl["height"])]
    else:
        text = PLACEMENT_SIDE[(pl["side"], pl["height"])]
    return Instruction(text=text, params=params, level="action", step=STEP)


def _white_balance_instruction(analysis: Optional[LightingAnalysis], backdrop_light: Optional[dict[str, Any]],
                               cfg: Optional[Config]) -> Optional[Instruction]:
    p = lighting_settings(cfg)
    backdrop_k = (backdrop_light or {}).get("color_temperature_k")
    if analysis is None or backdrop_k is None:
        return None
    room_k = float(analysis.cct_k)
    backdrop_k = float(backdrop_k)
    if not (math.isfinite(room_k) and math.isfinite(backdrop_k)):
        return None
    diff = room_k - backdrop_k
    if abs(diff) <= p.max_temperature_difference_k:
        return None
    text = WHITE_BALANCE["cooler" if diff > 0 else "warmer"]   # higher CCT = cooler (bluer)
    return Instruction(text=text, level="action", step=STEP,
                       params={"room_k": int(round(room_k)), "backdrop_k": int(round(backdrop_k)),
                               "diff_k": int(round(abs(diff)))})


def ring_light_instructions(analysis: Optional[LightingAnalysis], backdrop_light: Optional[dict[str, Any]],
                            cfg: Optional[Config] = None) -> list[Instruction]:
    """The advice as separate sentences: placement, white balance (if needed), screen reminder."""
    out = [_placement_instruction(backdrop_light, cfg)]
    wb = _white_balance_instruction(analysis, backdrop_light, cfg)
    if wb is not None:
        out.append(wb)
    out.append(Instruction(text=SCREEN_REMINDER, level="info", step=STEP))
    return out


def ring_light_advice(analysis: Optional[LightingAnalysis], backdrop_light: Optional[dict[str, Any]],
                      cfg: Optional[Config] = None) -> Instruction:
    """Single ring light instruction: placement (+ white balance if room and backdrop differ by more than the
    threshold) + "never light the screen" reminder.

    `backdrop_light` is the scene's `key_light`: {"direction": [x, y, z] (TV frame, towards the source),
    "color_temperature_k": float}. `analysis` is the room HDRI analysis (None if not captured yet).
    """
    parts = ring_light_instructions(analysis, backdrop_light, cfg)
    params: dict[str, Any] = {}
    for i in parts:
        params.update(i.params)
    return Instruction(text=" ".join(i.text for i in parts), params=params, level="action", step=STEP)
