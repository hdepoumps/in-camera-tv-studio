"""Procedural toolkit for realistic, living, relightable backdrops (runs INSIDE Blender).

Scene build scripts (`scenes/<id>/build.py`, run by Blender with `blender/` on `sys.path`) use it to recreate
`scene.blend` from code. See `blender/README.md` for the conventions; ARCHITECTURE.md §11-13 for the contracts.

Conventions
- Authored in metres directly in Blender axes: (x, y, z) = (X_tv, -Z_tv, Y_tv). The panel is the plane y = 0, the
  backdrop is at y > 0, the camera at y < 0, the floor at z = Y_floor = -(active_bottom_height + h / 2).
- Every animation is exactly periodic with period `loop_frames` and baked to keyframes (no Python drivers, so the
  saved .blend animates in any Blender process): frame `loop_frames` equals frame 0.
- `KEY_LIGHT` (a sun lamp) and the world Background node `WORLD_BACKGROUND` carry the custom property
  `authored_strength`; relighting multiplies it. They are never animated.
- No large dark areas (L* >= 30, prefer >= 45), matte surfaces, believable scale, no people.

Modules: `scene_io` (scene setup, config, mesh building, save, preview), `materials`, `architecture`, `props`,
`sky`, `animation`, `pixal3d`, `checks`.
"""
from __future__ import annotations

KEY_LIGHT_NAME = "KEY_LIGHT"                 # sun lamp followed by the relight (ARCHITECTURE.md §13)
AUTHORED_STRENGTH = "authored_strength"      # custom property: strength as authored (relight multiplies it)
AUTHORED_COLOR = "authored_color"           # custom property: linear RGB as authored (as vs_blender.relight)
AUTHORED_DIRECTION_TV = "authored_direction_tv"   # custom property on KEY_LIGHT: unit vector towards the light
AUTHORED_TEMPERATURE = "authored_temperature_k"   # custom property on KEY_LIGHT
RELIGHT_ROLE = "relight_role"                # custom property on other lights: "ambient" (follows the world) | "fixed"
WORLD_BACKGROUND_NODE = "WORLD_BACKGROUND"   # Background node of the world (Strength = ambient)


def tv_to_blender(p):
    """TV-frame point or vector (X, Y, Z) -> Blender world (x, y, z) = (X, -Z, Y)."""
    X, Y, Z = (float(v) for v in p)
    return (X, -Z, Y)


def blender_to_tv(p):
    """Blender world (x, y, z) -> TV frame (X, Y, Z) = (x, z, -y)."""
    x, y, z = (float(v) for v in p)
    return (x, z, -y)


from . import scene_io, materials, animation, sky, architecture, props, pixal3d, checks  # noqa: E402,F401

__all__ = [
    "KEY_LIGHT_NAME", "AUTHORED_STRENGTH", "AUTHORED_COLOR", "AUTHORED_DIRECTION_TV", "AUTHORED_TEMPERATURE",
    "RELIGHT_ROLE", "WORLD_BACKGROUND_NODE", "tv_to_blender", "blender_to_tv",
    "scene_io", "materials", "animation", "sky", "architecture", "props", "pixal3d", "checks",
]
