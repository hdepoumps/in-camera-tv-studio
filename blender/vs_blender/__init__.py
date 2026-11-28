"""Code that runs INSIDE Blender (ARCHITECTURE.md §11).

Blender's bundled Python cannot import `studio` (no numpy / opencv / pydantic guarantees), so this package only uses
the standard library and `bpy` / `mathutils`. It receives its inputs as a JSON job file written by
`studio.render.blender.BlenderEngine`:

    blender -b [scene.blend] --factory-startup --python-exit-code 1 --python blender/vs_blender/job.py -- job.json

Modules:
- `camera`: Blender camera for an extended window of the TV plane (off-axis projection by lens shift). The
  formulas are pure functions (no `bpy` import at module level) so they are unit-tested outside Blender.
- `relight`: applies `RelightParams` (key light direction / colour temperature / intensity, world ambient).
- `io_utils`: job file, colour management, passes, outputs, device and preset settings.
- `job`: entry point (build mode and render mode).

Axes: Blender world (x, y, z) = (X_tv, -Z_tv, Y_tv) (same rotation as Blender's glTF Y-up -> Z-up import).
"""

TV_TO_BLENDER = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))   # rows: Blender = M · TV


def tv_to_blender(p):
    """TV-frame point or vector (X, Y, Z) -> Blender world (x, y, z) = (X, -Z, Y)."""
    X, Y, Z = (float(v) for v in p)
    return (X, -Z, Y)


def blender_to_tv(p):
    """Blender world (x, y, z) -> TV frame (X, Y, Z) = (x, z, -y)."""
    x, y, z = (float(v) for v in p)
    return (x, z, -y)
