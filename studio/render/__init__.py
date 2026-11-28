"""Rendering: planar reference engine, depth blur, TV image and extension plate, engines (RenderEngine protocol).
See ARCHITECTURE.md §1, §2 and §5."""
from studio.render.engines import BrowserEngine, PlanarEngine, decode_render_result
from studio.render.planar import render_planar_scene
from studio.render.plate import build_extension_plate, build_tv_image
from studio.render.post import apply_depth_blur

__all__ = ["render_planar_scene", "apply_depth_blur", "build_tv_image", "build_extension_plate",
           "PlanarEngine", "BrowserEngine", "decode_render_result"]
