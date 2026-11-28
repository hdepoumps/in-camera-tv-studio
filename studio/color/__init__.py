"""Colour: filmed patches, 3D LUT "backdrop -> TV -> camera", CIEDE2000, uniformity gain map, noise and grain.

Submodules: patches, lut, delta_e, uniformity, noise (import from them, e.g. `from studio.color.lut import fit_lut`).
colour-science is only imported on the first ΔE computation.
"""
from studio.color import delta_e, lut, noise, patches, uniformity  # noqa: F401

__all__ = ["delta_e", "lut", "noise", "patches", "uniformity"]
