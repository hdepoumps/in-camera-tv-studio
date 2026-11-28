"""Calibration patterns displayed on the TV (see ARCHITECTURE.md §4)."""
from studio.patterns.layout import (charuco_board, code_slots, dictionary, geometry_markers, quiet_zone_px,
                                    reserved_rects)
from studio.patterns.codes import add_code, draw_marker, read_code, read_code_ids
from studio.patterns.generators import (FLASH_LEVEL, black, capture_duration_s, charuco_pattern, flash, flat,
                                        forbidden_mask, free_slots, geometry_pattern, grid_colors, gray_ramp,
                                        moire_pattern, patch_pages, ramp_colors, top_band_colors)
from studio.patterns.catalog import (FLICKER_DURATION_S, FLICKER_LEVEL, RECALIBRATION_STEPS, UNIFORMITY_LEVELS,
                                     describe_pattern, empty_calibration_sequence, export_patterns, flicker_pattern,
                                     recalibration_sequence)

__all__ = [
    "charuco_board", "code_slots", "dictionary", "geometry_markers", "quiet_zone_px", "reserved_rects",
    "add_code", "draw_marker", "read_code", "read_code_ids",
    "FLASH_LEVEL", "black", "capture_duration_s", "charuco_pattern", "flash", "flat", "forbidden_mask", "free_slots",
    "geometry_pattern", "grid_colors", "gray_ramp", "moire_pattern", "patch_pages", "ramp_colors", "top_band_colors",
    "FLICKER_DURATION_S", "FLICKER_LEVEL", "RECALIBRATION_STEPS", "UNIFORMITY_LEVELS", "describe_pattern",
    "empty_calibration_sequence", "export_patterns", "flicker_pattern", "recalibration_sequence",
]
