"""Virtual studio independent from the estimators (ARCHITECTURE.md §9): ground truth, simulated TV, room and camera.

Also simulates animated loops on the TV with the TV-page clock (§12) and the light at the head position (§13).
"""
from studio.simulation.head_light import equirect_directions, solid_angles
from studio.simulation.truth import GroundTruth, cct_to_linear_rgb, default_truth
from studio.simulation.virtual_studio import SimulatedDisplay, SimulatedSource, VirtualStudio

__all__ = ["VirtualStudio", "SimulatedSource", "SimulatedDisplay", "GroundTruth", "default_truth",
           "equirect_directions", "solid_angles", "cct_to_linear_rgb"]
