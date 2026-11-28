"""Virtual studio: in-camera virtual production with a TV, set extension and automatic calibration (see ARCHITECTURE.md)."""
import os
import warnings

# OpenCV would read/write OpenEXR only if this is set before cv2 is imported. The installed opencv-contrib 5.1
# wheel has no OpenEXR codec at all: Blender position passes are read by studio.render.blender.read_exr.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

warnings.filterwarnings("ignore", message=".*Matplotlib.*", module="colour")
__version__ = "0.1.0"
