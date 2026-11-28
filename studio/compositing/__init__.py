"""Live compositing: compositor (frame + plate + grain), ffmpeg recorder, MJPEG preview stream."""
from studio.compositing.compositor import Compositor
from studio.compositing.preview import PreviewStream
from studio.compositing.recorder import Recorder

__all__ = ["Compositor", "Recorder", "PreviewStream"]
