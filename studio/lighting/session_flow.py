"""High-level lighting steps for the orchestrator (ARCHITECTURE.md §13).

`LightingFlow(cfg, display, hdr_provider, notify)`:
- `capture_room_and_transport()`: shows black, every white zone and full white on the TV, collects one HDR per
  image (`hdr_provider(name)`, sync or async), builds and stores the TV light transport, reports additivity. The
  captures are kept on the flow (`captured`) until the transport is built: after a failure (timeout, a wrong
  burst...) the next call resumes at the first missing image (`restart=True` starts again from black).
  A provider with `finalize() -> {name: HDR}` re-merges its captures at the end (one camera response) and its
  `response` is stored with the transport (`camera_response`); `validate` gives it back through
  `use_response(response)` so the test captures share the transport's radiometric scale;
- `compute_relight(scene, render_tv_preview=None)`: `studio.lighting.relight.solve` on the stored room capture;
  `render_tv_preview` may be sync or async (an async one is run on the flow's event loop from the solver thread);
- `validate(scenes, tv_image_for=None)`: the lighting-test protocol (`studio.lighting.validation`) on scene ids
  (rendered with `tv_image_for(scene_id)`, default: planar reference render) or (name, TV image) pairs.

Notifications use the orchestrator events: `{"type": "instruction", "instruction": Instruction}` and
`{"type": "step", "key": "lighting", "status": ..., "detail": ..., "params": ...}`.
"""
from __future__ import annotations

import asyncio
import inspect
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, Union

import numpy as np

from studio.contracts import Config, RelightParams, TVLightTransport
from studio.lighting import relight, tv_light, validation

TEXT_SHOWING_LIGHT_IMAGE = "Measuring the TV light: image {i} of {n} ({name}) on the TV."
TEXT_RESUMING = "Measuring the TV light: {done} of {n} images already captured, resuming at image {i} ({name})."
TEXT_CAPTURE_DETAIL = "image {i} of {n} ({name})"
TEXT_TRANSPORT_DONE = "TV light measured ({zones} zones): the backdrops can now be relit for this room."
TEXT_TRANSPORT_DETAIL = "TV light measured"
TEXT_NO_TRANSPORT = "Measure the TV light first (black, zones and full white with the 360 camera)."
TEXT_RELIGHT_DONE = ("Backdrop lighting follows the room: key light at {az}° azimuth, {el}° elevation, {k} K, "
                     "intensity x{i}.")
TEXT_RELIGHT_AUTHORED = "No lighting capture: the backdrop keeps its own lighting."

PreviewFn = Callable[[RelightParams], Union[np.ndarray, Awaitable[np.ndarray]]]
SceneImageFn = Callable[[str], Union[np.ndarray, Awaitable[np.ndarray]]]


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


class LightingFlow:
    def __init__(self, cfg: Config, display: Any, hdr_provider: validation.HDRProvider,
                 notify: Optional[validation.Notify] = None, *, mode: str = "real"):
        self.cfg = cfg
        self.display = display
        self.hdr_provider = hdr_provider
        self.notify = notify
        self.mode = mode
        self.transport: Optional[TVLightTransport] = None
        self.arrays: Optional[dict[str, Any]] = None
        self.additivity: Optional[dict[str, Any]] = None
        self.relight: Optional[RelightParams] = None
        self.relight_details: Optional[dict[str, Any]] = None
        self.last_report: Optional[dict[str, Any]] = None
        self.captured: dict[str, np.ndarray] = {}   # transport captures of an unfinished measurement (resume)

    # -- notifications ------------------------------------------------------
    def _n(self, ev: dict[str, Any]) -> None:
        validation._emit(self.notify, ev)

    def _step(self, status: str, detail: Optional[str] = None, **params: Any) -> None:
        ev: dict[str, Any] = {"type": "step", "key": "lighting", "status": status}
        if detail is not None:
            ev["detail"] = detail
            ev["params"] = params
        self._n(ev)

    # -- transport ----------------------------------------------------------
    def load_latest(self) -> bool:
        """Load the newest stored transport; True when one was found."""
        loaded = tv_light.load_transport(self.cfg)
        if loaded is None:
            return False
        self.transport, self.arrays = loaded
        self.additivity = self.arrays.get("additivity")
        return True

    @property
    def room_hdr(self) -> Optional[np.ndarray]:
        return None if self.arrays is None else np.asarray(self.arrays["room"])

    async def capture_room_and_transport(self, save: bool = True, restart: bool = False
                                         ) -> tuple[TVLightTransport, dict[str, Any]]:
        """Show each transport image, collect its HDR, build (and store) the transport. Resumes after the captures
        of an unfinished measurement unless `restart`."""
        images = tv_light.transport_capture_images(self.cfg)
        names = [name for name, _ in images]
        if restart or any(k not in names for k in self.captured):
            self.captured = {}
            forget = getattr(self.hdr_provider, "forget", None)
            if callable(forget):
                forget()
        self._step("running")
        hdrs = self.captured
        try:
            done = sum(1 for n in names if n in hdrs)
            if 0 < done < len(names):
                first = next(i for i, n in enumerate(names) if n not in hdrs)
                validation.instruct(self.notify, TEXT_RESUMING, "info", done=done, n=len(names), i=first + 1,
                                    name=names[first])
            for i, (name, image) in enumerate(images):
                if name in hdrs:
                    continue
                validation.instruct(self.notify, TEXT_SHOWING_LIGHT_IMAGE, "info", i=i + 1, n=len(images), name=name)
                self._step("running", TEXT_CAPTURE_DETAIL, i=i + 1, n=len(images), name=name)
                await self.display.show(image, tv_light.display_id(i))
                hdrs[name] = await validation.call_provider(self.hdr_provider, name)
            finalize = getattr(self.hdr_provider, "finalize", None)
            if callable(finalize):   # folder provider: every capture re-merged with one joint camera response
                hdrs.update(await _maybe_await(await asyncio.to_thread(finalize)))
            extra = {}
            response = getattr(self.hdr_provider, "response", None)
            if response is not None:
                extra["camera_response"] = np.asarray(response, dtype=np.float32)
            transport, arrays = await asyncio.to_thread(tv_light.build_transport, dict(hdrs), self.cfg, save=save,
                                                        extra_arrays=extra)
        except Exception as exc:
            if isinstance(exc, tv_light.TransportError):
                self.captured = {}   # the captures themselves are unusable (e.g. mirrored export): start again
            self._step("failed")
            raise
        self.captured = {}
        self.transport, self.arrays = transport, arrays
        self.additivity = arrays.get("additivity")
        add = self.additivity or {}
        if add.get("warning"):
            validation.instruct(self.notify, add["warning"], "alert", **(add.get("warning_params") or {}))
        validation.instruct(self.notify, TEXT_TRANSPORT_DONE, "info", zones=len(tv_light.zone_names(self.cfg)))
        self._n({"type": "measurements", "measurements": {"tv_light": {
            "zones": list(transport.zones), "additivity_ratio": add.get("ratio_y"),
            "brightness_limiting": bool(add.get("brightness_limiting")), "files": dict(transport.files)}}})
        self._step("ok", TEXT_TRANSPORT_DETAIL)
        return transport, arrays

    # -- relight ------------------------------------------------------------
    async def compute_relight(self, scene: Union[Mapping[str, Any], str],
                              render_tv_preview: Optional[PreviewFn] = None) -> RelightParams:
        """Relight parameters for a scene (dict or scene id) from the stored room capture and transport."""
        if isinstance(scene, str):
            from studio.orchestrator.sequence import load_scene
            scene = load_scene(self.cfg, scene)
        if self.arrays is None:
            self.load_latest()
        preview = None
        if render_tv_preview is not None:
            loop = asyncio.get_running_loop()

            def preview(params: RelightParams) -> np.ndarray:
                out = render_tv_preview(params)
                if inspect.isawaitable(out):
                    out = asyncio.run_coroutine_threadsafe(_maybe_await(out), loop).result()
                return np.asarray(out)

        params, details = await asyncio.to_thread(relight.solve_with_details, self.room_hdr, self.arrays,
                                                   dict(scene), self.cfg, preview)
        self.relight, self.relight_details = params, details
        if params.source == "authored":
            validation.instruct(self.notify, TEXT_RELIGHT_AUTHORED, "info")
        else:
            az, el = relight.angles_deg(params.key_direction_tv)
            validation.instruct(self.notify, TEXT_RELIGHT_DONE, "info", az=f"{az:.0f}", el=f"{el:.0f}",
                                k=f"{params.key_color_temperature_k:.0f}", i=f"{params.key_intensity:.2f}")
        return params

    # -- validation ---------------------------------------------------------
    async def validate(self, scenes: Sequence[Union[str, tuple[str, np.ndarray]]],
                       tv_image_for: Optional[SceneImageFn] = None) -> dict[str, Any]:
        """Lighting test on scene ids and / or (name, TV image) pairs; returns the report (also written)."""
        if self.arrays is None and not self.load_latest():
            validation.instruct(self.notify, TEXT_NO_TRANSPORT, "action")
            raise validation.LightingError(TEXT_NO_TRANSPORT)
        use_response = getattr(self.hdr_provider, "use_response", None)
        frozen = bool(getattr(self.hdr_provider, "frozen", False))
        if callable(use_response) and not frozen and "camera_response" in self.arrays:
            use_response(self.arrays["camera_response"])   # same radiometric scale as the transport
        items: list[tuple[str, np.ndarray]] = []
        for s in scenes:
            if isinstance(s, str):
                if tv_image_for is not None:
                    img = await _maybe_await(tv_image_for(s))
                else:
                    img = await asyncio.to_thread(validation.scene_tv_image, self.cfg, s)
                items.append((s, np.asarray(img)))
            else:
                items.append((str(s[0]), np.asarray(s[1])))
        report = await validation.run_lighting_test(self.cfg, self.display, self.hdr_provider, items, self.arrays,
                                                    transport=self.transport, notify=self.notify, mode=self.mode)
        self.last_report = report
        return report


__all__ = ["LightingFlow"]
