"""Per-camera live settings and caches.

A live worker binds the camera it is processing. Paste, masking, the hand
mask, and the enhancer cache then read that camera, so two cameras can run
together without one picture landing on the other. Still-image processing
leaves the lane unbound and keeps using modules.globals.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field

import modules.globals

_CURRENT: ContextVar["CameraLane | None"] = ContextVar("camera_lane", default=None)


def _default_fp_ui() -> dict:
    return {
        "face_enhancer": False,
        "face_enhancer_gpen256": False,
        "face_enhancer_gpen512": False,
    }


def _empty_enh_cache() -> dict:
    return {
        "enhanced_bgr": None,
        "affine_matrix": None,
        "align_size": 0,
        "shape_mask": None,
        "frame_count": 0,
        "kps": None,
    }


@dataclass
class CameraLane:
    index: int
    source_path: str | None = None
    target_path: str | None = None
    many_faces: bool = False
    map_faces: bool = False
    opacity: float = 1.0
    sharpness: float = 0.5
    forehead_height: float = 1.0
    mouth_mask: bool = False
    mouth_mask_size: float = 0.0
    show_mouth_mask_box: bool = False
    poisson_blend: bool = False
    color_correction: bool = False
    live_mirror: bool = False
    show_fps: bool = False
    live_async_swap: bool = False
    laptop_output: bool = True
    capture_resolution: tuple = (640, 480)
    fp_ui: dict = field(default_factory=_default_fp_ui)
    hide_mask: object = None
    hand_streak: int = 0
    enh_cache: dict = field(default_factory=_empty_enh_cache)
    previous_frame: object = None


LANES = [CameraLane(0), CameraLane(1), CameraLane(2)]


def lane(index: int) -> CameraLane:
    return LANES[index]


def bind(camera_lane: CameraLane | None):
    return _CURRENT.set(camera_lane)


def reset(token) -> None:
    _CURRENT.reset(token)


def current() -> CameraLane | None:
    return _CURRENT.get()


def value(name: str, default=None):
    bound = current()
    if bound is not None:
        return getattr(bound, name, default)
    return getattr(modules.globals, name, default)


def fp_enabled(key: str) -> bool:
    bound = current()
    table = bound.fp_ui if bound is not None else modules.globals.fp_ui
    return bool(table.get(key, False))


def sync_from_globals(camera_lane: CameraLane) -> None:
    camera_lane.source_path = modules.globals.source_path
    camera_lane.target_path = modules.globals.target_path
    camera_lane.many_faces = bool(modules.globals.many_faces)
    camera_lane.map_faces = bool(modules.globals.map_faces)
    camera_lane.opacity = float(modules.globals.opacity)
    camera_lane.sharpness = float(modules.globals.sharpness)
    camera_lane.forehead_height = float(modules.globals.forehead_height)
    camera_lane.mouth_mask = bool(modules.globals.mouth_mask)
    camera_lane.mouth_mask_size = float(modules.globals.mouth_mask_size)
    camera_lane.show_mouth_mask_box = bool(modules.globals.show_mouth_mask_box)
    camera_lane.poisson_blend = bool(modules.globals.poisson_blend)
    camera_lane.color_correction = bool(modules.globals.color_correction)
    camera_lane.live_mirror = bool(modules.globals.live_mirror)
    camera_lane.show_fps = bool(modules.globals.show_fps)
    camera_lane.live_async_swap = bool(modules.globals.live_async_swap)
    camera_lane.laptop_output = bool(modules.globals.hdmi_output)
    camera_lane.capture_resolution = tuple(modules.globals.capture_resolution)
    camera_lane.fp_ui = dict(modules.globals.fp_ui)


def copy_defaults(camera_lane: CameraLane) -> None:
    """Start an extra camera from the current shared defaults, then diverge."""
    sync_from_globals(camera_lane)
    camera_lane.source_path = None
    camera_lane.target_path = None
    camera_lane.map_faces = False
    camera_lane.many_faces = False
    camera_lane.mouth_mask = False
    camera_lane.mouth_mask_size = 0.0
    camera_lane.show_mouth_mask_box = False
    camera_lane.hide_mask = None
    camera_lane.hand_streak = 0
    camera_lane.enh_cache = _empty_enh_cache()
    camera_lane.previous_frame = None
