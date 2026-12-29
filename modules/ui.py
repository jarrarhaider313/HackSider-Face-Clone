"""PySide6 UI for Deep-Live-Cam.

Public API kept stable for the rest of the codebase:
    init(start, destroy, lang) -> _Window
        Returned object has .mainloop() that core.py calls.
    update_status(text)
        Thread-safe; routed through Qt signal when called off-UI.
    check_and_ignore_nsfw(target, destroy=None) -> bool
"""

from __future__ import annotations

import os
import platform
import queue
import sys
import tempfile
import threading
import time
import webbrowser
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps
from PySide6.QtCore import (
    QObject,
    QThread,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

import modules.globals
import modules.metadata
from modules.capturer import get_video_frame, get_video_frame_total
from modules.face_analyser import (
    add_blank_map,
    detect_many_faces_fast,
    detect_one_face_fast,
    ensure_landmarks,
    get_one_face,
    get_unique_faces_from_target_image,
    get_unique_faces_from_target_video,
    has_valid_map,
    reset_face_analyser,
    simplify_maps,
)
from modules.gettext import LanguageManager
from modules.gpu_processing import gpu_cvt_color, gpu_flip, gpu_resize
from modules.processors.frame.core import get_frame_processors_modules
from modules.utilities import (
    has_image_extension,
    is_image,
    is_video,
)
from modules import imread_unicode
from modules.video_capture import VideoCapturer

if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph

import json


# ─── constants ────────────────────────────────────────────────────────────

ROOT_HEIGHT = 810
ROOT_WIDTH = 500

PREVIEW_MAX_HEIGHT = 700
PREVIEW_MAX_WIDTH = 1200
PREVIEW_DEFAULT_WIDTH = 640
PREVIEW_DEFAULT_HEIGHT = 360

POPUP_WIDTH = 750
POPUP_HEIGHT = 810
POPUP_SCROLL_WIDTH = 720
POPUP_SCROLL_HEIGHT = 700

POPUP_LIVE_WIDTH = 900
POPUP_LIVE_HEIGHT = 820
POPUP_LIVE_SCROLL_WIDTH = 870
POPUP_LIVE_SCROLL_HEIGHT = 700

MAPPER_PREVIEW_SIZE = 100
THUMBNAIL_SIZE = (640, 640)


# ─── Simple view ─────────────────────────────────────────────────────────

QSS = """
QWidget {
    color: #e4e4ef;
    font-family: "Segoe UI", "Noto Sans", Arial, sans-serif;
    font-size: 12px;
}
QMainWindow, QDialog, QWidget#simple, QWidget#mapper, QScrollArea, QStatusBar, QWidget#preview {
    background-color: #1e1e2e;
}
QGroupBox {
    border: 1px solid #3a3a52;
    border-radius: 6px;
    margin-top: 9px;
    padding-top: 4px;
    color: #7a9fff;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 0 5px;
    color: #91afff;
}
QPushButton, QComboBox, QComboBox QAbstractItemView, QToolTip {
    background-color: #242438;
    selection-background-color: #364a82;
    border: 1px solid #3a3a52;
    border-radius: 4px;
    padding: 4px 8px;
}
QPushButton, QComboBox { min-height: 20px; }
QPushButton:hover, QComboBox:hover { border-color: #5a5a7a; background-color: #2e2e42; }
QPushButton:focus, QComboBox:focus, QSlider:focus { border: 1px solid #7a9fff; }
QPushButton:pressed { background-color: #364a82; }
QPushButton#primary { background-color: #4caf50; color: #101b11; font-weight: bold; }
QPushButton#primary:hover { background-color: #66c66a; }
QPushButton#primary:pressed { background-color: #409a44; }
QPushButton#exit { background: transparent; border: none; color: #b7bdd6; padding: 0 6px; }
QPushButton#exit:hover { color: #ffaaa5; background: #392735; }
QPushButton#icon { font-size: 17px; padding: 0; }
QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled {
    color: #a5aac0;
    background: #2e2e42;
}
QCheckBox { spacing: 7px; color: #eef2ff; }
QCheckBox::indicator { width: 16px; height: 16px; }
QCheckBox::indicator:unchecked {
    width: 14px; height: 14px;
    background: #1b2030;
    border: 1px solid #acc2ff;
    border-radius: 2px;
}
QCheckBox::indicator:unchecked:hover { background: #364a82; }
QSlider:horizontal { min-height: 18px; border: 1px solid transparent; }
QSlider::groove:horizontal { height: 4px; background: #3a3a52; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #7a9fff;
    width: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QSlider::sub-page:horizontal { background: #7a9fff; border-radius: 2px; }
QLabel#imageDrop, QLabel#mappedFace {
    background: #242438;
    border: 1px solid #3a3a52;
    border-radius: 8px;
    color: #b7bdd6;
    padding: 0;
}
QLabel#value { color: #acc2ff; }
QLabel#linkLabel { color: #7a9fff; }
QStatusBar { border-top: 1px solid #3a3a52; }
QStatusBar::item, QScrollArea { border: none; }
QScrollBar:vertical { background: #1e1e2e; width: 8px; }
QScrollBar::handle:vertical { background: #50506d; border-radius: 4px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


# ─── module-level state ───────────────────────────────────────────────────

_APP: Optional[QApplication] = None
_MAIN: Optional["MainWindow"] = None
_PREVIEW: Optional["PreviewWindow"] = None
_WEBCAM_PREVIEW: Optional["WebcamPreviewWindow"] = None
_CAMERA_WINDOWS: list = [None, None, None]
_LIVE_PREVIEWS: list = [None, None, None]
# How long to wait quietly for a live-preview worker to notice the stop flag
# before saying so. Shutdown then keeps waiting: it has to finish.
WORKER_SHUTDOWN_GRACE_MS = 30000
# How long the face may go undetected before the live preview drops the last
# async swap result. A short detector miss keeps it, so the swap resumes at
# once instead of showing the real face for a whole inference.
ASYNC_SWAP_FACE_LOSS_GRACE_S = 0.5
_MAPPER: Optional["MapperDialog"] = None
_LIVE_MAPPER: Optional["LiveMapperDialog"] = None
_LANG: Optional[LanguageManager] = None
_BRIDGE: Optional["_UIBridge"] = None


def _(text: str) -> str:
    """Translate via LanguageManager; falls back to identity."""
    if _LANG is None:
        return text
    return _LANG._(text)


# Preserve original cwd state for file dialogs.
_RECENT_SOURCE_DIR: Optional[str] = None
_RECENT_TARGET_DIR: Optional[str] = None
_RECENT_OUTPUT_DIR: Optional[str] = None

# QFileDialog filter strings, built from the canonical extension sets in
# globals so every dialog stays in sync (no hand-copied lists to drift).
_IMAGE_FILE_FILTER = "Images (" + " ".join(
    f"*{ext}" for ext in modules.globals.IMAGE_EXTENSIONS
) + ")"
_MEDIA_FILE_FILTER = "Media (" + " ".join(
    f"*{ext}" for ext in (*modules.globals.IMAGE_EXTENSIONS, *modules.globals.VIDEO_EXTENSIONS)
) + ")"
_VIDEO_FILE_FILTER = "Videos (" + " ".join(
    f"*{ext}" for ext in modules.globals.VIDEO_EXTENSIONS
) + ")"


# ─── image utilities ─────────────────────────────────────────────────────


def fit_image_to_size(image, width: int, height: int):
    """BGR ndarray → BGR ndarray scaled to fit within (width, height)."""
    if width is None and height is None or width <= 0 or height <= 0:
        return image
    h, w = image.shape[:2]
    ratio_w = width / w
    ratio_h = height / h
    ratio = min(ratio_w, ratio_h)
    new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
    return gpu_resize(image, dsize=new_size)


def _bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    """Zero-copy BGR ndarray → QPixmap."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _pil_to_qpixmap(image: Image.Image) -> QPixmap:
    """PIL.Image → QPixmap."""
    image = image.convert("RGBA")
    data = image.tobytes("raw", "RGBA")
    qimg = QImage(data, image.width, image.height, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


def render_image_preview(image_path: str, size: Tuple[int, int]) -> QPixmap:
    image = Image.open(image_path)
    if size:
        image = ImageOps.contain(ImageOps.exif_transpose(image), size, Image.LANCZOS)
    return _pil_to_qpixmap(image)


def render_video_preview(
    video_path: str, size: Tuple[int, int], frame_number: int = 0
) -> Optional[QPixmap]:
    capture = cv2.VideoCapture(video_path)
    try:
        if frame_number:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        has_frame, frame = capture.read()
        if not has_frame:
            return None
        image = Image.fromarray(gpu_cvt_color(frame, cv2.COLOR_BGR2RGB))
        if size:
            image = ImageOps.contain(image, size, Image.LANCZOS)
        return _pil_to_qpixmap(image)
    finally:
        capture.release()


# ─── persistence ─────────────────────────────────────────────────────────


def save_switch_states():
    state = {
        "keep_fps": modules.globals.keep_fps,
        "keep_audio": modules.globals.keep_audio,
        "keep_frames": modules.globals.keep_frames,
        "many_faces": modules.globals.many_faces,
        "map_faces": modules.globals.map_faces,
        "poisson_blend": modules.globals.poisson_blend,
        "color_correction": modules.globals.color_correction,
        "nsfw_filter": modules.globals.nsfw_filter,
        "live_mirror": modules.globals.live_mirror,
        "fp_ui": modules.globals.fp_ui,
        "show_fps": modules.globals.show_fps,
        "live_async_swap": modules.globals.live_async_swap,
        "hdmi_output": modules.globals.hdmi_output,
        "camera_count": int(getattr(modules.globals, "camera_count", 1)),
        "mouth_mask": modules.globals.mouth_mask,
        "show_mouth_mask_box": modules.globals.show_mouth_mask_box,
        "mouth_mask_size": modules.globals.mouth_mask_size,
        "forehead_height": modules.globals.forehead_height,
        "capture_resolution": list(modules.globals.capture_resolution),
        "det_size": modules.globals.det_size,
        "swap_model": modules.globals.swap_model,
    }
    try:
        with open("switch_states.json", "w") as f:
            json.dump(state, f)
    except OSError:
        pass


def load_switch_states():
    try:
        with open("switch_states.json", "r") as f:
            state = json.load(f)
        modules.globals.keep_fps = state.get("keep_fps", True)
        modules.globals.keep_audio = state.get("keep_audio", True)
        modules.globals.keep_frames = state.get("keep_frames", False)
        modules.globals.many_faces = state.get("many_faces", False)
        modules.globals.map_faces = state.get("map_faces", False)
        modules.globals.poisson_blend = state.get("poisson_blend", False)
        modules.globals.color_correction = state.get("color_correction", False)
        modules.globals.nsfw_filter = state.get("nsfw_filter", False)
        modules.globals.live_mirror = state.get("live_mirror", False)
        modules.globals.fp_ui = state.get("fp_ui", {"face_enhancer": False})
        modules.globals.show_fps = state.get("show_fps", False)
        modules.globals.live_async_swap = state.get("live_async_swap", False)
        modules.globals.hdmi_output = state.get("hdmi_output", True)
        count = state.get("camera_count", 1)
        modules.globals.camera_count = count if count in (1, 2, 3) else 1
        # Mouth mask always starts disabled (slider at 0) on launch,
        # regardless of the persisted value — enable it explicitly each session.
        modules.globals.mouth_mask_size = 0.0
        modules.globals.mouth_mask = False
        modules.globals.show_mouth_mask_box = False
        height = state.get("forehead_height", 1.0)
        modules.globals.forehead_height = (
            float(height) if type(height) in (int, float) and 0 <= height <= 1 else 1.0
        )
        # Validate persisted camera settings before trusting them — a hand-
        # edited/corrupt file shouldn't push a bad size into cv2/insightface.
        res = state.get("capture_resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            try:
                w, h = int(res[0]), int(res[1])
                if w > 0 and h > 0:
                    modules.globals.capture_resolution = (w, h)
            except (TypeError, ValueError):
                pass
        if state.get("det_size") in (160, 320, 640):
            modules.globals.det_size = int(state["det_size"])
        from modules.processors.frame.swap_models import normalize_swap_key
        modules.globals.swap_model = normalize_swap_key(state.get("swap_model"))
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError):
        pass


# ─── thread-safe status bridge ───────────────────────────────────────────


class _UIBridge(QObject):
    """Single QObject that owns cross-thread signals."""

    statusChanged = Signal(str)


def _emit_status(text: str) -> None:
    if _BRIDGE is None:
        print(text)
        return
    _BRIDGE.statusChanged.emit(text)


# ─── public API ──────────────────────────────────────────────────────────


def update_status(text: str) -> None:
    """Thread-safe status update — uses signal if called off-UI thread."""
    _emit_status(_(text))
    if _APP is not None and QThread.currentThread() is _APP.thread():
        # On UI thread — flush events so the user sees the update during
        # long synchronous start() runs.
        _APP.processEvents()


def check_and_ignore_nsfw(target, destroy: Optional[Callable] = None) -> bool:
    from numpy import ndarray
    from modules.predicter import predict_frame, predict_image, predict_video

    check_nsfw = None
    if isinstance(target, str):
        check_nsfw = predict_image if has_image_extension(target) else predict_video
    elif isinstance(target, ndarray):
        check_nsfw = predict_frame

    if check_nsfw and check_nsfw(target):
        if destroy:
            destroy(to_quit=False)
        update_status("Processing ignored!")
        return True
    return False


# ─── camera enumeration (unchanged from tk version) ──────────────────────


def get_available_cameras() -> Tuple[List[int], List[str]]:
    if platform.system() == "Windows":
        try:
            graph = FilterGraph()
            devices = graph.get_input_devices()
            if devices:
                return list(range(len(devices))), devices
            return [], ["No cameras found"]
        except Exception as exc:
            print(f"Error detecting cameras: {exc}")
            return [], ["No cameras found"]

    if platform.system() == "Darwin":
        return [0, 1], ["Camera 0", "Camera 1"]

    # Linux: ask the device what it is. Opening it with OpenCV hangs or
    # fails when a meeting already has the webcam, and then Live disappears.
    indices: List[int] = []
    names: List[str] = []
    for i in range(16):
        name = _linux_capture_name(i)
        if name:
            indices.append(i)
            names.append(name)
    return (indices, names) if names else ([], ["No cameras found"])


def _linux_capture_name(index: int) -> str | None:
    path = f"/dev/video{index}"
    if not os.path.exists(path):
        return None
    try:
        fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        # The node exists but another program has it. Keep it selectable.
        return f"Camera {index}" if index == 0 else None
    try:
        import ctypes
        import fcntl

        class _Cap(ctypes.Structure):
            _fields_ = [
                ("driver", ctypes.c_char * 16),
                ("card", ctypes.c_char * 32),
                ("bus_info", ctypes.c_char * 32),
                ("version", ctypes.c_uint32),
                ("capabilities", ctypes.c_uint32),
                ("device_caps", ctypes.c_uint32),
                ("reserved", ctypes.c_uint32 * 3),
            ]

        cap = _Cap()
        # VIDIOC_QUERYCAP = _IOR('V', 0, struct v4l2_capability)
        request = (2 << 30) | (ctypes.sizeof(_Cap) << 16) | (ord("V") << 8)
        fcntl.ioctl(fd, request, cap)
        caps = cap.device_caps if cap.capabilities & 0x80000000 else cap.capabilities
        if not caps & 0x00000001:
            return None
        name = cap.card.split(b"\0", 1)[0].decode(errors="replace").strip()
        return name or f"Camera {index}"
    except OSError:
        return f"Camera {index}" if index == 0 else None
    finally:
        os.close(fd)


# ─── main window ─────────────────────────────────────────────────────────


class _MediaGroup(QGroupBox):
    """Accept one local file anywhere in the source or target panel."""

    dropped = Signal(str)

    def __init__(self, title: str, allow_video: bool = False):
        super().__init__(title)
        self.setAcceptDrops(True)
        self.allow_video = allow_video

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            path = urls[0].toLocalFile()
            if is_image(path) or (self.allow_video and is_video(path)):
                event.acceptProposedAction()

    def dropEvent(self, event):
        self.dropped.emit(event.mimeData().urls()[0].toLocalFile())
        event.acceptProposedAction()


class _MediaLabel(QLabel):
    """Fit the thumbnail to its panel without cropping or distorting the selection."""

    def __init__(self, placeholder: str, video: bool):
        super().__init__()
        self.setObjectName("imageDrop")
        self.setAccessibleName(placeholder)
        self.setMinimumSize(140, 120)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._placeholder = placeholder
        self._allow_video = video
        self._pixmap = QPixmap()

    def setPixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        bounds = self.rect().adjusted(5, 5, -5, -5)
        if not self._pixmap.isNull():
            size = self._pixmap.size().scaled(bounds.size(), Qt.AspectRatioMode.KeepAspectRatio)
            bounds.setSize(size)
            bounds.moveCenter(self.rect().center())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(bounds, self._pixmap)
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#91afff"), 2))
        painter.translate(bounds.center())
        if self._allow_video:
            painter.drawRoundedRect(-17, -27, 34, 26, 4, 4)
            painter.drawEllipse(-11, -22, 4, 4)
            painter.drawLine(-16, -6, -6, -13)
            painter.drawLine(-6, -13, -2, -10)
            painter.drawLine(-2, -10, 7, -19)
            painter.drawLine(7, -19, 16, -10)
        else:
            painter.drawEllipse(-7, -29, 14, 14)
            painter.drawArc(-14, -11, 28, 22, 0, 180 * 16)
        painter.resetTransform()
        painter.setPen(QColor("#c0c7dd"))
        bounds.setTop(bounds.center().y() + 10)
        painter.drawText(bounds, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop |
                         Qt.TextFlag.TextWordWrap, self._placeholder)


class _ComboBox(QComboBox):
    def wheelEvent(self, event):
        # Let scrolling reach the surrounding settings panel.
        event.ignore()


class _Slider(QSlider):
    def wheelEvent(self, event):
        event.ignore()


class _Switch(QCheckBox):
    def __init__(self, text: str, initial: bool, tooltip: str = ""):
        super().__init__(text)
        self.setChecked(initial)
        self.setToolTip(tooltip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)


class MainWindow(QMainWindow):
    def __init__(self, start_cb: Callable, destroy_cb: Callable, lane_index: int = 0):
        super().__init__()
        self.lane_index = lane_index
        from modules.camera_lane import copy_defaults, lane, sync_from_globals
        if lane_index == 0:
            load_switch_states()
            sync_from_globals(lane(0))
        else:
            copy_defaults(lane(lane_index))
        self._start_cb = start_cb
        self._destroy_cb = destroy_cb

        if lane_index == 0:
            self.setWindowTitle(
                f"{modules.metadata.name} {modules.metadata.version} {modules.metadata.edition}"
            )
        else:
            self.setWindowTitle(f"Camera {lane_index + 1}")
        self.setMinimumSize(420, 420)
        self.resize(ROOT_WIDTH, min(ROOT_HEIGHT, self.screen().availableGeometry().height() - 64))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.setCentralWidget(scroll)
        root = QWidget()
        root.setObjectName("simple")
        scroll.setWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)
        layout.addLayout(self._build_image_row(), 1)
        layout.addWidget(self._build_swapper_card())
        layout.addWidget(self._build_enhancer_card())
        layout.addWidget(self._build_masking_card())
        layout.addWidget(self._build_action_card())
        layout.addWidget(self._build_camera_card())

        self.statusBar().showMessage(_("Ready"))
        footer = QLabel("deeplivecam.net")
        footer.setObjectName("linkLabel")
        footer.setCursor(Qt.CursorShape.PointingHandCursor)
        footer.mousePressEvent = lambda _e: webbrowser.open("https://deeplivecam.net")
        self.statusBar().addPermanentWidget(footer)
        self.btn_destroy = QPushButton(_("Exit"))
        self.btn_destroy.setObjectName("exit")
        self.btn_destroy.setToolTip(_("Stop processing and close the application"))
        self.btn_destroy.clicked.connect(self.close)
        self.statusBar().addPermanentWidget(self.btn_destroy)
        _CAMERA_WINDOWS[lane_index] = self

    def _lane(self):
        from modules.camera_lane import lane
        return lane(self.lane_index)

    def _primary(self) -> bool:
        return self.lane_index == 0

    def _source_path(self) -> str | None:
        if self._primary():
            return modules.globals.source_path
        return self._lane().source_path

    def _set_source_path(self, path: str | None) -> None:
        if self._primary():
            modules.globals.source_path = path
            self._lane().source_path = path
        else:
            self._lane().source_path = path

    def _target_path(self) -> str | None:
        if self._primary():
            return modules.globals.target_path
        return self._lane().target_path

    def _set_target_path(self, path: str | None) -> None:
        if self._primary():
            modules.globals.target_path = path
            self._lane().target_path = path
        else:
            self._lane().target_path = path

    def _build_image_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)

        def panel(title, placeholder, button_text, select, load, allow_video=False):
            group = _MediaGroup(_(title), allow_video)
            group.dropped.connect(load)
            layout = QVBoxLayout(group)
            label = _MediaLabel(_(placeholder), allow_video)
            layout.addWidget(label, 1)
            buttons = QHBoxLayout()
            button = QPushButton(_(button_text))
            button.clicked.connect(select)
            buttons.addWidget(button, 1)
            layout.addLayout(buttons)
            return group, label, button, buttons

        source, self.source_label, self.btn_select_source, buttons = panel(
            "Source Face", "Drop a face image", "Select a face",
            self._on_select_source, self._load_source,
        )
        self.btn_select_source.setToolTip(_("Choose the source face image to swap onto the target"))
        self.btn_random_face = QPushButton("✨")
        self.btn_random_face.setObjectName("icon")
        self.btn_random_face.setFixedSize(40, 30)
        self.btn_random_face.setToolTip(_("Get a random face from thispersondoesnotexist.com"))
        self.btn_random_face.clicked.connect(self._on_random_face)
        buttons.addWidget(self.btn_random_face)

        self.btn_swap = QPushButton("↔")
        self.btn_swap.setObjectName("icon")
        self.btn_swap.setFixedSize(36, 30)
        self.btn_swap.setToolTip(_("Swap source and target images"))
        self.btn_swap.clicked.connect(self._on_swap_paths)

        target, self.target_label, self.btn_select_target, _buttons = panel(
            "Target Face", "Drop an image or video", "Select a target",
            self._on_select_target, self._load_target, allow_video=True,
        )
        self.btn_select_target.setToolTip(_("Choose the target image or video to apply face swap to"))
        row.addWidget(source, 1)
        row.addWidget(self.btn_swap)
        row.addWidget(target, 1)
        return row

    def _switch(self, field, label, tip):
        if self._primary():
            initial = getattr(modules.globals, field)
        else:
            initial = getattr(self._lane(), field, getattr(modules.globals, field))
        switch = _Switch(_(label), initial, _(tip))

        def apply(checked):
            if self._primary():
                setattr(modules.globals, field, checked)
                lane_field = "laptop_output" if field == "hdmi_output" else field
                if hasattr(self._lane(), lane_field):
                    setattr(self._lane(), lane_field, checked)
                save_switch_states()
            else:
                setattr(self._lane(), field, checked)

        switch.toggled.connect(apply)
        return switch

    def _build_swapper_card(self) -> QGroupBox:
        card = QGroupBox(_("Face Swapper"))
        layout = QVBoxLayout(card)
        grid = QGridLayout()
        grid.setVerticalSpacing(5)
        layout.addLayout(grid)

        map_faces = modules.globals.map_faces if self._primary() else self._lane().map_faces
        self.sw_map_faces = _Switch(
            _("Map faces"), map_faces,
            _("Manually assign which source face maps to which target face")
        )
        self.sw_map_faces.toggled.connect(self._on_map_faces_toggled)
        self.sw_many_faces = self._switch(
            "many_faces", "Many faces", "Swap every detected face, not just the primary one"
        )
        self.sw_poisson = self._switch(
            "poisson_blend", "Poisson Blend", "Blend face edges smoothly using Poisson blending"
        )
        self.sw_color_fix = self._switch(
            "color_correction", "Fix Blueish Cam", "Fix blue/green color cast from some webcams"
        )
        items = [self.sw_map_faces, self.sw_many_faces, self.sw_poisson, self.sw_color_fix]
        for i, widget in enumerate(items):
            grid.addWidget(widget, i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        opacity = modules.globals.opacity if self._primary() else self._lane().opacity
        self.s_transparency = self._add_slider(
            layout, "Opacity", 100, round(opacity * 100),
            lambda n: self._on_transparency_change(n / 100),
            "Blend between original and swapped face (0% = original, 100% = fully swapped)",
        )
        self.s_transparency.valueChanged.connect(self._style_opacity)
        self._style_opacity(self.s_transparency.value())
        sharpness = modules.globals.sharpness if self._primary() else self._lane().sharpness
        self.s_sharpness = self._add_slider(
            layout, "Sharpness", 50, round(sharpness * 10),
            lambda n: self._on_sharpness_change(n / 10), "Sharpen the enhanced face output",
            display=lambda n: f"{n / 10:.1f}",
        )
        return card

    def _style_opacity(self, percent: int) -> None:
        color = QColor.fromHsv(round(122 * percent / 100), 145, 207).name()
        self.s_transparency.setStyleSheet(
            f"QSlider::handle:horizontal, QSlider::sub-page:horizontal {{ background: {color}; }}"
        )

    def _build_enhancer_card(self) -> QGroupBox:
        card = QGroupBox(_("Face Enhancer"))
        layout = QHBoxLayout(card)
        label = QLabel(_("Model"))
        label.setMinimumWidth(85)
        layout.addWidget(label)
        self.cb_enhancer = _ComboBox()
        label.setBuddy(self.cb_enhancer)
        self.cb_enhancer.addItems(["None", "GFPGAN", "GPEN-512", "GPEN-256"])
        fp_ui = modules.globals.fp_ui if self._primary() else self._lane().fp_ui
        initial = "None"
        if fp_ui.get("face_enhancer", False):
            initial = "GFPGAN"
        elif fp_ui.get("face_enhancer_gpen512", False):
            initial = "GPEN-512"
        elif fp_ui.get("face_enhancer_gpen256", False):
            initial = "GPEN-256"
        self.cb_enhancer.setCurrentText(initial)
        self.cb_enhancer.currentTextChanged.connect(self._on_enhancer_change)
        self.cb_enhancer.setToolTip(_("Select a face enhancement model (None = no enhancement)"))
        layout.addWidget(self.cb_enhancer, 1)
        return card

    def _add_slider(self, layout, title, maximum, initial, change, tip, display=lambda n: f"{n}%"):
        row = QHBoxLayout()
        label = QLabel(_(title))
        label.setMinimumWidth(85)
        slider = _Slider(Qt.Orientation.Horizontal)
        label.setToolTip(_(tip))
        slider.setRange(0, maximum)
        slider.setValue(initial)
        slider.setAccessibleName(_(title))
        slider.setToolTip(_(tip))
        value = QLabel(display(initial))
        value.setObjectName("value")
        value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        value.setFixedWidth(40)
        slider.valueChanged.connect(lambda n: value.setText(display(n)))
        slider.valueChanged.connect(change)
        slider.valueChanged.connect(self._schedule_preview)
        row.addWidget(label)
        row.addWidget(slider, 1)
        row.addWidget(value)
        layout.addLayout(row)
        return slider

    def _build_masking_card(self) -> QGroupBox:
        card = QGroupBox(_("Face Masking"))
        layout = QVBoxLayout(card)
        self.s_mouth = self._add_slider(
            layout, "Mouth Mask", 100, 0, self._on_mouth_mask_change,
            "Your real lips stay in the picture. Move right to keep more of the real skin under the mouth.",
        )
        self.s_mouth.sliderPressed.connect(self._on_mouth_mask_pressed)
        self.s_mouth.sliderReleased.connect(self._on_mouth_mask_released)
        forehead = modules.globals.forehead_height if self._primary() else self._lane().forehead_height
        self.s_forehead = self._add_slider(
            layout, "Forehead", 100, round(100 * (1 - forehead)),
            self._on_forehead_change, "Move right to keep more of the original hairline and forehead.",
        )
        self.s_forehead.sliderReleased.connect(save_switch_states)
        return card

    def _build_action_card(self) -> QGroupBox:
        card = QGroupBox(_("Video Swapping"))
        layout = QVBoxLayout(card)
        options = QHBoxLayout()
        self.sw_keep_fps = self._switch("keep_fps", "Keep fps", "Output video keeps the original frame rate")
        self.sw_keep_audio = self._switch("keep_audio", "Keep audio", "Copy the audio track to the output")
        self.sw_keep_frames = self._switch("keep_frames", "Keep frames", "Keep extracted frames after processing")
        for option in (self.sw_keep_fps, self.sw_keep_audio, self.sw_keep_frames):
            options.addWidget(option, 1)
        layout.addLayout(options)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.btn_start = QPushButton(_("Start"))
        self.btn_start.setObjectName("primary")
        self.btn_start.setToolTip(_("Begin processing the target image/video with selected face"))
        self.btn_start.clicked.connect(self._on_start)

        self.btn_preview = QPushButton(_("Preview"))
        self.btn_preview.setToolTip(_("Show/hide a preview of the processed output"))
        self.btn_preview.clicked.connect(self._on_toggle_preview)

        row.addWidget(self.btn_start, 1)
        row.addWidget(self.btn_preview, 1)
        return card

    def _build_camera_card(self) -> QGroupBox:
        card = QGroupBox(_("Live Settings"))
        grid = QGridLayout(card)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        row = 0
        if self._primary():
            grid.addWidget(QLabel(_("Cameras:")), row, 0)
            self.cb_camera_count = _ComboBox()
            self.cb_camera_count.addItems(["1", "2", "3"])
            count = int(getattr(modules.globals, "camera_count", 1))
            self.cb_camera_count.setCurrentText(str(count if count in (1, 2, 3) else 1))
            self.cb_camera_count.setToolTip(_(
                "Open a complete separate window for each camera. "
                "Camera 1 uses HDMI. Camera 2 and Camera 3 use free DisplayPorts."
            ))
            self.cb_camera_count.currentTextChanged.connect(self._on_camera_count_change)
            grid.addWidget(self.cb_camera_count, row, 1, 1, 4)
            row = 1

        self.btn_live = QPushButton(_("Live"))
        self.btn_live.setObjectName("primary")
        self.btn_live.setToolTip(_("Start real-time face swap using webcam"))
        self.btn_live.clicked.connect(self._on_live)
        grid.addWidget(self.btn_live, row, 0, 1, 5)

        self.cb_camera = _ComboBox()
        self.cb_camera.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.cb_camera.setToolTip(_("Select which camera to use for live mode"))
        grid.addWidget(self.cb_camera, row + 1, 0, 1, 4)

        self.btn_refresh = QPushButton("⟳")
        self.btn_refresh.setObjectName("icon")
        self.btn_refresh.setFixedSize(32, 30)
        self.btn_refresh.setToolTip(_("Refresh cameras"))
        self.btn_refresh.clicked.connect(self._refresh_cameras)
        grid.addWidget(self.btn_refresh, row + 1, 4, alignment=Qt.AlignmentFlag.AlignRight)

        self._refresh_cameras()

        grid.addWidget(QLabel(_("Resolution:")), row + 2, 0)
        self.cb_resolution = _ComboBox()
        # 640x480 is native on virtually every webcam and the safest 30fps
        # mode on USB 2.0. Higher tiers are 16:9 and useful when the camera
        # supports them natively (DSLR + capture card, USB 3.0 webcams).
        self._resolution_options = [
            ("640 x 480", (640, 480)),
            ("960 x 540 (qHD)", (960, 540)),
            ("1280 x 720 (HD)", (1280, 720)),
            ("1920 x 1080 (FHD)", (1920, 1080)),
        ]
        for label, _wh in self._resolution_options:
            self.cb_resolution.addItem(label)
        cur = tuple(
            modules.globals.capture_resolution if self._primary()
            else self._lane().capture_resolution
        )
        idx = next((i for i, (_, wh) in enumerate(self._resolution_options) if wh == cur), 0)
        self.cb_resolution.setCurrentIndex(idx)
        self.cb_resolution.currentIndexChanged.connect(self._on_resolution_change)
        self.cb_resolution.setToolTip(_(
            "Requested webcam resolution. Camera may negotiate to its "
            "nearest supported size — actual size printed in console as "
            "'[VideoCapturer] WxH @ FPS'. Applies on next Live start.\n\n"
            "640x480 is native on virtually every webcam and the safest "
            "30fps choice. qHD often works too. HD/FHD typically drop to "
            "~10fps on USB 2.0 webcams due to isochronous bandwidth limits."
        ))
        grid.addWidget(self.cb_resolution, row + 2, 1)
        grid.addWidget(QLabel(_("Det size:")), row + 2, 2)
        self.cb_det_size = _ComboBox()
        self._det_size_options = [160, 320, 640]
        for v in self._det_size_options:
            self.cb_det_size.addItem(f"{v} x {v}")
        cur_det = int(getattr(modules.globals, 'det_size', modules.globals.DEFAULT_DET_SIZE))
        # Normalize to a valid option first so .index() can never raise: fall back
        # to the default size, then to the last (highest) option if even that is
        # somehow missing.
        if cur_det not in self._det_size_options:
            cur_det = (modules.globals.DEFAULT_DET_SIZE
                       if modules.globals.DEFAULT_DET_SIZE in self._det_size_options
                       else self._det_size_options[-1])
        idx = self._det_size_options.index(cur_det)
        self.cb_det_size.setCurrentIndex(idx)
        self.cb_det_size.currentIndexChanged.connect(self._on_det_size_change)
        self.cb_det_size.setToolTip(_(
            "Face detection input resolution. Lower = faster, less accurate at "
            "distance. Changes take effect on next face analyser init."
        ))
        grid.addWidget(self.cb_det_size, row + 2, 3, 1, 2)

        from modules.processors.frame.swap_models import SWAP_MODEL_CHOICES, normalize_swap_key
        grid.addWidget(QLabel(_("Swap model:")), row + 3, 0)
        self.cb_swap_model = _ComboBox()
        self._swap_model_keys = []
        for key, label in SWAP_MODEL_CHOICES:
            self.cb_swap_model.addItem(_(label))
            self._swap_model_keys.append(key)
        current_key = normalize_swap_key(modules.globals.swap_model)
        self.cb_swap_model.setCurrentIndex(self._swap_model_keys.index(current_key))
        self.cb_swap_model.currentIndexChanged.connect(self._on_swap_model_change)
        self.cb_swap_model.setToolTip(_(
            "InSwapper 128 is the original model. HyperSwap 256 and "
            "AlphaFace 256 are sharper models and download the first time "
            "you select them. The new model loads on the next processed frame."
        ))
        grid.addWidget(self.cb_swap_model, row + 3, 1, 1, 4)

        self.sw_async_swap = self._switch(
            "live_async_swap", "Async swap",
            "Run the swap model in the background so the live preview stays "
            "responsive when the model is slow (CPU, Apple Silicon, older "
            "GPUs). The face follows the head's position on every frame, but "
            "expressions update only as fast as the model runs — on a slow "
            "CPU the face can lag a second or more behind the preview. "
            "Single-face mode only: not used with Many faces or Map faces.",
        )
        self.sw_show_fps = self._switch("show_fps", "Show FPS", "Display the frame rate in Live")
        laptop_label, laptop_tip = self._laptop_switch_text()
        if self._primary():
            self.sw_hdmi = self._switch("hdmi_output", laptop_label, laptop_tip)
        else:
            self.sw_hdmi = _Switch(_(laptop_label), self._lane().laptop_output, _(laptop_tip))
            self.sw_hdmi.toggled.connect(self._on_laptop_output_toggled)
        toggles = QHBoxLayout()
        toggles.addWidget(self.sw_show_fps, 1)
        toggles.addWidget(self.sw_async_swap, 1)
        grid.addLayout(toggles, row + 4, 0, 1, 5)
        grid.addWidget(self.sw_hdmi, row + 5, 0, 1, 5)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(3, 1)
        return card

    def _laptop_switch_text(self) -> tuple[str, str]:
        from modules.hdmi_output import laptop_feed_slot
        chosen = laptop_feed_slot(self.lane_index)
        if chosen is not None and chosen[0] == "HDMI":
            return (
                "Laptop HDMI",
                "Fill the HDMI port with this camera. Connect that port to a "
                "USB capture card, then choose the capture card as the camera on the laptop.",
            )
        if chosen is not None and chosen[1] == 0:
            return (
                "Laptop DisplayPort",
                "Fill the first free DisplayPort with this camera. Use a "
                "DisplayPort-to-HDMI cable into that laptop's capture card.",
            )
        return (
            "Laptop DisplayPort 2",
            "Fill the next free DisplayPort with this camera. Use a "
            "DisplayPort-to-HDMI cable into that laptop's capture card.",
        )

    def _on_laptop_output_toggled(self, checked: bool) -> None:
        self._lane().laptop_output = checked

    def _refresh_cameras(self) -> None:
        previous = self.cb_camera.currentText()
        self._camera_indices, names = get_available_cameras()
        self.cb_camera.blockSignals(True)
        self.cb_camera.clear()
        self.cb_camera.addItems(names if self._camera_indices else [_("No cameras found")])
        if previous:
            self.cb_camera.setCurrentText(previous)
        self.cb_camera.blockSignals(False)
        taken = _cameras_taken_by_others(self.lane_index)
        free = [
            index for index, camera in enumerate(self._camera_indices)
            if camera not in taken
        ]
        current = self.cb_camera.currentIndex()
        chosen_taken = (
            bool(self._camera_indices)
            and 0 <= current < len(self._camera_indices)
            and self._camera_indices[current] in taken
        )
        if free and (chosen_taken or current < 0):
            self.cb_camera.blockSignals(True)
            self.cb_camera.setCurrentIndex(free[0])
            self.cb_camera.blockSignals(False)
            chosen_taken = False
        if self._camera_indices and not free:
            self.cb_camera.blockSignals(True)
            self.cb_camera.setCurrentIndex(-1)
            self.cb_camera.blockSignals(False)
            self.set_status(_("No free camera left for this window"))
        self.cb_camera.setEnabled(bool(self._camera_indices))
        self.btn_live.setEnabled(bool(free) and not chosen_taken)
        _mark_taken_cameras(self)
        if not getattr(self, "_camera_choice_connected", False):
            self.cb_camera.currentIndexChanged.connect(self._on_camera_choice)
            self._camera_choice_connected = True

    def _on_camera_choice(self, index: int) -> None:
        if (
            0 <= index < len(self._camera_indices)
            and self._camera_indices[index] in _cameras_taken_by_others(self.lane_index)
        ):
            self._refresh_cameras()
            self.set_status(_("That camera is already used by another camera window"))
            return
        _sync_camera_choices()

    def _on_camera_count_change(self, text: str) -> None:
        try:
            count = int(text)
        except (TypeError, ValueError):
            count = 1
        _apply_camera_count(count)

    def _on_swap_model_change(self, idx: int) -> None:
        if not (0 <= idx < len(self._swap_model_keys)):
            return
        key = self._swap_model_keys[idx]
        if key == modules.globals.swap_model:
            return
        modules.globals.swap_model = key
        modules.globals.swap_epoch = int(getattr(modules.globals, "swap_epoch", 0)) + 1
        from modules.processors.frame.face_swapper import release_face_swapper
        release_face_swapper()
        save_switch_states()
        update_status(
            _("Swap model set. It loads on the next Live frame:")
            + f" {self.cb_swap_model.currentText()}"
        )

    def _on_resolution_change(self, idx: int) -> None:
        if 0 <= idx < len(self._resolution_options):
            _label, wh = self._resolution_options[idx]
            if self._primary():
                modules.globals.capture_resolution = wh
                self._lane().capture_resolution = wh
                save_switch_states()
            else:
                self._lane().capture_resolution = wh
            # Pre-translate the static template; append the dynamic size after
            # so the message still participates in localization (update_status
            # only translates whole-string keys).
            update_status(
                _("Capture resolution set (applies on next Live start):")
                + f" {wh[0]}x{wh[1]}"
            )

    def _on_det_size_change(self, idx: int) -> None:
        if 0 <= idx < len(self._det_size_options):
            v = self._det_size_options[idx]
            modules.globals.det_size = v
            reset_face_analyser()
            save_switch_states()
            update_status(
                _("Face detection size set (analyser re-inits on next call):")
                + f" {v}x{v}"
            )

    # ── slot handlers ────────────────────────────────────────────────────

    def set_status(self, text: str) -> None:
        self.statusBar().showMessage(text)
        self.statusBar().setToolTip(text)

    def _on_select_source(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Select a source image"), _RECENT_SOURCE_DIR or "", _IMAGE_FILE_FILTER,
        )
        if path:
            self._load_source(path)

    def _load_source(self, path: str) -> None:
        global _RECENT_SOURCE_DIR
        try:
            pixmap = render_image_preview(path, THUMBNAIL_SIZE)
        except (OSError, ValueError):
            self.set_status(_("Could not read source image"))
            return
        if _PREVIEW is not None:
            _PREVIEW.hide()
        self._set_source_path(path)
        _RECENT_SOURCE_DIR = os.path.dirname(path)
        self.source_label.setPixmap(pixmap)

    def _on_select_target(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Select a target image or video"), _RECENT_TARGET_DIR or "", _MEDIA_FILE_FILTER,
        )
        if path:
            self._load_target(path)

    def _load_target(self, path: str) -> None:
        global _RECENT_TARGET_DIR
        try:
            render = render_video_preview if is_video(path) else render_image_preview
            pixmap = render(path, THUMBNAIL_SIZE)
        except (OSError, ValueError, cv2.error):
            pixmap = None
        if pixmap is None:
            self.set_status(_("Could not read target image or video"))
            return
        if _PREVIEW is not None:
            _PREVIEW.hide()
        self._set_target_path(path)
        _RECENT_TARGET_DIR = os.path.dirname(path)
        self.target_label.setPixmap(pixmap)

    def _on_random_face(self) -> None:
        if _PREVIEW is not None:
            _PREVIEW.hide()
        try:
            response = requests.get(
                "https://thispersondoesnotexist.com/random-person.jpeg",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("image/"):
                raise ValueError(f"expected an image, got {content_type!r}")
            temp_path = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
            staging_path = f"{temp_path}.part"
            # Download into a staging file and validate there. Writing straight
            # to temp_path would destroy the image currently in use whenever a
            # later fetch comes back bad, and content-type alone does not prove
            # the bytes decode.
            try:
                with open(staging_path, "wb") as f:
                    f.write(response.content)
                pixmap = render_image_preview(staging_path, THUMBNAIL_SIZE)
                if imread_unicode(staging_path) is None:
                    raise ValueError("downloaded image could not be decoded")
                os.replace(staging_path, temp_path)
            except Exception:
                try:
                    os.remove(staging_path)
                except OSError:
                    pass
                raise
            if hasattr(self, "_set_source_path"):
                self._set_source_path(temp_path)
            else:
                modules.globals.source_path = temp_path
            self.source_label.setPixmap(pixmap)
        except Exception as exc:
            print(f"Failed to fetch random face: {exc}")

    def _on_swap_paths(self) -> None:
        global _RECENT_SOURCE_DIR, _RECENT_TARGET_DIR
        sp = self._source_path()
        tp = self._target_path()
        if not (sp and tp and is_image(sp) and is_image(tp)):
            return
        self._set_source_path(tp)
        self._set_target_path(sp)
        _RECENT_SOURCE_DIR = os.path.dirname(tp)
        _RECENT_TARGET_DIR = os.path.dirname(sp)
        if _PREVIEW is not None:
            _PREVIEW.hide()
        self.source_label.setPixmap(render_image_preview(tp, THUMBNAIL_SIZE))
        self.target_label.setPixmap(render_image_preview(sp, THUMBNAIL_SIZE))

    def _on_map_faces_toggled(self, value: bool) -> None:
        if self._primary():
            modules.globals.map_faces = value
            self._lane().map_faces = value
            save_switch_states()
        else:
            self._lane().map_faces = value
        if not value:
            close_mapper_window()

    def _on_enhancer_change(self, choice: str) -> None:
        key_map = {
            "None": None,
            "GFPGAN": "face_enhancer",
            "GPEN-512": "face_enhancer_gpen512",
            "GPEN-256": "face_enhancer_gpen256",
        }
        table = modules.globals.fp_ui if self._primary() else self._lane().fp_ui
        for key in ("face_enhancer", "face_enhancer_gpen256", "face_enhancer_gpen512"):
            table[key] = False
        selected = key_map.get(choice)
        if selected:
            table[selected] = True
        if self._primary():
            self._lane().fp_ui = dict(modules.globals.fp_ui)
            save_switch_states()
            preview = _LIVE_PREVIEWS[0] or _WEBCAM_PREVIEW
            if preview is not None and preview.isVisible():
                get_frame_processors_modules(modules.globals.frame_processors)

    def _on_transparency_change(self, value: float) -> None:
        if self is None or getattr(self, "lane_index", 0) == 0:
            modules.globals.opacity = value
            from modules.camera_lane import lane
            lane(0).opacity = value
        else:
            self._lane().opacity = value
        pct = round(value * 100)
        if pct == 0:
            update_status("Transparency set to 0% - Face swapping disabled.")
        elif pct == 100:
            update_status("Transparency set to 100%.")
        else:
            update_status(f"Transparency set to {pct}%")

    def _on_sharpness_change(self, value: float) -> None:
        if self._primary():
            modules.globals.sharpness = value
            self._lane().sharpness = value
        else:
            self._lane().sharpness = value
        update_status(f"Sharpness set to {value:.1f}")

    def _on_forehead_change(self, percent: int) -> None:
        height = (100 - percent) / 100
        if self._primary():
            modules.globals.forehead_height = height
            self._lane().forehead_height = height
            if not self.s_forehead.isSliderDown():
                save_switch_states()
        else:
            self._lane().forehead_height = height

    def _schedule_preview(self) -> None:
        if _PREVIEW is not None and _PREVIEW.isVisible():
            _PREVIEW.refresh_timer.start()

    def _on_mouth_mask_change(self, value: float) -> None:
        if self._primary():
            modules.globals.mouth_mask_size = value
            modules.globals.mouth_mask = value > 0
            self._lane().mouth_mask_size = value
            self._lane().mouth_mask = value > 0
            if value <= 0:
                modules.globals.show_mouth_mask_box = False
                self._lane().show_mouth_mask_box = False
        else:
            self._lane().mouth_mask_size = value
            self._lane().mouth_mask = value > 0
            if value <= 0:
                self._lane().show_mouth_mask_box = False

    def _on_mouth_mask_pressed(self) -> None:
        size = modules.globals.mouth_mask_size if self._primary() else self._lane().mouth_mask_size
        if size > 0:
            if self._primary():
                modules.globals.show_mouth_mask_box = True
            self._lane().show_mouth_mask_box = True

    def _on_mouth_mask_released(self) -> None:
        if self._primary():
            modules.globals.show_mouth_mask_box = False
        self._lane().show_mouth_mask_box = False
        self._schedule_preview()

    def _on_start(self) -> None:
        if _MAPPER is not None and _MAPPER.isVisible():
            update_status("Please complete pop-up or close it.")
            return
        if not self._primary():
            modules.globals.source_path = self._source_path()
            modules.globals.target_path = self._target_path()
            modules.globals.map_faces = self._lane().map_faces
        if modules.globals.map_faces:
            modules.globals.source_target_map = []
            if is_image(modules.globals.target_path):
                update_status("Getting unique faces")
                get_unique_faces_from_target_image()
            elif is_video(modules.globals.target_path):
                update_status("Getting unique faces")
                get_unique_faces_from_target_video()
            if modules.globals.source_target_map:
                _open_mapper_dialog(self._start_cb, modules.globals.source_target_map)
            else:
                update_status("No faces found in target")
        else:
            self._select_output_and_start()

    def _select_output_and_start(self) -> None:
        global _RECENT_OUTPUT_DIR
        if is_image(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self, _("save image output file"),
                os.path.join(_RECENT_OUTPUT_DIR or "", "output.png"),
                _IMAGE_FILE_FILTER,
            )
        elif is_video(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self, _("save video output file"),
                os.path.join(_RECENT_OUTPUT_DIR or "", "output.mp4"),
                _VIDEO_FILE_FILTER,
            )
        else:
            return
        if path:
            modules.globals.output_path = path
            _RECENT_OUTPUT_DIR = os.path.dirname(path)
            self._start_cb()

    def _on_toggle_preview(self) -> None:
        if _PREVIEW is None:
            return
        if _PREVIEW.isVisible():
            _PREVIEW.hide()
        elif self._source_path() and self._target_path():
            if not self._primary():
                modules.globals.source_path = self._source_path()
                modules.globals.target_path = self._target_path()
            _PREVIEW.init_for_target()
            _PREVIEW.refresh_frame(0)
            _PREVIEW.show()

    def _on_live(self) -> None:
        idx = self.cb_camera.currentIndex()
        if idx < 0 or idx >= len(self._camera_indices):
            self.set_status(_("No camera available"))
            return
        camera_index = self._camera_indices[idx]
        if camera_index in _cameras_taken_by_others(self.lane_index):
            self.set_status(_("That camera is already used by another camera window"))
            return
        if _LIVE_PREVIEWS[self.lane_index] is not None:
            _LIVE_PREVIEWS[self.lane_index].raise_()
            return
        if _LIVE_MAPPER is not None and _LIVE_MAPPER.isVisible():
            update_status("Source x Target Mapper is already open.")
            _LIVE_MAPPER.raise_()
            return
        source_path = self._source_path()
        map_faces = modules.globals.map_faces if self._primary() else self._lane().map_faces
        multi = int(getattr(modules.globals, "camera_count", 1)) > 1
        if not map_faces or multi or not self._primary():
            if source_path is None:
                self.set_status(_("Please select a source image first"))
                return
            if getattr(self, "_live_starting", False):
                return
            if self._primary():
                from modules.camera_lane import sync_from_globals
                sync_from_globals(self._lane())
            self._live_starting = True
            self.btn_live.setEnabled(False)
            self.set_status(_("Starting live..."))
            worker = _LiveStartWorker(camera_index, self._lane())
            self._live_start_worker = worker
            worker.started_ok.connect(
                lambda capturer, index=camera_index: self._live_camera_ready(index, capturer)
            )
            worker.failed.connect(self._live_start_failed)
            worker.start()
        else:
            modules.globals.source_target_map = []
            _open_live_mapper_dialog(camera_index, modules.globals.source_target_map)

    def _live_camera_ready(self, camera_index: int, capturer) -> None:
        self._live_starting = False
        self._live_start_worker = None
        self.btn_live.setEnabled(True)
        if capturer is None:
            self.set_status(_("Failed to start camera"))
            return
        _open_lane_preview(self.lane_index, camera_index, capturer=capturer)

    def _live_start_failed(self, message: str) -> None:
        self._live_starting = False
        self._live_start_worker = None
        self.btn_live.setEnabled(True)
        self.set_status(message)

    def closeEvent(self, event):
        if not self._primary():
            preview = _LIVE_PREVIEWS[self.lane_index]
            if preview is not None:
                preview.close()
            _CAMERA_WINDOWS[self.lane_index] = None
            event.accept()
            return
        # Treat OS-level close as Destroy click
        self._destroy_cb()
        event.accept()


# ─── preview window (still-image / video scrub) ──────────────────────────


class PreviewWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("preview")
        self.setWindowTitle(_("Preview"))
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._image_label, 1)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.valueChanged.connect(self.refresh_frame)
        layout.addWidget(self._slider)
        # Coalesce slider drags so file inference only runs after a pause.
        self.refresh_timer = QTimer(self, interval=150, singleShot=True)
        self.refresh_timer.timeout.connect(self._refresh_visible_frame)

    def _refresh_visible_frame(self) -> None:
        if self.isVisible():
            self.refresh_frame(self._slider.value())

    def init_for_target(self) -> None:
        if is_image(modules.globals.target_path):
            self._slider.hide()
        elif is_video(modules.globals.target_path):
            total = get_video_frame_total(modules.globals.target_path)
            self._slider.setRange(0, max(0, total - 1))
            self._slider.setValue(0)
            self._slider.show()

    def refresh_frame(self, frame_number: int = 0) -> None:
        self.refresh_timer.stop()
        if not (modules.globals.source_path and modules.globals.target_path):
            return
        update_status("Processing...")
        if is_image(modules.globals.target_path):
            temp_frame = imread_unicode(modules.globals.target_path)
        else:
            # The scrubber is zero-based and get_video_frame is one-based.
            temp_frame = get_video_frame(modules.globals.target_path, frame_number + 1)
        if temp_frame is None:
            update_status("Could not read target frame")
            return
        if modules.globals.nsfw_filter and check_and_ignore_nsfw(temp_frame):
            return
        source_frame = imread_unicode(modules.globals.source_path)
        if source_frame is None:
            update_status(
                f"Could not read source image: {modules.globals.source_path}"
            )
            return
        from modules.processors.frame.core import get_frame_processors_modules as _gfpm
        for fp in _gfpm(modules.globals.frame_processors):
            temp_frame = fp.process_frame(get_one_face(source_frame), temp_frame)
        # Fit to current widget size while preserving aspect ratio.
        h, w = temp_frame.shape[:2]
        bound_w = min(PREVIEW_MAX_WIDTH, max(self.width(), PREVIEW_DEFAULT_WIDTH))
        bound_h = min(PREVIEW_MAX_HEIGHT, max(self.height(), PREVIEW_DEFAULT_HEIGHT))
        ratio = min(bound_w / w, bound_h / h)
        new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
        temp_frame = cv2.resize(temp_frame, new_size, interpolation=cv2.INTER_LANCZOS4)
        self._image_label.setPixmap(_bgr_to_qpixmap(temp_frame))
        update_status("Processing succeed!")


# ─── webcam preview window ───────────────────────────────────────────────


class _LiveStartWorker(QThread):
    """Load the live models and open the camera off the UI thread.

    Doing that work in the Live click froze the window long enough for the
    desktop to mark it as not responding.
    """

    started_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, camera_index: int, lane):
        super().__init__()
        self.camera_index = camera_index
        self.lane = lane

    def run(self) -> None:
        capturer = None
        try:
            from modules.face_analyser import get_face_analyser
            from modules.processors.frame.face_swapper import get_face_swapper
            get_face_analyser()
            get_face_swapper()
            req_w, req_h = self.lane.capture_resolution
            already_live = any(preview is not None for preview in _LIVE_PREVIEWS)
            capturer = VideoCapturer(self.camera_index)
            if not capturer.start(req_w, req_h, 60, measure_fps=not already_live):
                self.failed.emit("Failed to start camera")
                return
            print(
                f"[webcam] Camera running at {capturer.actual_width}x"
                f"{capturer.actual_height}@{capturer.actual_fps:.0f}fps",
                flush=True,
            )
            self.started_ok.emit(capturer)
        except Exception as exc:
            if capturer is not None:
                try:
                    capturer.release()
                except Exception:
                    pass
            self.failed.emit(f"Could not start live: {exc}")


class _CaptureWorker(QThread):
    """Reads frames from the camera into a bounded queue. Drops on overflow."""

    def __init__(self, cap, capture_queue: queue.Queue, stop_event: threading.Event):
        super().__init__()
        self._cap = cap
        self._queue = capture_queue
        self._stop = stop_event

    def run(self) -> None:
        misses = 0
        while not self._stop.is_set():
            ret, frame = self._cap.read()
            # One missed frame used to close the Live window. Keep the preview
            # and reopen the camera if the miss persists.
            if not ret or frame is None:
                misses += 1
                if misses < 15:
                    if self._stop.wait(0.05):
                        break
                    continue
                restart = getattr(self._cap, "restart", None)
                if restart is None or not restart():
                    self._stop.set()
                    break
                misses = 0
                continue
            misses = 0
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(frame)
                except queue.Full:
                    pass


def _follow_face(previous_gray: np.ndarray | None, frame: Frame, face) -> np.ndarray | None:
    """Move a cached face onto ``frame`` with sparse optical flow.

    Detection runs every other frame. Without this, a fast turn leaves the
    blend on the old head position and then pops it across, which reads as
    flicker.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kps = getattr(face, "kps", None)
    if previous_gray is None or previous_gray.shape != gray.shape or kps is None:
        return gray
    kps = np.asarray(kps, dtype=np.float32).reshape(-1, 2)
    if kps.shape[0] < 5:
        return gray
    landmarks = getattr(face, "landmark_2d_106", None)
    if isinstance(landmarks, np.ndarray) and landmarks.shape[0] >= 5:
        landmarks = landmarks.astype(np.float32).reshape(-1, 2)
    else:
        landmarks = None
    previous = kps if landmarks is None else np.vstack((kps, landmarks))
    moved, status, _err = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        gray,
        previous.reshape(-1, 1, 2),
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03),
    )
    if moved is None or status is None:
        return gray
    moved = moved.reshape(-1, 2)
    good = status.reshape(-1).astype(bool)
    if int(good[: kps.shape[0]].sum()) < 3:
        return gray
    face.kps = np.where(good[: kps.shape[0], None], moved[: kps.shape[0]], kps)
    if landmarks is not None:
        mark_good = good[kps.shape[0]:]
        face.landmark_2d_106 = np.where(mark_good[:, None], moved[kps.shape[0]:], landmarks)
    shift = np.median(moved[good] - previous[good], axis=0)
    bbox = getattr(face, "bbox", None)
    if isinstance(bbox, np.ndarray) and bbox.shape[0] >= 4:
        face.bbox = np.asarray(bbox, dtype=np.float32) + np.array(
            [shift[0], shift[1], shift[0], shift[1]], dtype=np.float32
        )
    return gray


class _PoseStabilizer:
    """Keep a still face from shimmering.

    The detector rewrites the eyes and the mouth by a pixel or two on every
    pass. That is enough to make the swap and the lip edge flicker while the
    person is not moving. Small motion is damped. A real head turn is followed.
    """

    def __init__(self) -> None:
        self.kps = None
        self.landmarks = None

    def reset(self) -> None:
        self.kps = None
        self.landmarks = None

    def apply(self, face) -> None:
        kps = getattr(face, "kps", None)
        if not isinstance(kps, np.ndarray) or kps.shape[0] < 5:
            return
        kps = np.asarray(kps, dtype=np.float32).reshape(-1, 2)
        if self.kps is None or self.kps.shape != kps.shape:
            self._snap(face, kps)
            return
        delta = float(np.median(np.linalg.norm(kps - self.kps, axis=1)))
        if delta > 30.0:
            self._snap(face, kps)
            return
        if delta < 1.0:
            alpha = 0.12
        elif delta < 4.0:
            alpha = 0.4
        else:
            alpha = 0.75
        self.kps = (1.0 - alpha) * self.kps + alpha * kps
        face.kps = self.kps.copy()
        self._blend_landmarks(face, alpha)
        shift = np.median(self.kps - kps, axis=0)
        bbox = getattr(face, "bbox", None)
        if isinstance(bbox, np.ndarray) and bbox.shape[0] >= 4:
            face.bbox = np.asarray(bbox, dtype=np.float32) + np.array(
                [shift[0], shift[1], shift[0], shift[1]], dtype=np.float32
            )

    def _snap(self, face, kps: np.ndarray) -> None:
        self.kps = kps.copy()
        face.kps = self.kps.copy()
        landmarks = getattr(face, "landmark_2d_106", None)
        if isinstance(landmarks, np.ndarray) and landmarks.shape[0] >= 106:
            self.landmarks = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2).copy()
            face.landmark_2d_106 = self.landmarks.copy()
        else:
            self.landmarks = None

    def _blend_landmarks(self, face, alpha: float) -> None:
        landmarks = getattr(face, "landmark_2d_106", None)
        if not isinstance(landmarks, np.ndarray) or landmarks.shape[0] < 106:
            return
        landmarks = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
        if self.landmarks is None or self.landmarks.shape != landmarks.shape:
            self.landmarks = landmarks.copy()
        else:
            self.landmarks = (1.0 - alpha) * self.landmarks + alpha * landmarks
        face.landmark_2d_106 = self.landmarks.copy()


class _ProcessingWorker(QThread):
    """Pulls raw frames, runs detect/swap/enhance, pushes processed frames."""

    def __init__(
        self,
        capture_queue,
        processed_queue,
        stop_event,
        camera_fps: float,
        source_path: str | None = None,
        follow_global_source: bool = True,
        lane=None,
    ):
        super().__init__()
        self._cq = capture_queue
        self._pq = processed_queue
        self._stop = stop_event
        self._fps = camera_fps
        self.source_path = source_path
        self.follow_global_source = follow_global_source
        self.lane = lane

    def run(self) -> None:
        frame_processors = get_frame_processors_modules(modules.globals.frame_processors)
        async_swapper = None
        face_lost_at = None
        source_image = None
        last_source_path = None
        reported_source_error = None
        prev_time = time.time()
        fps_update_interval = 0.5
        frame_count = 0
        fps = 0.0
        det_count = 0
        cached_target_face = None
        cached_many_faces = None
        det_interval = max(1, round(self._fps * 0.08))
        last_swapped = None
        track_gray = None
        det_misses = 0
        pose_stabilizer = _PoseStabilizer()
        from modules.camera_lane import bind, fp_enabled, reset, value

        while not self._stop.is_set():
            try:
                frame = self._cq.get(timeout=0.05)
            except queue.Empty:
                continue

            token = bind(self.lane) if self.lane is not None else None
            try:
                epoch = int(getattr(modules.globals, "swap_epoch", 0))
                if epoch != getattr(self, "_swap_epoch", 0):
                    self._swap_epoch = epoch
                    last_swapped = None
                    if async_swapper is not None:
                        async_swapper.clear()

                temp_frame = frame
                if value("live_mirror", False):
                    temp_frame = gpu_flip(temp_frame, 1)
                from modules.processors.frame.occluder import hand_overlaps, prepare
                # Shared models lock only for their own inference. Capture,
                # tracking, and paste stay free so a second camera does not
                # wait for the whole previous frame.
                prepare(temp_frame)

                map_faces = bool(value("map_faces", False)) and self.lane is None
                if self.lane is not None and self.lane.index == 0:
                    map_faces = bool(modules.globals.map_faces) and int(getattr(modules.globals, "camera_count", 1)) == 1
                if not map_faces:
                    if self.lane is not None:
                        source_path = self.lane.source_path
                    elif self.follow_global_source:
                        source_path = modules.globals.source_path
                    else:
                        source_path = self.source_path
                    many_faces = bool(value("many_faces", False))
                    if not source_path:
                        # Clearing the selection also invalidates cached and
                        # in-flight swaps before processing another frame.
                        source_image = None
                        last_source_path = None
                        reported_source_error = None
                        last_swapped = None
                        if async_swapper is not None:
                            async_swapper.clear()
                    elif source_path != last_source_path:
                        source_frame = imread_unicode(source_path)
                        if source_frame is None:
                            # Clear the cached path along with the image. It keeps
                            # a source that is only transiently unreadable (still
                            # being written, on a volume that just went away) from
                            # being given up on, and it keeps a bad pick from
                            # sticking: with the path cached, A -> unreadable B -> A
                            # never reloaded A, so swapping stayed off. Retrying
                            # every frame is cheap; the message is reported once per
                            # path so it cannot flood the status line.
                            source_image = None
                            last_source_path = None
                            if reported_source_error != source_path:
                                reported_source_error = source_path
                                update_status(
                                    f"Could not read source image: {source_path}"
                                )
                        else:
                            last_source_path = source_path
                            reported_source_error = None
                            source_image = get_one_face(source_frame)

                    det_count += 1
                    if det_count % det_interval == 0:
                        if many_faces:
                            cached_target_face = None
                            cached_many_faces = detect_many_faces_fast(temp_frame)
                            track_gray = cv2.cvtColor(temp_frame, cv2.COLOR_BGR2GRAY)
                        else:
                            found = detect_one_face_fast(temp_frame)
                            if found is not None:
                                cached_target_face = found
                                det_misses = 0
                                track_gray = cv2.cvtColor(temp_frame, cv2.COLOR_BGR2GRAY)
                            elif (
                                cached_target_face is not None
                                and getattr(cached_target_face, "kps", None) is not None
                                and hand_overlaps(cached_target_face)
                                and det_misses < 20
                            ):
                                # The hand is covering the face, so the detector
                                # dropped it. Keep following that face. A normal
                                # head turn with no hand still drops immediately.
                                det_misses += 1
                                track_gray = _follow_face(track_gray, temp_frame, cached_target_face)
                            else:
                                cached_target_face = None
                                det_misses = 0
                                track_gray = cv2.cvtColor(temp_frame, cv2.COLOR_BGR2GRAY)
                            cached_many_faces = None
                    elif cached_target_face is not None and not many_faces:
                        track_gray = _follow_face(track_gray, temp_frame, cached_target_face)

                    cached_faces = None
                    if cached_many_faces:
                        cached_faces = cached_many_faces
                    elif cached_target_face is not None:
                        cached_faces = [cached_target_face]
                    swapped_now = False

                    # The jaw-shaped blend needs the 106-point outline. Fast
                    # detection only returns the box and five points.
                    if cached_faces:
                        ensure_landmarks(temp_frame, cached_faces)
                    if cached_target_face is not None and not many_faces:
                        pose_stabilizer.apply(cached_target_face)
                    else:
                        pose_stabilizer.reset()

                    for fp in frame_processors:
                        if fp.NAME == "DLC.FACE-ENHANCER":
                            if fp_enabled("face_enhancer"):
                                temp_frame = fp.process_frame(
                                    None, temp_frame, detected_faces=cached_faces
                                )
                        elif fp.NAME == "DLC.FACE-ENHANCER-GPEN256":
                            if fp_enabled("face_enhancer_gpen256"):
                                temp_frame = fp.process_frame(
                                    None, temp_frame, detected_faces=cached_faces
                                )
                        elif fp.NAME == "DLC.FACE-ENHANCER-GPEN512":
                            if fp_enabled("face_enhancer_gpen512"):
                                temp_frame = fp.process_frame(
                                    None, temp_frame, detected_faces=cached_faces
                                )
                        elif fp.NAME == "DLC.FACE-SWAPPER":
                            swapped_bboxes = []
                            if many_faces and cached_many_faces:
                                result = temp_frame.copy()
                                many_ok = source_image is not None
                                for t_face in cached_many_faces:
                                    try:
                                        swapped = fp.swap_face(
                                            source_image, t_face, result, strict=True
                                        )
                                    except TypeError:
                                        swapped = fp.swap_face(source_image, t_face, result)
                                    if swapped is None:
                                        many_ok = False
                                        break
                                    result = swapped
                                    if hasattr(t_face, "bbox") and t_face.bbox is not None:
                                        swapped_bboxes.append(t_face.bbox.astype(int))
                                if many_ok:
                                    temp_frame = result
                                    swapped_now = True
                            elif cached_target_face is not None:
                                use_async = (
                                    bool(value("live_async_swap", False))
                                    and int(getattr(modules.globals, "camera_count", 1)) == 1
                                )
                                if use_async:
                                    if async_swapper is None:
                                        async_swapper = fp.AsyncLiveSwapper()
                                    temp_frame = async_swapper.swap(
                                        source_image, cached_target_face, temp_frame
                                    )
                                    swapped_now = (
                                        source_image is not None
                                        and getattr(async_swapper, "_result", None) is not None
                                    )
                                else:
                                    try:
                                        swapped = fp.swap_face(
                                            source_image, cached_target_face, temp_frame, strict=True
                                        )
                                    except TypeError:
                                        swapped = fp.swap_face(
                                            source_image, cached_target_face, temp_frame
                                        )
                                        temp_frame = swapped
                                        swapped_now = source_image is not None
                                    else:
                                        if swapped is not None:
                                            temp_frame = swapped
                                            swapped_now = source_image is not None
                                if (
                                    hasattr(cached_target_face, "bbox")
                                    and cached_target_face.bbox is not None
                                ):
                                    swapped_bboxes.append(cached_target_face.bbox.astype(int))
                            temp_frame = fp.apply_post_processing(temp_frame, swapped_bboxes)
                        else:
                            temp_frame = fp.process_frame(source_image, temp_frame)

                    # Once the face has been gone for a while, or async swap is
                    # switched off, the last async result is stale.
                    if cached_target_face is not None:
                        face_lost_at = None
                    elif face_lost_at is None:
                        face_lost_at = time.monotonic()
                    if async_swapper is not None and (
                        not (
                            bool(value("live_async_swap", False))
                            and int(getattr(modules.globals, "camera_count", 1)) == 1
                        )
                        or (
                            face_lost_at is not None
                            and time.monotonic() - face_lost_at > ASYNC_SWAP_FACE_LOSS_GRACE_S
                        )
                    ):
                        async_swapper.clear()
                    if swapped_now and value("opacity", 1.0) > 0:
                        last_swapped = temp_frame.copy()
                    elif (
                        source_image is not None
                        and value("opacity", 1.0) > 0
                        and last_swapped is not None
                        and last_swapped.shape == temp_frame.shape
                        and last_swapped.dtype == temp_frame.dtype
                    ):
                        # Detection missed or the swap failed. Keep the last
                        # swapped picture so the real face does not appear.
                        temp_frame = last_swapped
                else:
                    modules.globals.target_path = None
                    # Single-face state goes stale while map-faces runs: resume
                    # from a fresh detection and a fresh async result.
                    cached_target_face = None
                    cached_many_faces = None
                    if async_swapper is not None:
                        async_swapper.clear()
                    for fp in frame_processors:
                        if fp.NAME == "DLC.FACE-ENHANCER":
                            if fp_enabled("face_enhancer"):
                                temp_frame = fp.process_frame_v2(temp_frame)
                        elif fp.NAME in ("DLC.FACE-ENHANCER-GPEN256", "DLC.FACE-ENHANCER-GPEN512"):
                            fp_key = fp.NAME.split(".")[-1].lower().replace("-", "_")
                            if fp_enabled(fp_key):
                                temp_frame = fp.process_frame_v2(temp_frame)
                        else:
                            temp_frame = fp.process_frame_v2(temp_frame)

                current_time = time.time()
                frame_count += 1
                if current_time - prev_time >= fps_update_interval:
                    fps = frame_count / (current_time - prev_time)
                    frame_count = 0
                    prev_time = current_time

                if value("show_fps", False):
                    cv2.putText(
                        temp_frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
                    )
            finally:
                if token is not None:
                    reset(token)

            try:
                self._pq.put_nowait(temp_frame)
            except queue.Full:
                try:
                    self._pq.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._pq.put_nowait(temp_frame)
                except queue.Full:
                    pass

        if async_swapper is not None:
            async_swapper.close()


def _monitor_qscreen():
    """The desktop monitor. GUI windows stay here, not on a laptop output."""
    app = QApplication.instance()
    if app is None:
        return None
    from modules.hdmi_output import monitor_output
    name = monitor_output()
    if name:
        for screen in app.screens():
            if screen.name() == name:
                return screen
    return app.primaryScreen()


def _laptop_screen(slot: int):
    """Use the HDMI or free DisplayPort assigned to this camera."""
    app = QApplication.instance()
    if app is None:
        return None
    from modules.hdmi_output import laptop_feed_slot, monitor_output
    chosen = laptop_feed_slot(slot)
    if chosen is None:
        return None
    prefix, index = chosen
    monitor = monitor_output()
    screens = sorted(
        (
            screen for screen in app.screens()
            if screen.name().upper().startswith(prefix) and screen.name() != monitor
        ),
        key=lambda screen: screen.name(),
    )
    if 0 <= index < len(screens):
        return screens[index]
    return None


class HdmiFeedWindow(QWidget):
    """Borderless picture that fills one laptop output and nothing else."""

    def __init__(self, output: str = "HDMI", slot: int | None = None, lane=None):
        super().__init__()
        if slot is None:
            slot = 0 if str(output).upper().startswith("HDMI") else 1
        self._slot = slot
        self._lane = lane
        self._output = "HDMI" if slot == 0 else "DP"
        from modules.hdmi_output import laptop_feed_slot
        chosen = laptop_feed_slot(slot)
        if chosen is not None:
            self._output = chosen[0]
        self.setWindowTitle(f"Deep-Live-Cam Camera {slot + 1}")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.X11BypassWindowManagerHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setStyleSheet("background: black;")
        self.setCursor(Qt.CursorShape.BlankCursor)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setScaledContents(True)
        self._image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image_label.setStyleSheet("background: black;")
        self._image_label.setCursor(Qt.CursorShape.BlankCursor)
        layout.addWidget(self._image_label)
        self._output_size = (1920, 1080)
        self._screen_key = None
        self._announced = False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._place)
        self._timer.start(1000)
        self._place()

    def show_frame(self, bgr_frame: np.ndarray) -> None:
        enabled = modules.globals.hdmi_output if self._lane is None else self._lane.laptop_output
        if self._lane is not None and self._lane.index == 0:
            enabled = modules.globals.hdmi_output
        if not enabled:
            self.hide()
            return
        if not self.isVisible():
            self._place()
        if not self.isVisible():
            return
        from modules.hdmi_output import frame_for_output
        out_w, out_h = self._output_size
        fitted = frame_for_output(bgr_frame, out_w, out_h)
        self._image_label.setPixmap(_bgr_to_qpixmap(fitted))

    def _place(self) -> None:
        enabled = modules.globals.hdmi_output if self._lane is None else self._lane.laptop_output
        if self._lane is not None and self._lane.index == 0:
            enabled = modules.globals.hdmi_output
        if not enabled:
            self.hide()
            if not self._announced:
                self._announced = True
                print(f"[camera {self._slot + 1}] laptop output is off", flush=True)
            return
        from modules.hdmi_output import ensure_laptop_feed, laptop_feed_slot
        ensure_laptop_feed(self._slot)
        chosen = laptop_feed_slot(self._slot)
        if chosen is not None:
            self._output = chosen[0]
        screen = _laptop_screen(self._slot)
        if screen is None:
            self.hide()
            if not self._announced:
                self._announced = True
                if chosen is not None and chosen[0] == "HDMI":
                    print("[hdmi] waiting for the capture card on the HDMI port", flush=True)
                    update_status(
                        "Plug this PC's HDMI into the capture card. The laptop will see that card as the camera."
                    )
                else:
                    print(
                        f"[displayport] waiting for camera {self._slot + 1} on a free DisplayPort",
                        flush=True,
                    )
                    update_status(
                        f"Plug camera {self._slot + 1} into a free DisplayPort with a DisplayPort-to-HDMI cable."
                    )
            return
        geo = screen.geometry()
        key = (screen.name(), geo.x(), geo.y(), geo.width(), geo.height())
        self._output_size = (max(2, geo.width()), max(2, geo.height()))
        if key == self._screen_key and self.isVisible() and self.geometry() == geo:
            self.raise_()
            return
        self._screen_key = key
        self._announced = False
        self.winId()
        handle = self.windowHandle()
        if handle is not None:
            handle.setScreen(screen)
        # Exact pixels of the HDMI picture. Fullscreen can leave a gap, and
        # the capture card then shows the video inside empty space.
        self.setGeometry(geo)
        self.show()
        self.raise_()
        label = "displayport" if self._output == "DP" else "hdmi"
        print(
            f"[{label}] live video fills {screen.name()} {geo.width()}x{geo.height()}",
            flush=True,
        )
        update_status(
            "Live video is on the laptop output. On the laptop, choose the capture card as the camera."
        )

    def closeEvent(self, event) -> None:
        timer = getattr(self, "_timer", None)
        if timer is not None:
            timer.stop()
        event.accept()


class WebcamPreviewWindow(QWidget):
    def __init__(
        self,
        camera_index: int,
        source_path: str | None = None,
        follow_global_source: bool = True,
        output: str = "HDMI",
        publish_virtual: bool = True,
        title: str = "Live Preview",
        lane=None,
        slot: int = 0,
        capturer=None,
    ):
        super().__init__()
        self.setObjectName("preview")
        self.setWindowTitle(title)
        self._publish_virtual = publish_virtual
        self._output = output
        self._lane = lane
        self._slot = slot
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._image_label, 1)

        if capturer is None:
            self._cap = VideoCapturer(camera_index)
            if lane is not None:
                req_w, req_h = lane.capture_resolution
            else:
                req_w, req_h = modules.globals.capture_resolution
            already_live = any(preview is not None for preview in _LIVE_PREVIEWS)
            if not self._cap.start(req_w, req_h, 60, measure_fps=not already_live):
                update_status("Failed to start camera")
                QTimer.singleShot(0, self.close)
                return
        else:
            self._cap = capturer

        camera_fps = self._cap.actual_fps
        print(
            f"[webcam] Camera running at {self._cap.actual_width}x"
            f"{self._cap.actual_height}@{camera_fps:.0f}fps"
        )

        self._capture_queue: queue.Queue = queue.Queue(maxsize=2)
        self._processed_queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()

        self._capture_worker = _CaptureWorker(
            self._cap, self._capture_queue, self._stop_event
        )
        self._processing_worker = _ProcessingWorker(
            self._capture_queue,
            self._processed_queue,
            self._stop_event,
            camera_fps,
            source_path=source_path,
            follow_global_source=follow_global_source,
            lane=lane,
        )
        self._capture_worker.start()
        self._processing_worker.start()
        self._hdmi = HdmiFeedWindow(output, slot=slot, lane=lane)

        # Poll at ~2x camera fps so we never block but also don't burn CPU.
        poll_ms = max(1, min(16, int(500 / max(camera_fps, 1))))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(poll_ms)

    def _tick(self) -> None:
        if self._stop_event.is_set():
            self.close()
            return
        try:
            bgr_frame = self._processed_queue.get_nowait()
        except queue.Empty:
            return
        if self._publish_virtual:
            from modules.virtual_cam import publish
            publish(bgr_frame)
        hdmi = getattr(self, "_hdmi", None)
        if hdmi is not None:
            hdmi.show_frame(bgr_frame)
        bgr_frame = fit_image_to_size(bgr_frame, self.width(), self.height())
        self._image_label.setPixmap(_bgr_to_qpixmap(bgr_frame))

    def closeEvent(self, event) -> None:
        # __init__ can bail out before these exist (e.g. the camera fails to open),
        # and closeEvent still runs.
        hdmi = getattr(self, "_hdmi", None)
        if hdmi is not None:
            hdmi.close()
            self._hdmi = None
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        timer = getattr(self, "_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        # Shutdown has to actually complete. Qt aborts the process when a
        # running QThread is destroyed, and holding a straggler in a module
        # global only moves that abort to interpreter exit. Both loops re-check
        # the stop flag between bounded operations (a camera read, a 50ms queue
        # get, one inference), so waiting terminates; a first-time model load
        # is simply slow, which is what the grace period absorbs quietly.
        for name in ("_capture_worker", "_processing_worker"):
            worker = getattr(self, name, None)
            if worker is None:
                continue
            if not worker.wait(WORKER_SHUTDOWN_GRACE_MS):
                print(
                    f"[webcam] still waiting for {name[1:]} to stop...",
                    flush=True,
                )
                worker.wait()
        # Only now: releasing the capture while the capture thread could still
        # be inside cap.read() is not safe.
        # Closing camera 2 must not tear down the virtual camera while
        # camera 1 is still feeding a live call.
        if self._publish_virtual and not _other_live_preview_running(self):
            from modules.virtual_cam import close as close_virtual_cam
            close_virtual_cam()
        cap = getattr(self, "_cap", None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        global _WEBCAM_PREVIEW
        if _WEBCAM_PREVIEW is self:
            _WEBCAM_PREVIEW = None
        slot = getattr(self, "_slot", 0)
        if 0 <= slot < len(_LIVE_PREVIEWS) and _LIVE_PREVIEWS[slot] is self:
            _LIVE_PREVIEWS[slot] = None
        event.accept()


def _cameras_taken_by_others(lane_index: int) -> set:
    taken = set()
    count = int(getattr(modules.globals, "camera_count", 1))
    for index in range(count):
        if index == lane_index:
            continue
        window = _CAMERA_WINDOWS[index]
        if window is None:
            continue
        combo = getattr(window, "cb_camera", None)
        indices = getattr(window, "_camera_indices", None)
        if combo is None or not indices:
            continue
        choice = combo.currentIndex()
        if 0 <= choice < len(indices):
            taken.add(indices[choice])
    return taken


def _sync_camera_choices() -> None:
    count = int(getattr(modules.globals, "camera_count", 1))
    for index in range(count):
        window = _CAMERA_WINDOWS[index]
        if window is None or not getattr(window, "_camera_indices", None):
            continue
        taken = _cameras_taken_by_others(index)
        combo = window.cb_camera
        current = combo.currentIndex()
        free = [
            choice for choice, camera in enumerate(window._camera_indices)
            if camera not in taken
        ]
        if 0 <= current < len(window._camera_indices) and window._camera_indices[current] in taken:
            combo.blockSignals(True)
            combo.setCurrentIndex(free[0] if free else -1)
            combo.blockSignals(False)
        elif not free:
            combo.blockSignals(True)
            combo.setCurrentIndex(-1)
            combo.blockSignals(False)
        window.btn_live.setEnabled(bool(free))
        _mark_taken_cameras(window)


def _mark_taken_cameras(window: MainWindow) -> None:
    """A camera chosen in one window stays visible, but cannot be picked again."""
    combo = getattr(window, "cb_camera", None)
    indices = getattr(window, "_camera_indices", None)
    if combo is None or not indices:
        return
    taken = _cameras_taken_by_others(window.lane_index)
    model = combo.model()
    current = combo.currentIndex()
    for row, camera in enumerate(indices):
        item = model.item(row)
        if item is None:
            continue
        item.setEnabled(camera not in taken or row == current)


def _apply_camera_count(count: int) -> None:
    count = count if count in (1, 2, 3) else 1
    modules.globals.camera_count = count
    save_switch_states()
    start_cb = getattr(_MAIN, "_start_cb", lambda: None)
    destroy_cb = getattr(_MAIN, "_destroy_cb", lambda: None)
    for index in range(1, count):
        if _CAMERA_WINDOWS[index] is None:
            window = MainWindow(start_cb, destroy_cb, lane_index=index)
            _CAMERA_WINDOWS[index] = window
            window.show()
            _place_camera_window(window, index)
            window._refresh_cameras()
    for index in range(count, 3):
        preview = _LIVE_PREVIEWS[index]
        if preview is not None:
            preview.close()
        window = _CAMERA_WINDOWS[index]
        if window is not None:
            window.close()
            _CAMERA_WINDOWS[index] = None
    if _MAIN is not None and hasattr(_MAIN, "cb_camera_count"):
        _MAIN.cb_camera_count.blockSignals(True)
        _MAIN.cb_camera_count.setCurrentText(str(count))
        _MAIN.cb_camera_count.blockSignals(False)
    _sync_camera_choices()


def _place_camera_window(window: MainWindow, index: int) -> None:
    monitor = _monitor_qscreen()
    screen = monitor.availableGeometry() if monitor is not None else None
    if screen is None:
        return
    x = screen.x() + 24 + index * (ROOT_WIDTH + 12)
    y = screen.y() + 24
    window.move(x, y)


def _other_live_preview_running(current) -> bool:
    for preview in _LIVE_PREVIEWS:
        if preview is not None and preview is not current:
            return True
    return _WEBCAM_PREVIEW is not None and _WEBCAM_PREVIEW is not current


def _open_webcam_preview(camera_index: int) -> None:
    _open_lane_preview(0, camera_index)


def _open_lane_preview(lane_index: int, camera_index: int, capturer=None) -> None:
    global _WEBCAM_PREVIEW
    from modules.camera_lane import lane, sync_from_globals
    from modules.hdmi_output import laptop_feed_slot
    previous = _LIVE_PREVIEWS[lane_index]
    if previous is not None:
        previous.close()
    camera_lane = lane(lane_index)
    if lane_index == 0:
        sync_from_globals(camera_lane)
    multi = int(getattr(modules.globals, "camera_count", 1)) > 1
    if multi:
        camera_lane.laptop_output = True
        window = _CAMERA_WINDOWS[lane_index]
        switch = getattr(window, "sw_hdmi", None) if window is not None else None
        if switch is not None and not switch.isChecked():
            switch.blockSignals(True)
            switch.setChecked(True)
            switch.blockSignals(False)
        if lane_index == 0:
            modules.globals.hdmi_output = True
    preview = WebcamPreviewWindow(
        camera_index,
        source_path=camera_lane.source_path,
        follow_global_source=lane_index == 0,
        output="HDMI" if (laptop_feed_slot(lane_index) or ("HDMI", 0))[0] == "HDMI" else "DP",
        publish_virtual=not multi and lane_index == 0,
        title=f"Camera {lane_index + 1}",
        lane=camera_lane,
        slot=lane_index,
        capturer=capturer,
    )
    if getattr(preview, "_processing_worker", None) is None:
        update_status(f"Could not start camera {lane_index + 1}")
        return
    _LIVE_PREVIEWS[lane_index] = preview
    if lane_index == 0:
        _WEBCAM_PREVIEW = preview
    preview.show()


# ─── mapper dialogs (image/video + live) ────────────────────────────────


def _make_thumb(cv2_img: np.ndarray) -> QPixmap:
    rgb = gpu_cvt_color(cv2_img, cv2.COLOR_BGR2RGB)
    size = MAPPER_PREVIEW_SIZE - 6
    image = ImageOps.contain(Image.fromarray(rgb), (size, size), Image.LANCZOS)
    return _pil_to_qpixmap(image)


def _mapped_face(item: dict, kind: str, row: int) -> QLabel:
    label = QLabel(f"{kind[0].upper()}-{row}")
    label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setObjectName("mappedFace")
    if kind in item:
        label.setPixmap(_make_thumb(item[kind]["cv2"]))
    return label


class MapperDialog(QDialog):
    """Source × Target mapper for image / video processing."""

    def __init__(self, start_cb: Callable, mapping: list):
        super().__init__(_MAIN)
        self._start_cb = start_cb
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_WIDTH, min(POPUP_HEIGHT, self.screen().availableGeometry().height() - 64))
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_submit = QPushButton(_("Submit"))
        btn_submit.setObjectName("primary")
        btn_submit.clicked.connect(self._on_submit)
        layout.addWidget(btn_submit, alignment=Qt.AlignmentFlag.AlignCenter)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        body.setObjectName("mapper")
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn = QPushButton(_("Select source image"))
            btn.setFixedWidth(200)
            btn.clicked.connect(lambda _c, n=row: self._select_source(n))
            grid.addWidget(btn, row, 0)

            grid.addWidget(_mapped_face(item, "source", row), row, 1)

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            grid.addWidget(_mapped_face(item, "target", row), row, 3)

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_source(self, row: int) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_one_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row]["source"] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_submit(self) -> None:
        if has_valid_map():
            self.accept()
            _MAIN._select_output_and_start()
        else:
            self.set_status("Atleast 1 source with target is required!")


class LiveMapperDialog(QDialog):
    """Source × Target mapper for live webcam mode."""

    def __init__(self, camera_index: int, mapping: list):
        super().__init__(_MAIN)
        self._camera_index = camera_index
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_LIVE_WIDTH, min(POPUP_LIVE_HEIGHT, self.screen().availableGeometry().height() - 64))
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_row = QHBoxLayout()
        for text, slot in (
            (_("Add"), self._on_add),
            (_("Clear"), self._on_clear),
            (_("Submit"), self._on_submit),
        ):
            b = QPushButton(text)
            if slot == self._on_submit:
                b.setObjectName("primary")
            b.clicked.connect(slot)
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        body.setObjectName("mapper")
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn_s = QPushButton(_("Select source image"))
            btn_s.setFixedWidth(200)
            btn_s.clicked.connect(lambda _c, n=row: self._select_face(n, "source"))
            grid.addWidget(btn_s, row, 0)

            grid.addWidget(_mapped_face(item, "source", row), row, 1)

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            btn_t = QPushButton(_("Select target image"))
            btn_t.setFixedWidth(200)
            btn_t.clicked.connect(lambda _c, n=row: self._select_face(n, "target"))
            grid.addWidget(btn_t, row, 3)

            grid.addWidget(_mapped_face(item, "target", row), row, 4)

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_face(self, row: int, kind: str) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_one_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row][kind] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_add(self) -> None:
        add_blank_map()
        self._rebuild()
        self.set_status("Please provide mapping!")

    def _on_clear(self) -> None:
        for item in self._map:
            item.pop("source", None)
            item.pop("target", None)
        self._rebuild()
        self.set_status("All mappings cleared!")

    def _on_submit(self) -> None:
        if has_valid_map():
            simplify_maps()
            self.set_status("Mappings successfully submitted!")
            self.accept()
            _open_webcam_preview(self._camera_index)
        else:
            self.set_status("At least 1 source with target is required!")


def _open_mapper_dialog(start_cb: Callable, mapping: list) -> None:
    global _MAPPER
    close_mapper_window()
    _MAPPER = MapperDialog(start_cb, mapping)
    _MAPPER.show()


def _open_live_mapper_dialog(camera_index: int, mapping: list) -> None:
    global _LIVE_MAPPER
    close_mapper_window()
    _LIVE_MAPPER = LiveMapperDialog(camera_index, mapping)
    _LIVE_MAPPER.show()


def close_mapper_window() -> None:
    global _MAPPER, _LIVE_MAPPER
    if _MAPPER is not None:
        _MAPPER.close()
        _MAPPER = None
    if _LIVE_MAPPER is not None:
        _LIVE_MAPPER.close()
        _LIVE_MAPPER = None


# ─── entry point ─────────────────────────────────────────────────────────


def _close_live_windows() -> None:
    """Close every window that owns worker threads, so the threads stop."""
    for win in (_WEBCAM_PREVIEW, *_LIVE_PREVIEWS, _LIVE_MAPPER):
        if win is None:
            continue
        try:
            win.close()
        except Exception:
            pass


class _Window:
    """Thin wrapper exposing .mainloop() for core.py compatibility."""

    def __init__(self, app: QApplication, main_window: MainWindow):
        self._app = app
        self._main = main_window

    def mainloop(self) -> None:
        self._main.show()
        _place_camera_window(self._main, 0)
        QTimer.singleShot(400, lambda: _place_camera_window(self._main, 0))
        source = os.environ.get("DLC_START_LIVE", "")
        if not (source and os.path.isfile(source)):
            self._app.exec()
            return
        modules.globals.source_path = source

        def keep_camera_visible() -> None:
            # Meet only lists this camera while something is sending frames.
            if _WEBCAM_PREVIEW is not None:
                return
            from modules.virtual_cam import publish
            publish(np.zeros((360, 640, 3), np.uint8))
            QTimer.singleShot(200, keep_camera_visible)

        def start_when_the_webcam_is_free() -> None:
            self._main._refresh_cameras()
            if self._main._camera_indices:
                self._main._on_live()
                return
            QTimer.singleShot(1000, start_when_the_webcam_is_free)

        keep_camera_visible()
        QTimer.singleShot(500, start_when_the_webcam_is_free)
        self._app.exec()


def init(
    start: Callable[[], None], destroy: Callable[[], None], lang: str
) -> _Window:
    global _APP, _MAIN, _PREVIEW, _LANG, _BRIDGE

    _LANG = LanguageManager(lang)
    if QApplication.instance() is None:
        _APP = QApplication(sys.argv)
    else:
        _APP = QApplication.instance()
    _APP.setStyle("Fusion")
    _APP.setStyleSheet(QSS)

    _BRIDGE = _UIBridge()
    def _destroy_with_cleanup(*args, **kwargs):
        # core.destroy() ends in a bare quit(), which raises SystemExit and tears
        # the interpreter down without unwinding Qt. Destroying a running QThread
        # is fatal in Qt, so stop the live-preview workers before that happens.
        _close_live_windows()
        return destroy(*args, **kwargs)

    from modules.hdmi_output import keep_monitor_primary
    keep_monitor_primary()

    _MAIN = MainWindow(start, _destroy_with_cleanup)
    _CAMERA_WINDOWS[0] = _MAIN
    _PREVIEW = PreviewWindow()

    # Route status updates onto the UI thread regardless of caller.
    _BRIDGE.statusChanged.connect(_MAIN.set_status)
    _apply_camera_count(int(getattr(modules.globals, "camera_count", 1)))
    display_timer = QTimer(_MAIN)
    display_timer.timeout.connect(keep_monitor_primary)
    display_timer.start(2000)
    _MAIN._display_timer = display_timer

    return _Window(_APP, _MAIN)
