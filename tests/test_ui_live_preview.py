"""Regression tests for live-preview teardown and source handling in modules.ui.

Runs the real widgets and worker threads under Qt's offscreen platform. No
model is ever loaded: face detection and the frame-processor list are stubbed,
so the tests exercise control flow only and stay fast.
"""
import itertools
import os
import queue
import sys
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import modules.globals  # noqa: E402
import modules.ui as ui  # noqa: E402

_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


def _frame():
    return np.zeros((16, 16, 3), dtype=np.uint8)


class _StubCapture:
    """Stands in for VideoCapturer. read() is deliberately slow so that
    shutdown has to wait for a worker that is mid-operation."""

    read_delay = 0.3

    def __init__(self, device_index=0):
        self.actual_width = 16
        self.actual_height = 16
        self.actual_fps = 30.0
        self.released = False

    def start(self, width=0, height=0, fps=0):
        return True

    def read(self):
        time.sleep(self.read_delay)
        return True, _frame()

    def release(self):
        self.released = True


class CloseEventShutdownTest(unittest.TestCase):
    """A worker that outlives the grace period must still be joined.

    Parking it instead only defers Qt's fatal 'QThread: Destroyed while thread
    is still running' to interpreter exit.
    """

    def test_close_event_leaves_no_running_worker(self):
        modules.globals.source_path = None
        modules.globals.map_faces = False
        with patch.object(ui, "VideoCapturer", _StubCapture), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None), \
             patch.object(ui, "WORKER_SHUTDOWN_GRACE_MS", 50):
            window = ui.WebcamPreviewWindow(0)
            self.addCleanup(window.deleteLater)
            time.sleep(0.2)
            window.close()

            for name in ("_capture_worker", "_processing_worker"):
                worker = getattr(window, name)
                self.assertTrue(
                    worker.isFinished(),
                    f"{name} was still running when closeEvent returned",
                )
            self.assertTrue(window._cap.released)
            self.assertFalse(
                hasattr(ui, "_STRAY_WORKERS"),
                "workers must be joined, not parked: a parked QThread is still "
                "destroyed at interpreter exit, which aborts the process",
            )

    def test_close_event_survives_failed_camera_start(self):
        """__init__ returns early when the camera will not open, so closeEvent
        runs against a half-built window."""
        class _DeadCapture(_StubCapture):
            def start(self, width=0, height=0, fps=0):
                return False

        with patch.object(ui, "VideoCapturer", _DeadCapture):
            window = ui.WebcamPreviewWindow(0)
            self.addCleanup(window.deleteLater)
            window.close()  # must not raise AttributeError


class ShutdownExitCodeTest(unittest.TestCase):
    """The end-to-end property: a worker that outlives the grace period must
    not take the process down on the way out."""

    CHILD = r"""
import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, {root!r})
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
import modules.globals, modules.ui as ui

class Slow:
    def __init__(self, i=0):
        self.actual_width = 16; self.actual_height = 16; self.actual_fps = 30.0
    def start(self, *a, **k): return True
    def read(self):
        time.sleep(0.4)
        return True, np.zeros((16, 16, 3), dtype=np.uint8)
    def release(self): pass

ui.VideoCapturer = Slow
ui.get_frame_processors_modules = lambda *_: []
ui.detect_one_face_fast = lambda *_: None
ui.detect_many_faces_fast = lambda *_: None
ui.WORKER_SHUTDOWN_GRACE_MS = 50
modules.globals.source_path = None
modules.globals.map_faces = False

app = QApplication([])
win = ui.WebcamPreviewWindow(0)
win.show()
def finish():
    win.close()
    app.quit()
QTimer.singleShot(300, finish)
app.exec()
"""

    def test_process_exits_cleanly(self):
        import subprocess
        import tempfile
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
            handle.write(self.CHILD.format(root=root))
            child = handle.name
        self.addCleanup(lambda: os.path.exists(child) and os.remove(child))

        result = subprocess.run(
            [sys.executable, child], capture_output=True, text=True, timeout=120
        )
        output = result.stdout + result.stderr
        self.assertNotIn("QThread: Destroyed", output, output[-2000:])
        self.assertEqual(result.returncode, 0, output[-2000:])


class SourceReloadTest(unittest.TestCase):
    """Picking an unreadable source must not disable swapping for a source
    that does work: A -> unreadable B -> A has to reload A."""

    def test_clearing_source_stops_swaps_and_same_path_reloads(self):
        for async_enabled in (False, True):
            with self.subTest(async_enabled=async_enabled):
                sources = []
                loaded = []
                calls = []

                def load_source(_frame):
                    source = object()
                    loaded.append(source)
                    return source

                def record_swap(source, _target, frame):
                    sources.append(source)
                    return frame

                class _Async:
                    swap = staticmethod(record_swap)

                    def clear(self):
                        calls.append("clear")

                    def close(self):
                        calls.append("close")

                class _Swapper:
                    NAME = "DLC.FACE-SWAPPER"
                    AsyncLiveSwapper = _Async
                    swap_face = staticmethod(record_swap)

                    @staticmethod
                    def apply_post_processing(frame, _bboxes):
                        return frame

                capture_q = queue.Queue(maxsize=2)
                processed_q = queue.Queue(maxsize=2)
                stop = threading.Event()

                def feed():
                    capture_q.put(_frame(), timeout=5)
                    processed_q.get(timeout=5)

                with patch.multiple(
                    modules.globals, map_faces=False, many_faces=False,
                    mouth_mask=False, source_path="A", live_async_swap=async_enabled,
                ), patch.object(ui, "imread_unicode", lambda *_a, **_kw: _frame()), \
                     patch.object(ui, "get_one_face", load_source), \
                     patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
                     patch.object(ui, "detect_one_face_fast", lambda *_: object()):
                    worker = ui._ProcessingWorker(capture_q, processed_q, stop, 10.0)
                    worker.start()
                    try:
                        feed()
                        self.assertIs(sources[-1], loaded[0])

                        modules.globals.source_path = None
                        feed()
                        feed()
                        self.assertEqual(sources[-2:], [None, None])
                        if async_enabled:
                            self.assertIn("clear", calls)

                        modules.globals.source_path = "A"
                        feed()
                        self.assertEqual(len(loaded), 2)
                        self.assertIs(sources[-1], loaded[1])
                        self.assertIsNot(loaded[0], loaded[1])
                    finally:
                        stop.set()
                        worker.wait(5000)

    def test_switching_back_to_a_working_source_reloads_it(self):
        reads = []
        lock = threading.Lock()

        def fake_imread(path, *_a, **_kw):
            with lock:
                reads.append(path)
            return None if path == "B" else _frame()

        capture_q = queue.Queue(maxsize=2)
        processed_q = queue.Queue(maxsize=2)
        stop = threading.Event()

        modules.globals.map_faces = False
        modules.globals.source_path = "A"

        def count(path):
            with lock:
                return reads.count(path)

        def feed_until(predicate, timeout=5.0):
            deadline = time.time() + timeout
            while time.time() < deadline:
                try:
                    capture_q.put_nowait(_frame())
                except queue.Full:
                    try:
                        processed_q.get_nowait()
                    except queue.Empty:
                        pass
                if predicate():
                    return True
                time.sleep(0.01)
            return False

        with patch.object(ui, "imread_unicode", fake_imread), \
             patch.object(ui, "get_one_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None), \
             patch.object(ui, "update_status", lambda *_: None):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                self.assertTrue(feed_until(lambda: count("A") >= 1), "A never loaded")
                modules.globals.source_path = "B"
                self.assertTrue(feed_until(lambda: count("B") >= 1), "B never tried")
                modules.globals.source_path = "A"
                self.assertTrue(
                    feed_until(lambda: count("A") >= 2),
                    "A was not reloaded after an unreadable source; the cached "
                    "path kept swapping disabled",
                )
            finally:
                stop.set()
                worker.wait(5000)


class RandomFaceDownloadTest(unittest.TestCase):
    """A failed fetch must not damage the image already in use."""

    class _Label:
        def setPixmap(self, _pixmap): pass
        def setText(self, _text): pass

    class _Response:
        def __init__(self, content, content_type="image/jpeg"):
            self.content = content
            self.headers = {"content-type": content_type}

        def raise_for_status(self):
            return None

    def _good_jpeg(self):
        import cv2
        ok, buf = cv2.imencode(".jpg", np.full((32, 32, 3), 128, dtype=np.uint8))
        self.assertTrue(ok)
        return buf.tobytes()

    def test_failed_download_leaves_previous_image_intact(self):
        import tempfile
        target = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
        staging = f"{target}.part"
        good = self._good_jpeg()
        with open(target, "wb") as handle:
            handle.write(good)
        self.addCleanup(lambda: os.path.exists(target) and os.remove(target))
        modules.globals.source_path = target

        stub = type("Stub", (), {"source_label": self._Label()})()
        # Claims to be an image, but the bytes do not decode.
        bad = self._Response(b"<!DOCTYPE html><html>not an image</html>")
        with patch.object(ui.requests, "get", lambda *_a, **_kw: bad):
            ui.MainWindow._on_random_face(stub)

        with open(target, "rb") as handle:
            self.assertEqual(handle.read(), good, "the image in use was overwritten")
        self.assertEqual(modules.globals.source_path, target)
        self.assertFalse(os.path.exists(staging), "staging file was left behind")

    def test_successful_download_replaces_the_image(self):
        import tempfile
        target = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
        self.addCleanup(lambda: os.path.exists(target) and os.remove(target))
        fresh = self._good_jpeg()

        stub = type("Stub", (), {"source_label": self._Label()})()
        with patch.object(ui.requests, "get", lambda *_a, **_kw: self._Response(fresh)):
            ui.MainWindow._on_random_face(stub)

        self.assertEqual(modules.globals.source_path, target)
        with open(target, "rb") as handle:
            self.assertEqual(handle.read(), fresh)


class AsyncSwapWorkerTest(unittest.TestCase):
    """With async swap on, the worker swaps through AsyncLiveSwapper, keeps
    its result over a short detector miss but drops it once the face is gone
    or map-faces takes over, and stops it when the preview ends."""

    def test_worker_drives_the_async_swapper(self):
        calls = []

        class _Async:
            def __init__(self):
                calls.append("init")

            def swap(self, _source, _target, frame):
                calls.append("swap")
                return frame

            def clear(self):
                calls.append("clear")

            def close(self):
                calls.append("close")

        class _Swapper:
            NAME = "DLC.FACE-SWAPPER"
            AsyncLiveSwapper = _Async

            @staticmethod
            def swap_face(_source, _target, frame):
                calls.append("sync")
                return frame

            @staticmethod
            def apply_post_processing(frame, _bboxes):
                return frame

            @staticmethod
            def process_frame_v2(frame):
                return frame

        face = object()
        # A one-frame miss, then a miss longer than the grace period.
        detections = iter([face, None, face] + [None] * 4 + [face])
        capture_q = queue.Queue(maxsize=2)
        processed_q = queue.Queue(maxsize=2)
        stop = threading.Event()
        modules.globals.map_faces = False
        modules.globals.many_faces = False
        modules.globals.mouth_mask = False
        modules.globals.source_path = "A"
        modules.globals.live_async_swap = True
        self.addCleanup(setattr, modules.globals, "live_async_swap", False)
        self.addCleanup(setattr, modules.globals, "map_faces", False)

        def feed(after=0.0):
            capture_q.put(_frame(), timeout=5)
            processed_q.get(timeout=5)
            time.sleep(after)

        with patch.object(ui, "imread_unicode", lambda *_a, **_kw: _frame()), \
             patch.object(ui, "get_one_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: next(detections)), \
             patch.object(ui, "update_status", lambda *_: None), \
             patch.object(ui, "ASYNC_SWAP_FACE_LOSS_GRACE_S", 0.2):
            # At 10 fps the detector runs on every frame.
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 10.0)
            worker.start()
            try:
                for _ in range(3):  # face, short miss, face
                    feed()
                for _ in range(4):  # a 0.3 s miss
                    feed(after=0.1)
                feed()  # face
                modules.globals.map_faces = True
                feed()
            finally:
                stop.set()
                worker.wait(5000)

        # clear() repeats while its condition holds; collapse the repeats.
        steps = [step for step, _ in itertools.groupby(calls)]
        self.assertEqual(steps, ["init", "swap", "clear", "swap", "clear", "close"])
        # The one-frame miss kept swapping the last face and did not clear.
        self.assertEqual(calls[:3], ["init", "swap", "swap"])

    def test_map_faces_drops_the_cached_target(self):
        """After map-faces, single-face swapping waits for a fresh detection
        instead of cropping where the face was before."""
        swapped = []

        class _Async:
            def swap(self, _source, target, frame):
                swapped.append(target)
                return frame

            def clear(self):
                pass

            def close(self):
                pass

        class _Swapper:
            NAME = "DLC.FACE-SWAPPER"
            AsyncLiveSwapper = _Async

            @staticmethod
            def apply_post_processing(frame, _bboxes):
                return frame

            @staticmethod
            def process_frame_v2(frame):
                return frame

        detections = iter(["A", "B", None, "C"])
        capture_q = queue.Queue(maxsize=2)
        processed_q = queue.Queue(maxsize=2)
        stop = threading.Event()
        modules.globals.map_faces = False
        modules.globals.many_faces = False
        modules.globals.mouth_mask = False
        modules.globals.source_path = "A"
        modules.globals.live_async_swap = True
        self.addCleanup(setattr, modules.globals, "live_async_swap", False)
        self.addCleanup(setattr, modules.globals, "map_faces", False)

        def feed(map_faces=False):
            modules.globals.map_faces = map_faces
            capture_q.put(_frame(), timeout=5)
            processed_q.get(timeout=5)

        with patch.object(ui, "imread_unicode", lambda *_a, **_kw: _frame()), \
             patch.object(ui, "get_one_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: next(detections)), \
             patch.object(ui, "update_status", lambda *_: None):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                feed()  # A
                feed()  # B
                feed(map_faces=True)
                feed()  # no detection: "B" must not be reused
                feed()  # C
            finally:
                stop.set()
                worker.wait(5000)

        self.assertEqual(swapped, ["A", "B", "C"])


class CaptureBufferTest(unittest.TestCase):
    def test_queued_frame_survives_the_camera_reusing_its_buffer(self):
        shared = np.zeros((8, 8, 3), dtype=np.uint8)
        shared[:] = 1
        captured = queue.Queue(maxsize=2)
        stop = threading.Event()

        class _ReuseCapture:
            def read(self):
                return True, shared

        worker = ui._CaptureWorker(_ReuseCapture(), captured, stop)
        worker.start()
        try:
            queued = captured.get(timeout=2)
            shared[:] = 9
        finally:
            stop.set()
            worker.wait(2000)

        self.assertTrue(np.all(queued == 1))


class _KpsFace:
    def __init__(self, kps, bbox=None):
        self.kps = np.asarray(kps, dtype=np.float32)
        self.bbox = None if bbox is None else np.asarray(bbox, dtype=np.float32)


class StabilizeLiveFaceTest(unittest.TestCase):
    def test_small_motion_is_blended_and_a_one_frame_jump_is_ignored(self):
        base = np.array([[0, 0], [40, 0], [20, 10], [12, 30], [28, 30]], dtype=np.float32)
        previous = _KpsFace(base, [0, 0, 40, 40])
        nudged = _KpsFace(base + [2, 0], [2, 0, 42, 40])
        jumped = _KpsFace(base + [80, 0], [80, 0, 120, 40])

        blended, run = ui._stabilize_live_face(previous, nudged, 0)
        self.assertIs(blended, nudged)
        self.assertEqual(run, 0)
        self.assertLess(float(blended.kps[0, 0]), 2.0)
        self.assertGreater(float(blended.kps[0, 0]), 0.5)

        held, run = ui._stabilize_live_face(previous, jumped, 0)
        self.assertIs(held, previous)
        self.assertEqual(run, 1)
        held, run = ui._stabilize_live_face(previous, jumped, run)
        self.assertIs(held, previous)
        self.assertEqual(run, 2)
        accepted, run = ui._stabilize_live_face(previous, jumped, run)
        self.assertIs(accepted, jumped)
        self.assertEqual(run, 0)

    def test_a_turn_on_the_same_face_is_followed_at_once(self):
        base = np.array([[0, 0], [40, 0], [20, 10], [12, 30], [28, 30]], dtype=np.float32)
        previous = _KpsFace(base, [0, 0, 80, 80])
        side = base.copy()
        side[:, 0] += 30
        side[1, 0] = side[0, 0] + 20
        turned = _KpsFace(side, [10, 0, 90, 80])

        followed, run = ui._stabilize_live_face(previous, turned, 0)

        self.assertIs(followed, turned)
        self.assertEqual(run, 0)
        gap = float(followed.kps[1, 0] - followed.kps[0, 0])
        # Side view is an eye gap of 20, taken on this frame.
        self.assertAlmostEqual(gap, 20.0, places=3)

    def test_a_missed_frame_keeps_swapping_the_last_face(self):
        swapped = []

        class _Async:
            def swap(self, _source, target, frame):
                swapped.append(target)
                return frame

            def clear(self):
                pass

            def close(self):
                pass

        class _Swapper:
            NAME = "DLC.FACE-SWAPPER"
            AsyncLiveSwapper = _Async

            @staticmethod
            def apply_post_processing(frame, _bboxes):
                return frame

        face = object()
        detections = iter([face, None, face])
        capture_q = queue.Queue(maxsize=2)
        processed_q = queue.Queue(maxsize=2)
        stop = threading.Event()
        modules.globals.map_faces = False
        modules.globals.many_faces = False
        modules.globals.mouth_mask = False
        modules.globals.source_path = "A"
        modules.globals.live_async_swap = True
        self.addCleanup(setattr, modules.globals, "live_async_swap", False)

        with patch.object(ui, "imread_unicode", lambda *_a, **_kw: _frame()), \
             patch.object(ui, "get_one_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: next(detections)), \
             patch.object(ui, "update_status", lambda *_: None):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                for _ in range(3):
                    capture_q.put(_frame(), timeout=5)
                    processed_q.get(timeout=5)
            finally:
                stop.set()
                worker.wait(5000)

        self.assertEqual(swapped, [face, face, face])


class StreamHoldTest(unittest.TestCase):
    def test_one_missed_frame_does_not_reopen_the_stream(self):
        class _Flaky:
            def __init__(self):
                self.reads = 0

            def read(self):
                self.reads += 1
                if self.reads == 1:
                    return False, None
                return True, np.full((16, 16, 3), 3, np.uint8)

        reconnects = []
        captured = queue.Queue(maxsize=1)
        stop = threading.Event()
        worker = ui._CaptureWorker(
            _Flaky(), captured, stop, reconnect=lambda: reconnects.append(1) or True
        )
        worker.start()
        try:
            frame = captured.get(timeout=2)
        finally:
            stop.set()
            worker.wait(2000)

        self.assertEqual(reconnects, [])
        self.assertTrue(np.all(frame == 3))

    def test_a_dead_laptop_stream_reconnects_without_closing(self):
        class _Dead:
            def read(self):
                return False, None

        reconnects = []
        captured = queue.Queue(maxsize=1)
        stop = threading.Event()
        worker = ui._CaptureWorker(
            _Dead(), captured, stop, reconnect=lambda: reconnects.append(1) or True
        )
        worker.start()
        try:
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline and not reconnects:
                time.sleep(0.05)
        finally:
            stop.set()
            worker.wait(2000)

        self.assertTrue(reconnects)

    def test_a_miss_after_a_swap_keeps_the_cloned_frame(self):
        class _Swapper:
            NAME = "DLC.FACE-SWAPPER"

            @staticmethod
            def swap_face(_source, _target, frame):
                painted = frame.copy()
                painted[:] = 7
                return painted

            @staticmethod
            def apply_post_processing(frame, _bboxes):
                return frame

        face = object()
        detections = iter([face, None])
        capture_q = queue.Queue(maxsize=2)
        processed_q = queue.Queue(maxsize=2)
        stop = threading.Event()
        modules.globals.map_faces = False
        modules.globals.many_faces = False
        modules.globals.mouth_mask = False
        modules.globals.show_fps = False
        modules.globals.live_mirror = False
        modules.globals.source_path = "A"
        modules.globals.live_async_swap = False
        self.addCleanup(setattr, modules.globals, "live_async_swap", False)
        self.addCleanup(setattr, modules.globals, "show_fps", False)

        with patch.object(ui, "imread_unicode", lambda *_a, **_kw: _frame()), \
             patch.object(ui, "get_one_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: next(detections)), \
             patch.object(ui, "update_status", lambda *_: None), \
             patch.object(ui, "ASYNC_SWAP_FACE_LOSS_GRACE_S", -1):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                shown = []
                for _ in range(2):
                    capture_q.put(np.zeros((16, 16, 3), dtype=np.uint8), timeout=5)
                    shown.append(processed_q.get(timeout=5))
            finally:
                stop.set()
                worker.wait(5000)

        self.assertTrue(np.all(shown[0] == 7))
        self.assertTrue(np.all(shown[1] == 7))

    def test_before_the_first_swap_the_camera_is_paused(self):
        class _Swapper:
            NAME = "DLC.FACE-SWAPPER"

            @staticmethod
            def swap_face(_source, _target, frame):
                return frame

            @staticmethod
            def apply_post_processing(frame, _bboxes):
                return frame

        capture_q = queue.Queue(maxsize=1)
        processed_q = queue.Queue(maxsize=1)
        stop = threading.Event()
        modules.globals.map_faces = False
        modules.globals.many_faces = False
        modules.globals.mouth_mask = False
        modules.globals.show_fps = False
        modules.globals.live_mirror = False
        modules.globals.source_path = "A"
        modules.globals.live_async_swap = False
        raw = np.full((32, 32, 3), 9, np.uint8)

        class _Face:
            bbox = np.array([0, 0, 32, 32], np.float32)

        with patch.object(ui, "imread_unicode", lambda *_a, **_kw: raw), \
             patch.object(ui, "get_one_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: _Face()), \
             patch.object(ui, "update_status", lambda *_: None), \
             patch.object(ui, "_publish_virtual_camera", lambda *_a, **_kw: None):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                capture_q.put(raw, timeout=5)
                shown = processed_q.get(timeout=5)
            finally:
                stop.set()
                worker.wait(5000)

        self.assertFalse(np.all(shown == 9))
        self.assertLess(float(shown.mean()), 40.0)


if __name__ == "__main__":
    unittest.main()
