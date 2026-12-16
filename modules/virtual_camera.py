"""Publish the live picture as a camera Zoom and Meet can select.

Frames are written on a side thread. The preview never waits on the
camera device, so a slow meeting app cannot add delay.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Optional

import cv2
import numpy as np

DEVICE = "/dev/video10"


class VirtualCamera:
    def __init__(self, device: str = DEVICE):
        self._device = device
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="virtual-camera", daemon=True
        )
        self._thread.start()

    def publish(self, frame: np.ndarray) -> None:
        """Hand off the newest frame. Returns immediately."""
        if frame is None or frame.size == 0:
            return
        frame = np.ascontiguousarray(frame)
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

    def close(self) -> None:
        self._stop.set()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)

    def _latest(self, frame: np.ndarray) -> np.ndarray:
        while True:
            try:
                frame = self._queue.get_nowait()
            except queue.Empty:
                return frame

    def _open(self, width: int, height: int):
        import pyvirtualcam

        # YUYV is the format Zoom and Meet open. The laptop stream is
        # already 4:2:0, so this does not throw away picture detail.
        return pyvirtualcam.Camera(
            width,
            height,
            30,
            fmt=pyvirtualcam.PixelFormat.YUYV,
            device=self._device,
            backend="v4l2loopback",
        )

    def _run(self) -> None:
        cam = None
        size: Optional[tuple] = None
        announced = False
        next_try = 0.0
        last = None
        while not self._stop.is_set():
            try:
                frame = self._queue.get(timeout=1 / 30)
                frame = self._latest(frame)
                last = frame
            except queue.Empty:
                # Keep sending the newest picture. Meet treats a silent
                # camera as unavailable and opens it again until the
                # device is full.
                frame = last
            if frame is None:
                continue
            height, width = frame.shape[:2]
            if cam is None or size != (width, height):
                if cam is not None:
                    try:
                        cam.close()
                    except Exception:
                        pass
                    cam = None
                now = time.monotonic()
                if now < next_try:
                    continue
                try:
                    cam = self._open(width, height)
                    size = (width, height)
                    print(
                        f"[virtual-camera] {cam.device} {width}x{height}. "
                        "In Zoom or Meet, choose Deep-Live-Cam.",
                        flush=True,
                    )
                except Exception as exc:
                    next_try = now + 5.0
                    if not announced:
                        announced = True
                        print(
                            f"[virtual-camera] not available ({exc}). "
                            "Run ./enable-virtual-camera.sh once, then press Live.",
                            flush=True,
                        )
                    continue
            try:
                packed = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_YUY2)
                cam.send(packed)
            except Exception as exc:
                print(f"[virtual-camera] write failed: {exc}", flush=True)
                try:
                    if cam is not None:
                        cam.close()
                except Exception:
                    pass
                cam = None
                size = None
        if cam is not None:
            try:
                cam.close()
            except Exception:
                pass
