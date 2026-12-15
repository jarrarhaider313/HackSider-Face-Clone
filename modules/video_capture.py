import os
import cv2
import numpy as np
import time
from typing import Optional, Tuple, Callable
import platform
import threading

# Only import Windows-specific library if on Windows
if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph


class VideoCapturer:
    def __init__(self, device_index: int):
        self.device_index = device_index
        self.frame_callback = None
        self._current_frame = None
        self._frame_ready = threading.Event()
        self.is_running = False
        self.cap = None
        # Actual values reported by the camera after configuration
        self.actual_width: int = 0
        self.actual_height: int = 0
        self.actual_fps: float = 0.0
        self._req_w = 960
        self._req_h = 540
        self._req_fps = 60
        # A frame read while opening, so the worker does not drop it.
        self._prefetch = None

        # Initialize Windows-specific components if on Windows
        if platform.system() == "Windows":
            self.graph = FilterGraph()
            # Verify device exists
            devices = self.graph.get_input_devices()
            if self.device_index >= len(devices):
                raise ValueError(
                    f"Invalid device index {device_index}. Available devices: {len(devices)}"
                )

    def start(self, width: int = 960, height: int = 540, fps: int = 60) -> bool:
        """Initialize and start video capture"""
        self._req_w, self._req_h, self._req_fps = width, height, fps
        try:
            if platform.system() == "Windows":
                # device_index comes from pygrabber.FilterGraph (DirectShow
                # enumeration), so open with DSHOW first to preserve mapping.
                # MSMF and DirectShow enumerate cameras in different orders, so
                # opening MSMF with a DSHOW index silently selects the wrong
                # camera. MSMF/ANY remain as fallbacks for cameras DSHOW can't
                # open.
                #
                # Pass codec + resolution + fps as construction params (OpenCV
                # 4.6+). DSHOW locks the pixel format at open time and ignores
                # later cap.set(CAP_PROP_FOURCC, ...) — without this, DSHOW
                # falls back to uncompressed YUYV at 1080p, which is USB-
                # bandwidth-limited to ~5 fps. Setting MJPG at construction
                # negotiates compressed frames from the first read.
                mjpg = cv2.VideoWriter_fourcc(*'MJPG')
                open_params = [
                    cv2.CAP_PROP_FOURCC, mjpg,
                    cv2.CAP_PROP_FRAME_WIDTH, width,
                    cv2.CAP_PROP_FRAME_HEIGHT, height,
                    cv2.CAP_PROP_FPS, fps,
                ]
                capture_methods = [
                    (self.device_index, cv2.CAP_DSHOW),
                    (self.device_index, cv2.CAP_MSMF),
                    (self.device_index, cv2.CAP_ANY),
                ]

                for dev_id, backend in capture_methods:
                    try:
                        self.cap = cv2.VideoCapture(dev_id, backend, open_params)
                        if self.cap.isOpened():
                            break
                        self.cap.release()
                    except Exception:
                        continue
            elif platform.system() == "Linux":
                from modules.mac_camera import NETWORK_INDEX, current_url
                stream = current_url() if self.device_index == NETWORK_INDEX else None
                if stream:
                    # Ask FFmpeg not to build a big reorder buffer. This is
                    # read when the capture opens.
                    # threads=1 and reorder_queue_size=0 stop FFmpeg from
                    # holding extra decoded frames before the first one is shown.
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                        "fflags;nobuffer|flags;low_delay|probesize;4096|"
                        "analyzeduration;0|max_delay;0|reorder_queue_size;0|"
                        "threads;1|use_wallclock_as_timestamps;1"
                    )
                    self.cap = cv2.VideoCapture(stream, cv2.CAP_FFMPEG)
                    if self.cap.isOpened():
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                else:
                    # V4L2 keeps one frame in the queue. The default queue
                    # holds several frames, which is delay before the swap
                    # ever sees the picture.
                    self.cap = cv2.VideoCapture(self.device_index, cv2.CAP_V4L2)
                    if not self.cap.isOpened():
                        self.cap.release()
                        self.cap = cv2.VideoCapture(f"/dev/video{self.device_index}")
            else:
                self.cap = cv2.VideoCapture(self.device_index)

            if not self.cap or not self.cap.isOpened():
                raise RuntimeError("Failed to open camera")

            # Belt-and-braces: also set via cap.set() for backends that honor
            # post-open changes (MSMF, V4L2). DSHOW ignores these, but the
            # construction params above already handled it. A Wi-Fi stream is
            # already encoded; forcing MJPEG or a new size stalls the reader.
            network_stream = platform.system() == "Linux" and self.device_index < 0
            if platform.system() != "Windows" and not network_stream:
                # This USB camera delivers about 20fps. Asking for 60 makes
                # it fall back to about 12, which is fewer frames and a
                # longer wait for each one.
                ask = 30 if fps > 30 else fps
                self._req_fps = ask
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                self.cap.set(cv2.CAP_PROP_FPS, ask)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Read back resolution (usually reliable)
            self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if network_stream and (self.actual_width < 16 or self.actual_height < 16):
                # Joining mid-stream reports 0x0 until a keyframe. Stay on
                # this same socket. Opening again drops that keyframe and
                # the two readers then split the packets.
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    ok, frame = self.cap.read()
                    if (
                        ok
                        and frame is not None
                        and frame.ndim >= 2
                        and frame.shape[0] >= 16
                        and frame.shape[1] >= 16
                    ):
                        self.actual_width = int(frame.shape[1])
                        self.actual_height = int(frame.shape[0])
                        self._prefetch = frame
                        break
                    time.sleep(0.02)
                if self.actual_width < 16 or self.actual_height < 16:
                    self.actual_width = 1280
                    self.actual_height = 720

            # CAP_PROP_FPS is unreliable on DirectShow — often reports 30
            # even when the camera delivers 60.  Measure empirically by
            # timing a burst of frames.
            reported_fps = self.cap.get(cv2.CAP_PROP_FPS)
            # A long sample would play out the stream's queued frames before
            # the preview opens, which is felt as a late start. The Wi-Fi
            # camera is already a fixed 30fps encode.
            if network_stream:
                # The laptop encode is 30fps. A missing or nonsense report
                # (0, or a huge time base) must not drive the preview timer.
                if reported_fps and 10 <= reported_fps <= 60:
                    self.actual_fps = reported_fps
                else:
                    self.actual_fps = 30.0
            else:
                self.actual_fps = self._measure_fps(warmup=10, sample=30,
                                                    fallback=reported_fps or fps)

            print(f"[VideoCapturer] {self.actual_width}x{self.actual_height} "
                  f"@ {self.actual_fps:.1f}fps (reported={reported_fps:.0f})",
                  flush=True)

            self.is_running = True
            return True

        except Exception as e:
            print(f"Failed to start capture: {str(e)}")
            if self.cap:
                self.cap.release()
            return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the camera"""
        if not self.is_running or self.cap is None:
            return False, None

        prefetch = self._prefetch
        if prefetch is not None:
            self._prefetch = None
            self._current_frame = prefetch
            if self.frame_callback:
                self.frame_callback(prefetch)
            return True, prefetch

        ret, frame = self.cap.read()
        if ret:
            self._current_frame = frame
            if self.frame_callback:
                self.frame_callback(frame)
            return True, frame
        return False, None

    def restart(self) -> bool:
        """Open the camera again after the stream drops."""
        self.release()
        return self.start(self._req_w, self._req_h, self._req_fps)

    def release(self) -> None:
        """Stop capture and release resources"""
        if self.is_running and self.cap is not None:
            self.cap.release()
            self.is_running = False
            self.cap = None

    def _measure_fps(self, warmup: int = 10, sample: int = 30,
                     fallback: float = 30.0) -> float:
        """Read warmup+sample frames and return measured FPS.

        This is more reliable than CAP_PROP_FPS which often lies on
        DirectShow.  Takes ~0.5-1s at startup but gives a ground-truth
        number for adaptive polling/detection intervals.
        """
        try:
            for _ in range(warmup):
                self.cap.read()
            t0 = time.perf_counter()
            for _ in range(sample):
                ret, _ = self.cap.read()
                if not ret:
                    return fallback
            elapsed = time.perf_counter() - t0
            if elapsed <= 0:
                return fallback
            return sample / elapsed
        except Exception:
            return fallback

    def set_frame_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        """Set callback for frame processing"""
        self.frame_callback = callback
