import os
import mmap
import select
import struct
import cv2
import numpy as np
import time
from typing import Optional, Tuple, Callable, List
import platform
import threading

# Only import Windows-specific library if on Windows
if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph


class _MjpegCamera:
    """Read each USB JPEG only after the camera has finished writing it.

    OpenCV was decoding the buffer while the camera was still filling it,
    which cut the JPEG off and drew blocks. The copy is taken when the
    driver hands the buffer over, then every frame is decoded.
    """

    _BUF_SIZE = 88
    _FMT_SIZE = 208
    _REQ_SIZE = 20
    _TYPE = 1
    _MMAP = 1
    _MJPEG = 0x47504A4D
    _S_FMT = 0xC0D05605
    _REQBUFS = 0xC0145608
    _QUERYBUF = 0xC0585609
    _QBUF = 0xC058560F
    _DQBUF = 0xC0585611
    _STREAMON = 0x40045612
    _STREAMOFF = 0x40045613

    def __init__(self, index: int, width: int, height: int):
        self._fd = os.open(f"/dev/video{index}", os.O_RDWR | os.O_NONBLOCK)
        self._maps: List[mmap.mmap] = []
        self._streaming = False
        self.width = width
        self.height = height
        try:
            self._set_format(width, height)
            count = self._request_buffers(2)
            for i in range(count):
                length, offset = self._query(i)
                mapped = mmap.mmap(
                    self._fd, length, mmap.MAP_SHARED,
                    mmap.PROT_READ | mmap.PROT_WRITE, offset=offset,
                )
                self._maps.append(mapped)
                self._queue(i)
            self._ioctl(self._STREAMON, struct.pack("<I", self._TYPE))
            self._streaming = True
        except Exception:
            self.release()
            raise

    def _ioctl(self, request: int, arg) -> None:
        import fcntl
        fcntl.ioctl(self._fd, request, arg)

    def _set_format(self, width: int, height: int) -> None:
        fmt = bytearray(self._FMT_SIZE)
        # The format union is 8-byte aligned, so the pixel fields start at 8.
        struct.pack_into("<I", fmt, 0, self._TYPE)
        struct.pack_into("<III", fmt, 8, width, height, self._MJPEG)
        self._ioctl(self._S_FMT, fmt)
        self.width = struct.unpack_from("<I", fmt, 8)[0]
        self.height = struct.unpack_from("<I", fmt, 12)[0]
        fourcc = struct.unpack_from("<I", fmt, 16)[0]
        if fourcc != self._MJPEG or self.width < 16 or self.height < 16:
            raise RuntimeError("camera did not accept MJPEG")

    def _request_buffers(self, count: int) -> int:
        req = bytearray(self._REQ_SIZE)
        struct.pack_into("<III", req, 0, count, self._TYPE, self._MMAP)
        self._ioctl(self._REQBUFS, req)
        got = struct.unpack_from("<I", req, 0)[0]
        if got < 1:
            raise RuntimeError("camera did not allocate buffers")
        return got

    def _query(self, index: int) -> Tuple[int, int]:
        buf = bytearray(self._BUF_SIZE)
        struct.pack_into("<II", buf, 0, index, self._TYPE)
        struct.pack_into("<I", buf, 60, self._MMAP)
        self._ioctl(self._QUERYBUF, buf)
        length = struct.unpack_from("<I", buf, 72)[0]
        offset = struct.unpack_from("<I", buf, 64)[0]
        return length, offset

    def _queue(self, index: int) -> None:
        buf = bytearray(self._BUF_SIZE)
        struct.pack_into("<II", buf, 0, index, self._TYPE)
        struct.pack_into("<I", buf, 60, self._MMAP)
        self._ioctl(self._QBUF, buf)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        ready, _, _ = select.select([self._fd], [], [], 0.2)
        if not ready:
            return True, None
        buf = bytearray(self._BUF_SIZE)
        struct.pack_into("<II", buf, 0, 0, self._TYPE)
        struct.pack_into("<I", buf, 60, self._MMAP)
        try:
            self._ioctl(self._DQBUF, buf)
        except OSError:
            return True, None
        index = struct.unpack_from("<I", buf, 0)[0]
        used = struct.unpack_from("<I", buf, 8)[0]
        if index >= len(self._maps) or used < 4:
            self._queue(index if index < len(self._maps) else 0)
            return True, None
        # Copy before the buffer goes back to the camera, so the next
        # frame cannot overwrite the JPEG while it is decoded.
        data = bytes(self._maps[index][:used])
        self._queue(index)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return True, None
        return True, frame

    def release(self) -> None:
        if self._streaming:
            try:
                self._ioctl(self._STREAMOFF, struct.pack("<I", self._TYPE))
            except OSError:
                pass
            self._streaming = False
        for mapped in self._maps:
            mapped.close()
        self._maps.clear()
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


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
        self._mjpeg: Optional[_MjpegCamera] = None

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
                        "fflags;nobuffer|flags;low_delay|probesize;65536|"
                        "analyzeduration;0|max_delay;0|reorder_queue_size;0|"
                        "threads;1|use_wallclock_as_timestamps;1"
                    )
                    # A 3s limit closed the laptop stream before the first
                    # full frame arrived. Eight seconds still fails quickly
                    # when the laptop is not sending.
                    self.cap = cv2.VideoCapture(
                        stream,
                        cv2.CAP_FFMPEG,
                        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000],
                    )
                    if self.cap.isOpened():
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                else:
                    try:
                        self._mjpeg = _MjpegCamera(self.device_index, width, height)
                        self.actual_width = self._mjpeg.width
                        self.actual_height = self._mjpeg.height
                    except Exception:
                        if self._mjpeg is not None:
                            self._mjpeg.release()
                            self._mjpeg = None
                        self.cap = cv2.VideoCapture(self.device_index, cv2.CAP_V4L2)
            else:
                self.cap = cv2.VideoCapture(self.device_index)

            if self._mjpeg is None and (not self.cap or not self.cap.isOpened()):
                raise RuntimeError("Failed to open camera")

            # Belt-and-braces: also set via cap.set() for backends that honor
            # post-open changes (MSMF, V4L2). DSHOW ignores these, but the
            # construction params above already handled it. A Wi-Fi stream is
            # already encoded; forcing MJPEG or a new size stalls the reader.
            network_stream = platform.system() == "Linux" and self.device_index < 0
            if self.cap is not None and platform.system() != "Windows" and not network_stream:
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
            if self.cap is not None:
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
            reported_fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap is not None else 0.0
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
            self.release()
            return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the camera.

        A true result with no frame means the camera has not finished one
        yet. The preview keeps the previous picture.
        """
        if not self.is_running:
            return False, None

        prefetch = self._prefetch
        if prefetch is not None:
            self._prefetch = None
            self._current_frame = prefetch
            if self.frame_callback:
                self.frame_callback(prefetch)
            return True, prefetch

        source = self._mjpeg
        if source is not None:
            ret, frame = source.read()
            if ret and frame is not None:
                self._current_frame = frame
                if self.frame_callback:
                    self.frame_callback(frame)
            return ret, frame

        if self.cap is None:
            return False, None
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
        self.is_running = False
        if self._mjpeg is not None:
            self._mjpeg.release()
            self._mjpeg = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _measure_fps(self, warmup: int = 10, sample: int = 30,
                     fallback: float = 30.0) -> float:
        """Read warmup+sample frames and return measured FPS.

        This is more reliable than CAP_PROP_FPS which often lies on
        DirectShow.  Takes ~0.5-1s at startup but gives a ground-truth
        number for adaptive polling/detection intervals.
        """
        try:
            reader = self._mjpeg if self._mjpeg is not None else self.cap
            counted = 0
            t0 = time.perf_counter()
            while counted < warmup + sample:
                ret, frame = reader.read()
                if not ret:
                    return fallback
                if frame is None:
                    continue
                if counted == warmup:
                    t0 = time.perf_counter()
                counted += 1
            elapsed = time.perf_counter() - t0
            if elapsed <= 0:
                return fallback
            return sample / elapsed
        except Exception:
            return fallback

    def set_frame_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        """Set callback for frame processing"""
        self.frame_callback = callback
