"""Send the live picture to the camera Meet can select.

The virtual camera only becomes a webcam after its picture format is set
and frames are written. A failed write leaves the device with no camera
capability, so this path never writes unless the format was accepted.
"""

import ctypes
import fcntl
import os
import queue
import threading

import cv2
import numpy as np

_DEVICE = "/dev/video10"
_QUEUE: queue.Queue = queue.Queue(maxsize=1)
_THREAD: threading.Thread | None = None
_STOP = threading.Event()
_LOCK = threading.Lock()


class _Pix(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("pixelformat", ctypes.c_uint32),
        ("field", ctypes.c_uint32),
        ("bytesperline", ctypes.c_uint32),
        ("sizeimage", ctypes.c_uint32),
        ("colorspace", ctypes.c_uint32),
        ("priv", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("ycbcr_enc", ctypes.c_uint32),
        ("quantization", ctypes.c_uint32),
        ("xfer_func", ctypes.c_uint32),
    ]


class _Fmt(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("pix", _Pix), ("raw", ctypes.c_ubyte * 200)]

    _fields_ = [("type", ctypes.c_uint32), ("pad", ctypes.c_uint32), ("fmt", _U)]


# VIDIOC_S_FMT = _IOWR('V', 5, struct v4l2_format)
_VIDIOC_S_FMT = (3 << 30) | (ctypes.sizeof(_Fmt) << 16) | (ord("V") << 8) | 5
# VIDIOC_STREAMON = _IOW('V', 18, int). Streaming marks this opener as the
# writer, so closing the camera restores it for the next Live start.
_VIDIOC_STREAMON = (1 << 30) | (ctypes.sizeof(ctypes.c_int) << 16) | (ord("V") << 8) | 18
_YUYV = 0x56595559


def publish(frame: np.ndarray) -> None:
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[0] < 2 or frame.shape[1] < 2:
        return
    # The laptop path uses the HDMI port. This device is only for Meet on this PC.
    if not os.path.exists(_DEVICE):
        return
    _ensure_thread()
    try:
        _QUEUE.put_nowait(frame)
    except queue.Full:
        try:
            _QUEUE.get_nowait()
        except queue.Empty:
            pass
        try:
            _QUEUE.put_nowait(frame)
        except queue.Full:
            pass


def close() -> None:
    _STOP.set()
    thread = _THREAD
    if thread is not None and thread.is_alive():
        thread.join(timeout=2)


def _ensure_thread() -> None:
    global _THREAD
    with _LOCK:
        if _THREAD is not None and _THREAD.is_alive():
            return
        _STOP.clear()
        _THREAD = threading.Thread(target=_writer, name="virtual-cam", daemon=True)
        _THREAD.start()


def _bgr_to_yuyv(frame: np.ndarray) -> bytes:
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    y = yuv[:, :, 0]
    u = yuv[:, 0::2, 1]
    v = yuv[:, 0::2, 2]
    height, width = y.shape
    packed = np.empty((height, width * 2), np.uint8)
    packed[:, 0::4] = y[:, 0::2]
    packed[:, 1::4] = u
    packed[:, 2::4] = y[:, 1::2]
    packed[:, 3::4] = v
    return packed.tobytes()


def _open_camera(width: int, height: int):
    if ctypes.sizeof(_Fmt) != 208:
        print("[virtual-cam] unexpected format size", flush=True)
        return None
    fd = os.open(_DEVICE, os.O_RDWR)
    fmt = _Fmt()
    fmt.type = 2  # V4L2_BUF_TYPE_VIDEO_OUTPUT
    fmt.fmt.pix.width = width
    fmt.fmt.pix.height = height
    fmt.fmt.pix.pixelformat = _YUYV
    fmt.fmt.pix.field = 1  # V4L2_FIELD_NONE
    try:
        fcntl.ioctl(fd, _VIDIOC_S_FMT, fmt)
    except OSError as exc:
        os.close(fd)
        print(f"[virtual-cam] camera is not accepting video ({exc})", flush=True)
        return None
    if int(fmt.fmt.pix.sizeimage) <= 0:
        os.close(fd)
        print("[virtual-cam] camera did not accept a picture size", flush=True)
        return None
    buf_type = ctypes.c_int(2)  # V4L2_BUF_TYPE_VIDEO_OUTPUT
    try:
        fcntl.ioctl(fd, _VIDIOC_STREAMON, buf_type)
    except OSError as exc:
        os.close(fd)
        print(f"[virtual-cam] camera did not start ({exc})", flush=True)
        return None
    print(f"[virtual-cam] {_DEVICE} is {width}x{height} for Meet", flush=True)
    return fd


def _writer() -> None:
    fd = None
    size = None
    try:
        while not _STOP.is_set():
            try:
                frame = _QUEUE.get(timeout=0.2)
            except queue.Empty:
                continue
            height, width = frame.shape[:2]
            width -= width % 2
            height -= height % 2
            if width < 2 or height < 2:
                continue
            if fd is None or size != (width, height):
                if fd is not None:
                    os.close(fd)
                    fd = None
                fd = _open_camera(width, height)
                size = (width, height) if fd is not None else None
                if fd is None:
                    # Do not keep poking a stuck camera. The next Live start retries.
                    return
            try:
                os.write(fd, _bgr_to_yuyv(np.ascontiguousarray(frame[:height, :width])))
            except OSError as exc:
                print(f"[virtual-cam] write failed ({exc})", flush=True)
                os.close(fd)
                fd = None
                size = None
                return
    finally:
        if fd is not None:
            os.close(fd)
