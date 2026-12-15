"""A Mac on the same Wi-Fi can publish its camera with mac-camera.sh.

The laptop sends a small UDP beacon. This module remembers the newest one
so Live mode can open the stream as a normal camera.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from typing import Optional

BEACON_PORT = 47821
PREFIX = "DLC-MAC-CAM"
PC_PREFIX = "DLC-PC-CAM"
STREAM_PORT = 8899
# Index used in the camera dropdown. Negative so it never matches /dev/videoN.
NETWORK_INDEX = -1


def listen_url() -> str:
    """UDP listen address for the laptop camera.

    fifo_size is MPEG-TS packets of 188 bytes. FFmpeg's default is about
    ten seconds of video, which is the delay people feel while the GPU
    sits idle. 480 packets is about 50ms at the 14 Mbps Full HD stream.
    """
    return (
        f"udp://0.0.0.0:{STREAM_PORT}"
        "?fifo_size=480&overrun_nonfatal=1&buffer_size=262144"
        "&pkt_size=1316&reuse=1"
    )

_lock = threading.Lock()
_url: Optional[str] = None
_seen = 0.0
_started = False


def _url_file() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "mac-camera.url")


def _read_file() -> Optional[str]:
    try:
        text = open(_url_file(), encoding="utf-8").read().strip().splitlines()[0].strip()
    except (OSError, IndexError):
        return None
    if text.startswith(("tcp://", "udp://", "rtsp://", "http://")):
        return text
    return None


def _lan_ip() -> str:
    """Address of this PC on the Wi-Fi the laptop is using."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        try:
            sock.connect(("192.168.100.1", 9))
        except OSError:
            sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "0.0.0.0"
    finally:
        sock.close()


def _announce() -> None:
    """Tell the laptop where to send frames. TCP made the laptop wait for us."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    while True:
        message = f"{PC_PREFIX} {_lan_ip()} {STREAM_PORT}\n".encode()
        try:
            sock.sendto(message, ("255.255.255.255", BEACON_PORT))
        except OSError:
            pass
        time.sleep(0.4)


def _listen() -> None:
    global _url, _seen
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("", BEACON_PORT))
    except OSError as exc:
        print(f"[mac-camera] could not listen for the laptop: {exc}", flush=True)
        return
    sock.settimeout(1.0)
    while True:
        try:
            data, addr = sock.recvfrom(512)
        except socket.timeout:
            continue
        except OSError:
            return
        text = data.decode("utf-8", "replace").strip()
        parts = text.split()
        if len(parts) < 3 or parts[0] != PREFIX:
            continue
        port = parts[2]
        if not port.isdigit():
            continue
        # The packet's source address is the laptop's address on this Wi-Fi.
        ip = addr[0]
        if ip.startswith("127."):
            ip = parts[1]
        # The laptop pushes frames here. We do not open a TCP connection
        # back to it, because that socket was holding old video.
        url = listen_url()
        with _lock:
            changed = url != _url
            _url = url
            _seen = time.time()
        if changed:
            print(f"[mac-camera] laptop {ip} sending to {url}", flush=True)


def start() -> None:
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=_listen, name="mac-camera-beacon", daemon=True).start()
    threading.Thread(target=_announce, name="mac-camera-announce", daemon=True).start()


def current_url(wait: float = 0.0) -> Optional[str]:
    """Return the laptop stream URL, or a URL saved in mac-camera.url."""
    start()
    deadline = time.time() + max(0.0, wait)
    while True:
        with _lock:
            if _url and (time.time() - _seen) < 8:
                return _url
        saved = _read_file()
        if saved:
            return saved
        if time.time() >= deadline:
            return None
        time.sleep(0.1)
