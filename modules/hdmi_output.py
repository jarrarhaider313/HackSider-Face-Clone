"""Send the live picture out of the HDMI port.

A USB capture card on that port is an ordinary webcam to a laptop, so Meet
can select it without any software on the laptop. This module only decides
which HDMI output to use. The window that fills it lives in the UI.
"""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

_GEOM = re.compile(r"^(\d+)x(\d+)\+(\d+)\+(\d+)$")
_MODE = re.compile(r"^\s+(\d+)x(\d+)\s")
_monitor_name: str | None = None


@dataclass
class DisplayOutput:
    name: str
    connected: bool
    primary: bool
    width: int = 0
    height: int = 0
    x: int = 0
    y: int = 0
    modes: list[tuple[int, int]] = field(default_factory=list)
    preferred: tuple[int, int] | None = None


def parse_xrandr(text: str) -> list[DisplayOutput]:
    outputs: list[DisplayOutput] = []
    current: DisplayOutput | None = None
    for line in text.splitlines():
        if line and not line.startswith((" ", "\t")) and "connected" in line.split()[:3]:
            parts = line.split()
            current = DisplayOutput(
                name=parts[0],
                connected=parts[1] == "connected",
                primary="primary" in parts,
            )
            for part in parts:
                match = _GEOM.fullmatch(part)
                if match:
                    current.width = int(match.group(1))
                    current.height = int(match.group(2))
                    current.x = int(match.group(3))
                    current.y = int(match.group(4))
                    break
            outputs.append(current)
            continue
        if current is None:
            continue
        match = _MODE.match(line)
        if not match:
            continue
        size = (int(match.group(1)), int(match.group(2)))
        if size not in current.modes:
            current.modes.append(size)
        if "+" in line and current.preferred is None:
            current.preferred = size
    return outputs


def _overlaps(output: DisplayOutput, monitor: DisplayOutput | None) -> bool:
    if monitor is None or output.width <= 0 or monitor.width <= 0:
        return False
    return not (
        output.x + output.width <= monitor.x
        or monitor.x + monitor.width <= output.x
        or output.y + output.height <= monitor.y
        or monitor.y + monitor.height <= output.y
    )


def _query_outputs() -> list[DisplayOutput]:
    try:
        result = subprocess.run(
            ["xrandr", "--query"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse_xrandr(result.stdout)


def monitor_output(outputs: list[DisplayOutput] | None = None) -> str | None:
    """The desktop monitor. A laptop feed never uses this DisplayPort.

    GNOME can mark HDMI primary after the capture card is turned on. The
    monitor is still the DisplayPort that was driving this PC's screen.
    """
    global _monitor_name
    if outputs is None:
        outputs = _query_outputs()
    connected = [output for output in outputs if output.connected]
    primary_dp = next(
        (
            output for output in connected
            if output.primary and output.name.upper().startswith("DP")
        ),
        None,
    )
    if primary_dp is not None:
        _monitor_name = primary_dp.name
        return _monitor_name
    if _monitor_name and any(output.name == _monitor_name for output in connected):
        return _monitor_name
    displayports = [
        output for output in connected if output.name.upper().startswith("DP")
    ]
    if displayports:
        best_area = max(output.width * output.height for output in displayports)
        candidates = [
            output for output in displayports
            if output.width * output.height == best_area
        ]
        _monitor_name = sorted(candidates, key=lambda output: output.name)[0].name
        return _monitor_name
    primary = next((output for output in connected if output.primary), None)
    if primary is not None:
        _monitor_name = primary.name
        return _monitor_name
    return None


def _pick_mode(output: DisplayOutput) -> tuple[int, int] | None:
    for wanted in ((1920, 1080), (1280, 720)):
        if wanted in output.modes:
            return wanted
    if output.preferred is not None:
        return output.preferred
    return output.modes[0] if output.modes else None


def port_plan(outputs: list[DisplayOutput], prefix: str, index: int = 0):
    """Plan one laptop output. The main monitor is never used as a feed.

    ``index`` picks the first, second, or later free port of that kind, so
    camera 2 and camera 3 can each own a different DisplayPort.
    """
    prefix = prefix.upper()
    monitor_name = monitor_output(outputs)
    ports = [
        output for output in outputs
        if output.connected
        and output.name.upper().startswith(prefix)
        and output.name != monitor_name
    ]
    ports.sort(key=lambda output: output.name)
    if index < 0 or index >= len(ports):
        return None
    monitor = next((output for output in outputs if output.name == monitor_name), None)
    output = ports[index]
    if output.width > 0 and output.height > 0 and not _overlaps(output, monitor):
        return ("use", output.name, output.x, output.y, output.width, output.height)
    mode = _pick_mode(output)
    if mode is None:
        return None
    beside = _rightmost_name(outputs) or (monitor.name if monitor is not None else None)
    return ("enable", output.name, f"{mode[0]}x{mode[1]}", beside)


def laptop_feed_slot(
    slot: int, outputs: list[DisplayOutput] | None = None
) -> tuple[str, int] | None:
    """Pick the laptop port for one camera.

    HDMI is Camera 1 when that port is connected. If HDMI is not connected,
    Camera 1 uses the first free DisplayPort, and later cameras use the next
    free DisplayPorts. The monitor DisplayPort is never chosen.
    """
    if slot not in (0, 1, 2):
        return None
    if outputs is None:
        outputs = _query_outputs()
    if port_plan(outputs, "HDMI", 0) is not None:
        if slot == 0:
            return ("HDMI", 0)
        return ("DP", slot - 1)
    return ("DP", slot)


def _rightmost_name(outputs: list[DisplayOutput]) -> str | None:
    placed = [
        output for output in outputs
        if output.connected and output.width > 0 and output.height > 0
    ]
    if not placed:
        return None
    return max(placed, key=lambda output: output.x + output.width).name


def frame_for_output(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale a camera frame to fill the HDMI picture without cropping the face."""
    if width < 2 or height < 2:
        return frame
    src_h, src_w = frame.shape[:2]
    if src_w == width and src_h == height:
        return frame
    scale = min(width / src_w, height / src_h)
    out_w = max(2, int(src_w * scale) // 2 * 2)
    out_h = max(2, int(src_h * scale) // 2 * 2)
    # Lanczos keeps detail when a smaller camera frame has to fill the HDMI picture.
    resized = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    if out_w == width and out_h == height:
        return resized
    canvas = np.zeros((height, width, 3), np.uint8)
    left = (width - out_w) // 2
    top = (height - out_h) // 2
    canvas[top:top + out_h, left:left + out_w] = resized
    return canvas


def ensure_laptop_feed(slot: int) -> None:
    chosen = laptop_feed_slot(slot)
    if chosen is None:
        return
    prefix, index = chosen
    label = "hdmi" if prefix == "HDMI" else "displayport"
    _ensure_prefix(prefix, label, index)
    keep_monitor_primary()


_last_enable_by_port: dict[str, float] = {}
_last_primary_fix = 0.0


def keep_monitor_primary() -> None:
    """Keep the desktop on the monitor after a capture-card port comes up."""
    global _last_primary_fix
    outputs = _query_outputs()
    monitor = monitor_output(outputs)
    if not monitor:
        return
    primary = next((output for output in outputs if output.primary), None)
    if primary is not None and primary.name == monitor:
        return
    now = time.monotonic()
    if now - _last_primary_fix < 2:
        return
    _last_primary_fix = now
    print(f"[display] xrandr --output {monitor} --primary", flush=True)
    try:
        subprocess.run(
            ["xrandr", "--output", monitor, "--primary"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"[display] could not keep {monitor} as the monitor ({exc})", flush=True)


def _ensure_prefix(prefix: str, label: str, index: int = 0) -> None:
    outputs = _query_outputs()
    plan = port_plan(outputs, prefix, index)
    if plan is None or plan[0] != "enable":
        return
    now = time.monotonic()
    key = plan[1]
    if now - _last_enable_by_port.get(key, 0.0) < 5:
        return
    _last_enable_by_port[key] = now
    command = ["xrandr", "--output", plan[1], "--mode", plan[2]]
    if plan[3]:
        command.extend(["--right-of", plan[3]])
    print(f"[{label}]", " ".join(command), flush=True)
    try:
        subprocess.run(command, capture_output=True, text=True, timeout=4, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"[{label}] could not enable {plan[1]} ({exc})", flush=True)
