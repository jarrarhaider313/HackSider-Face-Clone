"""Keep a hand in front of the face from receiving the swap.

Tracks the hand itself (MediaPipe hand landmarks) and punches only that
silhouette out of the blend. With no hand in frame the face mask is left
alone, so head movement does not flicker.
"""

import os
import threading

import cv2
import numpy as np

_HIDE: np.ndarray | None = None
_DETECTOR = None
_FAILED = False
_HAND_STREAK = 0
_HAND_LOCK = threading.Lock()

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# Wrist out to each fingertip.
_FINGERS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)


def hand_mask_from_points(height: int, width: int, hands) -> np.ndarray | None:
    """Filled hand silhouette. ``hands`` is a list of (21, 2) pixel points."""
    mask = np.zeros((height, width), np.uint8)
    drawn = False
    for raw in hands:
        pts = np.asarray(raw, np.float32)
        if pts.shape != (21, 2):
            continue
        palm = float(np.linalg.norm(pts[5] - pts[17]))
        if palm < 2.0:
            continue
        center = pts.mean(axis=0)
        pts = center + (pts - center) * 1.12
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
        hull = cv2.convexHull(np.round(pts).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
        thickness = max(3, int(round(palm * 0.45)))
        for chain in _FINGERS:
            cv2.polylines(
                mask, [np.round(pts[list(chain)]).astype(np.int32)],
                False, 255, thickness, cv2.LINE_AA,
            )
        drawn = True
    if not drawn:
        return None
    span = max(3, int(round(min(height, width) * 0.012)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (span * 2 + 1, span * 2 + 1))
    solid = cv2.dilate(mask, kernel)
    # Feather sits outside the hand. The hand interior stays fully hidden.
    soft = cv2.GaussianBlur(solid, (0, 0), 1.5)
    return np.maximum(solid, soft)


def plausible_hand(points) -> bool:
    """Drop detections that are not shaped like a hand.

    A bare face sometimes produces a tiny, stretched blob. A real hand has a
    palm and a middle finger in a narrow range of proportions.
    """
    pts = np.asarray(points, np.float32)
    if pts.shape != (21, 2):
        return False
    palm = float(np.linalg.norm(pts[5] - pts[17]))
    if palm < 18.0:
        return False
    finger = float(np.linalg.norm(pts[12] - pts[9])) / palm
    reach = float(np.linalg.norm(pts[12] - pts[0])) / palm
    return 0.35 <= finger <= 2.6 and 1.0 <= reach <= 4.8


def _patch_protobuf() -> None:
    """MediaPipe 0.10 still calls an API protobuf 5 and later removed."""
    import google.protobuf.message_factory as message_factory

    if not hasattr(message_factory.MessageFactory, "GetPrototype"):
        message_factory.MessageFactory.GetPrototype = (
            lambda self, descriptor: message_factory.GetMessageClass(descriptor)
        )


def _detector():
    global _DETECTOR, _FAILED
    if _DETECTOR is not None or _FAILED:
        return _DETECTOR
    try:
        _patch_protobuf()
        os.environ.setdefault("GLOG_minloglevel", "2")
        import mediapipe as mp
        from modules.model_downloader import ensure_url

        path = ensure_url("hand_landmarker.task", _MODEL_URL)
        if not path:
            _FAILED = True
            return None
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=path,
                delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        _DETECTOR = mp.tasks.vision.HandLandmarker.create_from_options(options)
    except Exception as exc:
        print(f"[occluder] hand tracking unavailable: {exc}")
        _FAILED = True
        return None
    return _DETECTOR


def _lane_state():
    from modules.camera_lane import current
    return current()


def _set_hide(mask: np.ndarray | None, streak: int) -> None:
    global _HIDE, _HAND_STREAK
    lane = _lane_state()
    if lane is not None:
        lane.hide_mask = mask
        lane.hand_streak = streak
        return
    _HIDE = mask
    _HAND_STREAK = streak


def _hide_mask() -> np.ndarray | None:
    lane = _lane_state()
    if lane is not None:
        return lane.hide_mask
    return _HIDE


def _hand_streak() -> int:
    lane = _lane_state()
    if lane is not None:
        return int(lane.hand_streak)
    return _HAND_STREAK


def prepare(frame: np.ndarray) -> None:
    """Find hands on this camera frame. Call once, before the swap."""
    _set_hide(None, _hand_streak())
    if frame is None or frame.ndim < 2 or frame.shape[0] < 64 or frame.shape[1] < 64:
        _set_hide(None, 0)
        return
    detector = _detector()
    if detector is None:
        return
    import mediapipe as mp

    height, width = frame.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    try:
        # The hand landmarker is one shared CPU model. Lock only the detect
        # call so the other camera can keep capturing and pasting.
        with _HAND_LOCK:
            result = detector.detect(image)
    except Exception:
        _set_hide(None, 0)
        return
    if not result.hand_landmarks:
        _set_hide(None, 0)
        return
    hands = []
    labels = result.handedness or []
    for index, hand in enumerate(result.hand_landmarks):
        score = labels[index][0].score if index < len(labels) and labels[index] else 0.0
        if score < 0.7:
            continue
        points = [[lm.x * width, lm.y * height] for lm in hand]
        if plausible_hand(points):
            hands.append(points)
    mask = hand_mask_from_points(height, width, hands)
    if mask is None:
        _set_hide(None, 0)
        return
    # One stray detection must not punch a hole in the mouth.
    streak = _hand_streak() + 1
    _set_hide(mask if streak >= 2 else None, streak)


def hand_overlaps(face) -> bool:
    """True when the current hand mask covers this face."""
    hide = _hide_mask()
    if hide is None or face is None:
        return False
    bbox = getattr(face, "bbox", None)
    if not isinstance(bbox, np.ndarray) or bbox.shape[0] < 4:
        return False
    height, width = hide.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    pad_x = (x2 - x1) * 0.15
    pad_y = (y2 - y1) * 0.15
    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))
    x2 = min(width, int(x2 + pad_x))
    y2 = min(height, int(y2 + pad_y))
    if x1 >= x2 or y1 >= y2:
        return False
    return int(hide[y1:y2, x1:x2].max()) >= 128


def apply_hand_hide(alpha: np.ndarray, hide: np.ndarray | None) -> np.ndarray:
    if hide is None or hide.shape[:2] != alpha.shape[:2] or int(hide.max()) == 0:
        return alpha
    keep = (255.0 - hide.astype(np.float32)) * (1.0 / 255.0)
    return np.clip(alpha.astype(np.float32) * keep, 0, 255).astype(np.uint8)


def punch_hand(alpha: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    hide = _hide_mask()
    if hide is None:
        return alpha
    return apply_hand_hide(alpha, hide[y1:y2, x1:x2])
