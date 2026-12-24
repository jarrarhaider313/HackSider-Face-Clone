import cv2
import numpy as np
from modules.typing import Face


def aligned_shape_alpha(face: Face, matrix: np.ndarray, size: int) -> np.ndarray | None:
    """Feathered mask of this face's outline, in the aligned crop.

    ``matrix`` maps frame coordinates into the crop. The result follows the
    jaw and cheeks instead of a circle, which is what made the swap look
    like a filter floating on the head.
    """
    landmarks = getattr(face, "landmark_2d_106", None)
    if (
        not isinstance(landmarks, np.ndarray)
        or landmarks.shape[0] < 106
        or not np.all(np.isfinite(landmarks))
    ):
        return None
    points = landmarks.astype(np.float32)
    outline = points[0:33]
    brows = points[33:43]
    chin = points[16]
    brow_center = np.mean(brows, axis=0)
    upward = brow_center - chin
    length = float(np.linalg.norm(upward))
    if length > 1.0 and np.all(np.isfinite(brows)):
        upward /= length
        forehead = brows + upward * (length * 0.45)
        outline = np.vstack((outline, forehead))
    # Keep both lips and the crease under the lower lip fully covered.
    # The soft edge belongs on the chin, not across the mouth.
    mouth = points[52:72]
    if float(np.ptp(mouth)) > 1.0:
        mouth_center = np.mean(mouth, axis=0)
        downward = chin - mouth_center
        drop = float(np.linalg.norm(downward))
        outline = np.vstack((outline, mouth))
        if drop > 1.0:
            downward /= drop
            lower_lip = mouth[mouth[:, 1] >= mouth_center[1]]
            if len(lower_lip) == 0:
                lower_lip = mouth
            outline = np.vstack((
                outline,
                lower_lip + downward * (drop * 0.35),
                chin + downward * (drop * 0.28),
            ))
    aligned = cv2.transform(outline.reshape(1, -1, 2), matrix).reshape(-1, 2)
    if not np.all(np.isfinite(aligned)):
        return None
    hull = cv2.convexHull(aligned)
    if hull is None or len(hull) < 3:
        return None
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull.astype(np.int32), 255)
    inset = max(3, int(round(size * 0.012)))
    if inset % 2 == 0:
        inset += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inset, inset))
    mask = cv2.erode(mask, kernel)
    blur = max(3, int(round(size * 0.07)))
    if blur % 2 == 0:
        blur += 1
    mask = cv2.GaussianBlur(mask, (blur, blur), size * 0.018)
    if int(mask.max()) < 128:
        return None
    return mask


def restore_real_lips(swapped: np.ndarray, original: np.ndarray, face: Face) -> np.ndarray:
    """Put the camera's own lips back onto the swapped face.

    The swap model redraws the mouth, and that drawing does not follow
    speech. The real lip pixels stay fully original. Only the skin just
    outside the lips is blended, so the seam is not a line across the mouth.
    """
    landmarks = getattr(face, "landmark_2d_106", None)
    if (
        not isinstance(landmarks, np.ndarray)
        or landmarks.shape[0] < 64
        or swapped.shape[:2] != original.shape[:2]
    ):
        return swapped
    outer = np.asarray(landmarks[52:64], dtype=np.float32)
    if outer.shape != (12, 2) or not np.all(np.isfinite(outer)):
        return swapped
    center = outer.mean(axis=0)
    from modules.camera_lane import value
    size = float(value("mouth_mask_size", 0.0) or 0.0)
    extra = max(0.0, min(1.0, size / 100.0))
    expand = 1.34 + extra * 1.4
    chin = 1.0 + extra * 1.4
    delta = outer - center
    scaled = np.empty_like(outer)
    scaled[:, 0] = center[0] + delta[:, 0] * expand
    downward = delta[:, 1] > 0
    scaled[:, 1] = center[1] + delta[:, 1] * np.where(downward, expand * chin, expand)

    height, width = swapped.shape[:2]
    span = float(max(scaled[:, 0].max() - scaled[:, 0].min(), 8.0))
    pad = int(round(span * 0.45))
    min_x = max(0, int(np.floor(scaled[:, 0].min())) - pad)
    min_y = max(0, int(np.floor(scaled[:, 1].min())) - pad)
    max_x = min(width, int(np.ceil(scaled[:, 0].max())) + pad)
    max_y = min(height, int(np.ceil(scaled[:, 1].max())) + pad)
    if max_x - min_x < 4 or max_y - min_y < 4:
        return swapped

    mask = np.zeros((max_y - min_y, max_x - min_x), np.float32)
    polygon = np.round(scaled - (min_x, min_y)).astype(np.int32)
    cv2.fillPoly(mask, [polygon], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), span * 0.16)
    peak = float(mask.max())
    if peak < 0.2:
        return swapped
    mask /= peak
    mask_bgr = mask[:, :, None]
    swapped_roi = swapped[min_y:max_y, min_x:max_x].astype(np.float32)
    original_roi = original[min_y:max_y, min_x:max_x].astype(np.float32)
    swapped[min_y:max_y, min_x:max_x] = (
        original_roi * mask_bgr + swapped_roi * (1.0 - mask_bgr)
    ).astype(np.uint8)
    return swapped
