import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from modules.processors.frame.face_enhancer import should_refresh_enhancement
from modules.ui import _PoseStabilizer, _follow_face


class _Face:
    def __init__(self):
        self.kps = np.array(
            [[30, 40], [36, 40], [33, 46], [28, 52], [38, 52]],
            dtype=np.float32,
        )
        self.landmark_2d_106 = np.vstack(
            [self.kps, np.tile(self.kps[2], (101, 1))]
        ).astype(np.float32)
        self.bbox = np.array([18, 28, 48, 62], dtype=np.float32)


def _blob(center_x: int) -> np.ndarray:
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    cv2.circle(image, (center_x, 40), 14, (240, 240, 240), -1)
    return image


class FollowFaceTest(unittest.TestCase):
    def test_fast_sideways_motion_moves_the_cached_face(self):
        before = _blob(33)
        after = _blob(48)
        face = _Face()
        gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
        _follow_face(gray, after, face)
        self.assertGreater(float(np.mean(face.kps[:, 0])), 40.0)
        self.assertGreater(float(face.bbox[0]), 25.0)

    def test_a_face_without_points_is_left_alone(self):
        face = object()
        gray = _follow_face(None, _blob(33), face)
        self.assertEqual(gray.shape, (80, 100))


class PoseStabilizerTest(unittest.TestCase):
    def test_a_still_face_does_not_shake(self):
        stabilizer = _PoseStabilizer()
        face = _Face()
        face.landmark_2d_106 = np.zeros((106, 2), np.float32)
        face.landmark_2d_106[:5] = face.kps
        face.landmark_2d_106[52:72] = [40, 55]
        stabilizer.apply(face)
        settled = face.kps.copy()
        mouth = face.landmark_2d_106[52:72].copy()
        face.kps = settled + np.array([0.4, -0.3], np.float32)
        face.landmark_2d_106 = face.landmark_2d_106.copy()
        face.landmark_2d_106[52:72] = mouth + np.array([0.6, -0.4], np.float32)
        stabilizer.apply(face)
        self.assertLess(float(np.max(np.abs(face.kps - settled))), 0.15)
        self.assertLess(float(np.max(np.abs(face.landmark_2d_106[52:72] - mouth))), 0.15)

    def test_a_real_turn_is_followed(self):
        stabilizer = _PoseStabilizer()
        face = _Face()
        stabilizer.apply(face)
        origin = float(face.kps[0, 0])
        face.kps = face.kps + np.array([12.0, 0.0], np.float32)
        stabilizer.apply(face)
        self.assertGreater(float(face.kps[0, 0]) - origin, 6.0)


class EnhancementHoldTest(unittest.TestCase):
    def test_a_still_face_keeps_the_last_enhancement(self):
        self.assertFalse(should_refresh_enhancement(False, True, 2))
        self.assertFalse(should_refresh_enhancement(False, True, 3))

    def test_motion_refreshes_on_the_interval(self):
        self.assertTrue(should_refresh_enhancement(True, False, 1))
        self.assertTrue(should_refresh_enhancement(True, True, 2))
        self.assertFalse(should_refresh_enhancement(True, True, 3))


if __name__ == "__main__":
    unittest.main()
