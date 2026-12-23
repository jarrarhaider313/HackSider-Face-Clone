import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import face_analyser


class _Detector:
    def __init__(self):
        self.calls = []

    def detect(self, frame, max_num=0, metric="default"):
        self.calls.append(frame.shape[:2])
        height, width = frame.shape[:2]
        # The camera frame itself has no detection. The padded retry does,
        # with the box sitting on the right edge of the padded image.
        if len(self.calls) == 1:
            return np.zeros((0, 5), dtype=np.float32), None
        # The camera frame is 160 px wide. Its right edge sits `pad` pixels
        # in from the padded image, and the box ends on that edge.
        pad = (width - 160) // 2
        box = np.array([[pad + 110, pad + 20, pad + 160, pad + 80, 0.72]], dtype=np.float32)
        kps = np.array([[[pad + 140, pad + 40]] * 5], dtype=np.float32)
        return box, kps


class EdgeFaceDetectTest(unittest.TestCase):
    def test_padded_retry_finds_a_face_cut_by_the_edge(self):
        detector = _Detector()
        analyser = type("Analyser", (), {"det_model": detector})()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        with patch.object(face_analyser, "get_face_analyser", lambda: analyser):
            face = face_analyser.detect_one_face_fast(frame)
        self.assertIsNotNone(face)
        self.assertEqual(len(detector.calls), 2)
        pad = max(48, min(frame.shape[:2]) // 8)
        self.assertEqual(detector.calls[1], (120 + 2 * pad, 160 + 2 * pad))
        # Shifted back onto the camera frame, still against the right edge.
        self.assertGreater(float(face.bbox[2]), 150)
        self.assertLess(float(face.bbox[0]), 160)

    def test_a_recovered_face_away_from_the_edge_is_ignored(self):
        class _CenterDetector:
            def __init__(self):
                self.calls = 0

            def detect(self, frame, max_num=0, metric="default"):
                self.calls += 1
                if self.calls == 1:
                    return np.zeros((0, 5), dtype=np.float32), None
                # After the pad is removed this box sits in the middle of
                # the camera frame, so it is not an edge face.
                box = np.array([[108, 88, 148, 128, 0.8]], dtype=np.float32)
                kps = np.array([[[128, 108]] * 5], dtype=np.float32)
                return box, kps

        detector = _CenterDetector()
        analyser = type("Analyser", (), {"det_model": detector})()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        with patch.object(face_analyser, "get_face_analyser", lambda: analyser):
            face = face_analyser.detect_one_face_fast(frame)
        self.assertIsNone(face)


if __name__ == "__main__":
    unittest.main()
