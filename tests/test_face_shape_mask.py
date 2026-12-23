import unittest

import numpy as np

from modules.processors.frame.face_masking import aligned_shape_alpha, restore_real_lips


class _Face:
    def __init__(self, landmarks):
        self.landmark_2d_106 = landmarks


class FaceShapeMaskTest(unittest.TestCase):
    def test_mask_follows_the_jaw_instead_of_a_circle(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        angles = np.linspace(0, 2 * np.pi, 33, endpoint=False)
        landmarks[0:33, 0] = 100 + 30 * np.cos(angles)
        landmarks[0:33, 1] = 100 + 55 * np.sin(angles)
        landmarks[16] = (100, 155)
        landmarks[33:43, 0] = np.linspace(80, 120, 10)
        landmarks[33:43, 1] = 50
        matrix = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        mask = aligned_shape_alpha(_Face(landmarks), matrix, 200)
        self.assertIsNotNone(mask)
        self.assertGreater(int(mask[100, 100]), 200)
        # A circle of radius 0.44*200 centered in the crop covers this
        # cheek point. The jaw outline does not.
        self.assertEqual(int(mask[100, 20]), 0)

    def test_lips_and_the_crease_under_them_stay_covered(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        angles = np.linspace(0, 2 * np.pi, 33, endpoint=False)
        landmarks[0:33, 0] = 100 + 40 * np.cos(angles)
        landmarks[0:33, 1] = 110 + 60 * np.sin(angles)
        landmarks[16] = (100, 168)
        landmarks[33:43, 0] = np.linspace(80, 120, 10)
        landmarks[33:43, 1] = 60
        lip = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        landmarks[52:72, 0] = 100 + 16 * np.cos(lip)
        landmarks[52:72, 1] = 130 + 8 * np.sin(lip)
        matrix = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        mask = aligned_shape_alpha(_Face(landmarks), matrix, 220)
        self.assertIsNotNone(mask)
        self.assertGreater(int(mask[130, 100]), 200)
        self.assertGreater(int(mask[148, 100]), 200)
        self.assertEqual(int(mask[130, 20]), 0)

    def test_real_lips_replace_the_swapped_mouth_only(self):
        landmarks = np.zeros((106, 2), dtype=np.float32)
        lip = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        landmarks[52:64, 0] = 100 + 18 * np.cos(lip)
        landmarks[52:64, 1] = 120 + 8 * np.sin(lip)
        swapped = np.zeros((200, 200, 3), np.uint8)
        original = np.full((200, 200, 3), 220, np.uint8)
        out = restore_real_lips(swapped, original, _Face(landmarks))
        self.assertGreater(int(out[120, 100, 0]), 200)
        self.assertEqual(int(out[20, 20, 0]), 0)

    def test_missing_landmarks_leave_the_round_mask_in_place(self):
        matrix = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        self.assertIsNone(aligned_shape_alpha(_Face(None), matrix, 128))


if __name__ == "__main__":
    unittest.main()
