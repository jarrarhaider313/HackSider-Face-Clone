"""A hand in front of the face must stay from the camera, not the swap."""
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import modules.processors.frame.face_swapper as face_swapper  # noqa: E402


class OcclusionSteadyTest(unittest.TestCase):
    def setUp(self):
        face_swapper._OCCLUSION_PREV = None

    def test_removing_the_hand_does_not_restore_the_swap_in_one_frame(self):
        covered = np.zeros((8, 8), np.float32)
        face_swapper._steady_occlusion(covered)
        revealed = face_swapper._steady_occlusion(np.ones((8, 8), np.float32))
        # The hard edge treats anything below 0.5 as still covered.
        self.assertLess(float(revealed.max()), 0.5)

    def test_a_hand_covers_the_swap_on_the_same_frame(self):
        face_swapper._steady_occlusion(np.ones((8, 8), np.float32))
        covered = face_swapper._steady_occlusion(np.zeros((8, 8), np.float32))
        self.assertLess(float(covered.max()), 0.5)

    def test_an_uncertain_dip_keeps_the_swap(self):
        face_swapper._steady_occlusion(np.ones((8, 8), np.float32))
        dipped = face_swapper._steady_occlusion(np.full((8, 8), 0.45, np.float32))
        self.assertGreaterEqual(float(dipped.min()), 0.5)

    def test_a_speck_on_the_cheek_does_not_open(self):
        face_swapper._steady_occlusion(np.ones((32, 32), np.float32))
        speck = np.ones((32, 32), np.float32)
        speck[16, 16] = 0.0
        out = face_swapper._steady_occlusion(speck)
        self.assertGreaterEqual(float(out[16, 16]), 0.5)

    def test_the_face_behind_a_hand_does_not_open_in_one_frame(self):
        face_swapper._steady_occlusion(np.ones((8, 8), np.float32))
        behind = face_swapper._steady_occlusion(np.full((8, 8), 0.32, np.float32))
        self.assertGreaterEqual(float(behind.min()), 0.5)


class OcclusionPasteTest(unittest.TestCase):
    def test_covered_pixels_stay_from_the_camera(self):
        frame = np.full((64, 64, 3), 20, np.uint8)
        fake = np.full((32, 32, 3), 220, np.uint8)
        # Aligned (0, 0) lands on frame (0, 0). The left half of the crop is
        # the hand; the right half is open face.
        affine = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
        occlusion = np.zeros((32, 32), np.uint8)
        occlusion[:, 16:] = 255
        with patch.object(face_swapper, "_occlusion_alpha", return_value=occlusion):
            out = face_swapper._fast_paste_back(frame.copy(), fake, fake, affine)
        self.assertLess(int(out[16, 8, 0]), 40)
        self.assertGreater(int(out[16, 24, 0]), 150)
