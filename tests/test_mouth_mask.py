"""The real mouth should meet the clone without a hard, flickering seam."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import modules.processors.frame.face_swapper as face_swapper  # noqa: E402


class MouthLandmarkSteadyTest(unittest.TestCase):
    def setUp(self):
        face_swapper._MOUTH_LANDMARKS_PREV = None

    def test_a_turn_of_the_mouth_follows_without_a_pop(self):
        base = np.array([[0, 0], [20, 0], [20, 10], [0, 10]], np.float32)
        face_swapper._steady_mouth_landmarks(base)
        spoken = face_swapper._steady_mouth_landmarks(base + [8, 0])
        # Mostly this frame, so speech is not left behind, and not snapped
        # to the raw point, which flashes the beard on a turn.
        self.assertGreater(float(spoken[0, 0]), 5.0)
        self.assertLess(float(spoken[0, 0]), 8.0)

    def test_a_large_move_is_taken_whole(self):
        base = np.array([[0, 0], [20, 0], [20, 10], [0, 10]], np.float32)
        face_swapper._steady_mouth_landmarks(base)
        jumped = face_swapper._steady_mouth_landmarks(base + [80, 0])
        self.assertAlmostEqual(float(jumped[0, 0]), 80.0)


class MouthBlendTest(unittest.TestCase):
    def test_the_lip_center_stays_real_and_the_edge_is_between(self):
        clone = np.full((80, 80, 3), 180, np.uint8)
        real = np.full((80, 80, 3), 30, np.uint8)
        polygon = np.array([[30, 30], [50, 30], [50, 50], [30, 50]], np.int32)
        out = face_swapper.apply_mouth_area(
            clone.copy(), real, (0, 0, 80, 80), np.zeros((80, 80), np.uint8), polygon
        )
        self.assertLess(int(out[40, 40, 0]), 50)
        self.assertGreater(int(out[0, 0, 0]), 160)
        edge = int(out[40, 28, 0])
        self.assertGreater(edge, 50)
        self.assertLess(edge, 160)


class BeardCoverageTest(unittest.TestCase):
    def test_the_chin_is_covered_and_the_crop_corner_is_clear(self):
        face_swapper._paste_cache["alpha_size"] = 0
        face_swapper._paste_cache["soft_alpha"] = None
        mask = face_swapper._get_soft_alpha(128)
        self.assertGreater(int(mask[120, 64]), 200)
        self.assertLess(int(mask[0, 0]), 20)
        # Forehead center is solid. The top border and the temples stay
        # clear, which is where the dark crop edge was showing.
        self.assertGreater(int(mask[28, 64]), 240)
        self.assertLess(int(mask[4, 64]), 20)
        self.assertLess(int(mask[24, 12]), 20)
        # Jaw sides are the side beard seen on a turn. The cheek itself
        # is solid, so that edge does not flicker.
        self.assertGreater(int(mask[88, 18]), 200)
        self.assertGreater(int(mask[56, 18]), 240)


if __name__ == "__main__":
    unittest.main()
