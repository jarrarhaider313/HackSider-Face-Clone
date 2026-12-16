import unittest

import numpy as np

from modules.processors.frame.occluder import (
    apply_hand_hide,
    hand_mask_from_points,
    plausible_hand,
)


def _hand_points() -> np.ndarray:
    pts = np.zeros((21, 2), np.float32)
    pts[0] = [40, 90]
    pts[5] = [28, 60]
    pts[9] = [40, 54]
    pts[13] = [52, 58]
    pts[17] = [64, 66]
    pts[4] = [18, 24]
    pts[8] = [30, 12]
    pts[12] = [42, 8]
    pts[16] = [54, 14]
    pts[20] = [68, 24]
    for tip, mcp in ((4, 5), (8, 5), (12, 9), (16, 13), (20, 17)):
        pts[tip - 2] = (pts[tip] * 0.5) + (pts[mcp] * 0.5)
        pts[tip - 1] = (pts[tip] * 0.75) + (pts[mcp] * 0.25)
    return pts


class HandOccluderTest(unittest.TestCase):
    def test_a_real_hand_shape_is_kept_and_a_blob_is_not(self):
        self.assertTrue(plausible_hand(_hand_points()))
        blob = np.tile(np.array([[30.0, 30.0]]), (21, 1))
        blob[12] = [32.0, 10.0]
        self.assertFalse(plausible_hand(blob))

    def test_hand_silhouette_stays_on_the_hand(self):
        mask = hand_mask_from_points(120, 200, [_hand_points()])
        self.assertEqual(int(mask[70, 45]), 255)
        self.assertEqual(int(mask[10, 180]), 0)

    def test_hand_region_is_removed_from_the_blend(self):
        alpha = np.full((8, 8), 255, dtype=np.uint8)
        hide = np.zeros((8, 8), dtype=np.uint8)
        hide[:, :4] = 255
        masked = apply_hand_hide(alpha, hide)
        self.assertEqual(int(masked[:, :4].max()), 0)
        self.assertEqual(int(masked[:, 4:].min()), 255)

    def test_no_hand_leaves_the_blend_untouched(self):
        alpha = np.full((4, 4), 200, dtype=np.uint8)
        self.assertIs(apply_hand_hide(alpha, None), alpha)
        self.assertIs(apply_hand_hide(alpha, np.zeros((4, 4), np.uint8)), alpha)


if __name__ == "__main__":
    unittest.main()
