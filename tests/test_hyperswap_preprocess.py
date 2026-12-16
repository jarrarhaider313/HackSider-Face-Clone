import unittest

import numpy as np

from modules.processors.frame.face_swapper import _swap_aligned_face
from modules.processors.frame.swap_models import (
    alphaface_bgr,
    alphaface_blob,
    alphaface_embedding,
    hyperswap_bgr,
    hyperswap_blob,
    normalize_swap_key,
)


class _AlignedOnly:
    def infer_aligned(self, source_face, aligned):
        return aligned


class TestHyperSwapPrep(unittest.TestCase):
    def test_blob_is_nchw_in_minus_one_to_one(self):
        image = np.full((256, 256, 3), 255, dtype=np.uint8)
        blob = hyperswap_blob(image)
        self.assertEqual(blob.shape, (1, 3, 256, 256))
        self.assertTrue(np.allclose(blob, 1.0))

    def test_denorm_recovers_mid_gray(self):
        image = np.full((256, 256, 3), 128, dtype=np.uint8)
        restored = hyperswap_bgr(hyperswap_blob(image))
        self.assertEqual(restored.shape, (256, 256, 3))
        self.assertLessEqual(int(np.max(np.abs(restored.astype(np.int16) - 128))), 1)

    def test_unknown_model_stays_on_inswapper(self):
        self.assertEqual(normalize_swap_key("not-a-model"), "inswapper_128_fp16")
        self.assertEqual(normalize_swap_key("hyperswap_1b_256"), "hyperswap_1b_256")
        self.assertEqual(normalize_swap_key("alphaface_256"), "alphaface_256")

    def test_alphaface_crop_is_rgb_zero_to_one(self):
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        image[:, :] = (0, 0, 255)
        blob = alphaface_blob(image)
        self.assertEqual(blob.shape, (1, 3, 256, 256))
        self.assertTrue(np.allclose(blob[0, 0], 1.0))
        self.assertTrue(np.allclose(blob[0, 1], 0.0))
        restored = alphaface_bgr(blob)
        self.assertLessEqual(int(np.max(np.abs(restored[:, :, 2].astype(np.int16) - 255))), 1)

    def test_alphaface_uses_the_raw_embedding(self):
        class Face:
            embedding = np.arange(512, dtype=np.float32)
            normed_embedding = np.ones(512, dtype=np.float32)

        embedding = alphaface_embedding(Face())
        self.assertEqual(embedding.shape, (1, 512))
        self.assertTrue(np.allclose(embedding, Face.embedding.reshape(1, -1)))

    def test_aligned_path_skips_emap_when_absent(self):
        crop = np.zeros((256, 256, 3), dtype=np.uint8)
        swapped = _swap_aligned_face(_AlignedOnly(), object(), crop)
        self.assertIs(swapped, crop)


if __name__ == "__main__":
    unittest.main()
