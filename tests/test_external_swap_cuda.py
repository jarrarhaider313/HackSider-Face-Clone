"""CUDA checks for the selectable 256px swap models.

Skipped unless DLC_RUN_SWAP_CUDA=1. The weight files and two face photos must
already be on disk. InSwapper is included so a model switch is checked both ways.
"""

import os
import time
import unittest

import cv2
import numpy as np

RUN = os.environ.get("DLC_RUN_SWAP_CUDA") == "1"
SOURCE_PATH = os.environ.get("DLC_SWAP_SOURCE", "/tmp/dlc-faces/a.jpg")
OTHER_PATH = os.environ.get("DLC_SWAP_OTHER", "/tmp/dlc-faces/c.png")
TARGET_PATH = os.environ.get("DLC_SWAP_TARGET", "/tmp/dlc-faces/b.jpg")
OUT_DIR = os.environ.get("DLC_SWAP_OUT", "/tmp/dlc-swap-out")
KEYS = (
    "inswapper_128_fp16",
    "hyperswap_1a_256",
    "hyperswap_1b_256",
    "hyperswap_1c_256",
    "alphaface_256",
)


def _ready():
    from modules.processors.frame.swap_models import EXTERNAL_SWAPPERS

    names = [url.rsplit("/", 1)[-1] for url, _factory in EXTERNAL_SWAPPERS.values()]
    names.append("inswapper_128_fp16.onnx")
    root = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    missing = [name for name in names if not os.path.isfile(os.path.join(root, name))]
    return (
        not missing
        and os.path.isfile(SOURCE_PATH)
        and os.path.isfile(OTHER_PATH)
        and os.path.isfile(TARGET_PATH)
    )


@unittest.skipUnless(RUN and _ready(), "set DLC_RUN_SWAP_CUDA=1 with the model files present")
class ExternalSwapCudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import modules.globals
        from modules.core import decode_execution_providers
        from modules.face_analyser import get_many_faces
        from modules.processors.frame.face_swapper import release_face_swapper

        modules.globals.execution_providers = decode_execution_providers(["cuda"])
        modules.globals.opacity = 1.0
        modules.globals.mouth_mask = False
        modules.globals.poisson_blend = False
        release_face_swapper()

        source = cv2.imread(SOURCE_PATH)
        other = cv2.imread(OTHER_PATH)
        target = cv2.imread(TARGET_PATH)
        cls.source_faces = [face for face in get_many_faces(source) if face.normed_embedding is not None]
        cls.other_faces = [face for face in get_many_faces(other) if face.normed_embedding is not None]
        cls.target_faces = [face for face in get_many_faces(target) if face.normed_embedding is not None]
        if not cls.source_faces or not cls.other_faces or not cls.target_faces:
            raise unittest.SkipTest("a sample photo had no recognizable face")
        cls.source = cls.source_faces[0]
        cls.other = cls.other_faces[0]
        same = float(np.dot(cls.source.normed_embedding, cls.other.normed_embedding))
        if same > 0.6:
            raise unittest.SkipTest(f"the two source faces are too similar ({same:.2f})")
        cls.frame = target
        cls.target_face = cls.target_faces[0]
        os.makedirs(OUT_DIR, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        from modules.processors.frame.face_swapper import release_face_swapper

        release_face_swapper()

    def test_each_model_swaps_on_cuda_and_inswapper_returns(self):
        import modules.globals
        from modules.processors.frame import face_swapper

        outputs = {}
        for key in KEYS:
            modules.globals.swap_model = key
            started = time.perf_counter()
            swapped = face_swapper.swap_face(self.source, self.target_face, self.frame.copy(), strict=True)
            elapsed = time.perf_counter() - started
            model = face_swapper.FACE_SWAPPER
            self.assertIsNotNone(swapped, key)
            self.assertEqual(swapped.shape, self.frame.shape, key)
            self.assertEqual(swapped.dtype, np.uint8, key)
            changed = float(np.mean(np.abs(swapped.astype(np.int16) - self.frame.astype(np.int16))))
            self.assertGreater(changed, 0.2, key)
            providers = list(model.session.get_providers())
            self.assertIn("CUDAExecutionProvider", providers, key)
            if key == "inswapper_128_fp16":
                self.assertTrue(hasattr(model, "emap"), key)
                self.assertEqual(tuple(model.input_size), (128, 128), key)
                self.assertTrue(face_swapper._cuda_graph_session["recorded"], key)
            else:
                self.assertFalse(hasattr(model, "emap"), key)
                self.assertEqual(tuple(model.input_size), (256, 256), key)
                self.assertFalse(face_swapper._cuda_graph_session["recorded"], key)
                crop = np.zeros((128, 128, 3), dtype=np.uint8)
                resized = model.infer_aligned(self.source, crop)
                self.assertEqual(resized.shape, (256, 256, 3), key)
            other = face_swapper.swap_face(self.other, self.target_face, self.frame.copy(), strict=True)
            identity_gap = float(np.mean(np.abs(other.astype(np.int16) - swapped.astype(np.int16))))
            self.assertGreater(identity_gap, 0.05, key)
            repeats = []
            for _ in range(3):
                tick = time.perf_counter()
                face_swapper.swap_face(self.source, self.target_face, self.frame.copy(), strict=True)
                repeats.append(time.perf_counter() - tick)
            outputs[key] = swapped
            cv2.imwrite(os.path.join(OUT_DIR, f"{key}.jpg"), swapped)
            print(
                f"{key} load+first {elapsed:.2f}s median {np.median(repeats) * 1000:.1f}ms "
                f"providers {providers} changed {changed:.2f} identity-gap {identity_gap:.2f}",
                flush=True,
            )

        modules.globals.swap_model = "inswapper_128_fp16"
        again = face_swapper.swap_face(self.source, self.target_face, self.frame.copy(), strict=True)
        self.assertEqual(type(face_swapper.FACE_SWAPPER).__name__, "INSwapper")
        self.assertTrue(hasattr(face_swapper.FACE_SWAPPER, "emap"))
        self.assertTrue(face_swapper._cuda_graph_session["recorded"])
        self.assertEqual(again.shape, self.frame.shape)
        # The 256 models must not all emit the same picture.
        pairs = [
            ("hyperswap_1a_256", "alphaface_256"),
            ("hyperswap_1a_256", "hyperswap_1b_256"),
            ("hyperswap_1b_256", "hyperswap_1c_256"),
        ]
        for left, right in pairs:
            gap = float(np.mean(np.abs(outputs[left].astype(np.int16) - outputs[right].astype(np.int16))))
            self.assertGreater(gap, 0.05, f"{left} vs {right}")
            print(f"{left} vs {right} gap {gap:.2f}", flush=True)

    def test_async_paste_uses_the_selected_256_model(self):
        import modules.globals
        from modules.processors.frame.face_swapper import AsyncLiveSwapper, get_face_swapper

        modules.globals.swap_model = "alphaface_256"
        model = get_face_swapper()
        self.assertEqual(type(model).__name__, "AlphaFace")
        worker = AsyncLiveSwapper()
        try:
            pasted = None
            deadline = time.perf_counter() + 20
            while time.perf_counter() < deadline:
                pasted = worker.swap(self.source, self.target_face, self.frame.copy())
                if worker._result is not None and not np.array_equal(pasted, self.frame):
                    break
                time.sleep(0.05)
            self.assertIsNotNone(worker._result)
            self.assertFalse(np.array_equal(pasted, self.frame))
            self.assertEqual(pasted.shape, self.frame.shape)
        finally:
            worker.close()

    def test_enhancer_accepts_a_hyperswap_frame(self):
        import modules.globals
        from modules.processors.frame import face_enhancer
        from modules.processors.frame.face_swapper import swap_face

        modules.globals.swap_model = "hyperswap_1a_256"
        modules.globals.fp_ui["face_enhancer"] = True
        swapped = swap_face(self.source, self.target_face, self.frame.copy(), strict=True)
        before = swapped.copy()
        enhanced = face_enhancer.enhance_face(swapped)
        self.assertEqual(enhanced.shape, before.shape)
        self.assertEqual(enhanced.dtype, np.uint8)
        self.assertGreater(float(np.mean(np.abs(enhanced.astype(np.int16) - before.astype(np.int16)))), 0.0)
        cv2.imwrite(os.path.join(OUT_DIR, "hyperswap_1a_256_gfpgan.jpg"), enhanced)


if __name__ == "__main__":
    unittest.main()
