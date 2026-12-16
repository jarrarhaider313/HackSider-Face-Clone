"""FaceFusion-style swap models that are not InsightFace InSwapper.

InSwapper stays on its own loader. These models use a separate ONNX session
so selecting one cannot change the InSwapper weights, paste, or CUDA graph.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from modules.typing import Face, Frame

FACEFUSION_MODEL_BASE = (
    "https://huggingface.co/facefusion/models-3.3.0/resolve/main/"
)
FACEFUSION_ALPHA_BASE = (
    "https://huggingface.co/facefusion/models-3.9.0/resolve/main/"
)

# Menu order. The first entry is the untouched InSwapper pipeline.
SWAP_MODEL_CHOICES: List[Tuple[str, str]] = [
    ("inswapper_128_fp16", "InSwapper 128"),
    ("hyperswap_1a_256", "HyperSwap 1a 256"),
    ("hyperswap_1b_256", "HyperSwap 1b 256"),
    ("hyperswap_1c_256", "HyperSwap 1c 256"),
    ("alphaface_256", "AlphaFace 256"),
]

# FaceFusion's arcface_128 warp, scaled by the crop size. InSwapper keeps
# InsightFace's own template inside its loader.
ARCFACE_128 = np.array(
    [
        [0.36167656, 0.40387734],
        [0.63696719, 0.40235469],
        [0.50019687, 0.56044219],
        [0.38710391, 0.72160547],
        [0.61507734, 0.72034453],
    ],
    dtype=np.float32,
)

INSWAPPER_KEY = "inswapper_128_fp16"
ALPHA_FILE = "alphaface_256.onnx"


def align_arcface_128(frame: np.ndarray, landmarks: np.ndarray, size: int):
    """Warp a face with FaceFusion's 5-point arcface_128 template."""
    source = np.asarray(landmarks, dtype=np.float32)
    destination = ARCFACE_128 * float(size)
    matrix, _ = cv2.estimateAffinePartial2D(
        source,
        destination,
        method=cv2.RANSAC,
        ransacReprojThreshold=100,
    )
    if matrix is None:
        matrix, _ = cv2.estimateAffinePartial2D(source, destination, method=cv2.LMEDS)
    if matrix is None:
        raise RuntimeError("Could not align the face to the arcface_128 template")
    crop = cv2.warpAffine(
        frame,
        matrix,
        (size, size),
        flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return crop, matrix


def normalize_swap_key(key: Optional[str]) -> str:
    if key in dict(SWAP_MODEL_CHOICES):
        return key
    return INSWAPPER_KEY


def hyperswap_blob(aligned_bgr: np.ndarray) -> np.ndarray:
    """FaceFusion HyperSwap crop: RGB, mean 0.5, standard deviation 0.5."""
    rgb = aligned_bgr[:, :, ::-1].astype(np.float32) / 255.0
    rgb = (rgb - 0.5) / 0.5
    return np.expand_dims(rgb.transpose(2, 0, 1), axis=0)


def hyperswap_bgr(prediction: np.ndarray) -> np.ndarray:
    """Undo HyperSwap's normalization and return a BGR uint8 face."""
    image = np.asarray(prediction)
    if image.ndim == 4:
        image = image[0]
    image = image.transpose(1, 2, 0)
    image = image * 0.5 + 0.5
    image = np.clip(image, 0.0, 1.0)
    bgr = image[:, :, ::-1] * 255.0
    return np.ascontiguousarray(bgr.astype(np.uint8))


def alphaface_blob(aligned_bgr: np.ndarray) -> np.ndarray:
    """AlphaFace crop: RGB in 0..1. Mean 0 and standard deviation 1."""
    rgb = aligned_bgr[:, :, ::-1].astype(np.float32) / 255.0
    return np.expand_dims(rgb.transpose(2, 0, 1), axis=0)


def alphaface_bgr(prediction: np.ndarray) -> np.ndarray:
    """AlphaFace already returns 0..1 RGB. Clip it and convert back to BGR."""
    image = np.asarray(prediction)
    if image.ndim == 4:
        image = image[0]
    image = np.clip(image.transpose(1, 2, 0), 0.0, 1.0)
    bgr = image[:, :, ::-1] * 255.0
    return np.ascontiguousarray(bgr.astype(np.uint8))


def alphaface_embedding(source_face: Face) -> np.ndarray:
    """Raw ArcFace vector. The ONNX applies its own mapping and normalization."""
    raw = getattr(source_face, "embedding", None)
    if raw is None:
        raw = source_face.normed_embedding
    return np.asarray(raw, dtype=np.float32).reshape(1, -1)


class _FaceFusionSwap:
    """Shared 256px session. Subclasses only change normalization."""

    input_size = (256, 256)

    def __init__(self, model_path: str, providers: List[str]):
        self.model_file = model_path
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.output_names = [output.name for output in self.session.get_outputs()]
        self.image_input: Optional[str] = None
        self.embed_input: Optional[str] = None
        for item in self.session.get_inputs():
            rank = len(item.shape)
            if rank == 4 and self.image_input is None:
                self.image_input = item.name
            elif rank == 2 and self.embed_input is None:
                self.embed_input = item.name
        if self.image_input is None or self.embed_input is None:
            raise RuntimeError(f"Swap inputs were not recognized in {model_path}")

    def align_face(self, frame: np.ndarray, landmarks: np.ndarray):
        return align_arcface_128(frame, landmarks, self.input_size[0])

    def encode_crop(self, aligned_bgr: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def decode_prediction(self, prediction: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def source_embedding(self, source_face: Face) -> np.ndarray:
        raise NotImplementedError

    def infer_aligned(self, source_face: Face, aligned_bgr: np.ndarray) -> np.ndarray:
        face = aligned_bgr
        if face.shape[0] != 256 or face.shape[1] != 256:
            face = cv2.resize(face, (256, 256), interpolation=cv2.INTER_LINEAR)
        prediction = self.session.run(
            self.output_names,
            {
                self.image_input: self.encode_crop(face),
                self.embed_input: self.source_embedding(source_face),
            },
        )[0]
        return self.decode_prediction(prediction)

    def get(self, img: Frame, target_face: Face, source_face: Face, paste_back: bool = True):
        aligned, matrix = self.align_face(img, target_face.kps)
        swapped = self.infer_aligned(source_face, aligned)
        if paste_back:
            raise RuntimeError("This swapper pastes through the shared paste path")
        return swapped, matrix


class HyperSwap(_FaceFusionSwap):
    """256px HyperSwap. Identity is the L2-normalized ArcFace embedding."""

    def encode_crop(self, aligned_bgr: np.ndarray) -> np.ndarray:
        return hyperswap_blob(aligned_bgr)

    def decode_prediction(self, prediction: np.ndarray) -> np.ndarray:
        return hyperswap_bgr(prediction)

    def source_embedding(self, source_face: Face) -> np.ndarray:
        return np.asarray(source_face.normed_embedding, dtype=np.float32).reshape(1, -1)


class AlphaFace(_FaceFusionSwap):
    """256px AlphaFace. Identity is the raw ArcFace embedding."""

    def encode_crop(self, aligned_bgr: np.ndarray) -> np.ndarray:
        return alphaface_blob(aligned_bgr)

    def decode_prediction(self, prediction: np.ndarray) -> np.ndarray:
        return alphaface_bgr(prediction)

    def source_embedding(self, source_face: Face) -> np.ndarray:
        return alphaface_embedding(source_face)


EXTERNAL_SWAPPERS = {
    "hyperswap_1a_256": (FACEFUSION_MODEL_BASE + "hyperswap_1a_256.onnx", HyperSwap),
    "hyperswap_1b_256": (FACEFUSION_MODEL_BASE + "hyperswap_1b_256.onnx", HyperSwap),
    "hyperswap_1c_256": (FACEFUSION_MODEL_BASE + "hyperswap_1c_256.onnx", HyperSwap),
    "alphaface_256": (FACEFUSION_ALPHA_BASE + ALPHA_FILE, AlphaFace),
}
