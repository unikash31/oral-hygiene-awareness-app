import gc
import io
import json
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from tips import DISCLAIMER, get_tips_for_label

BASE_DIR = Path(__file__).resolve().parent
ONNX_PATH = BASE_DIR / "models" / "efficientnet_b0_oral.onnx"
META_PATH = BASE_DIR / "models" / "model_meta.json"

CONFIDENCE_THRESHOLD = 0.60
_CACHED_CLASSIFIER: "DentalClassifier | None" = None


def softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


class DentalClassifier:
    def __init__(self, model_path: Path = ONNX_PATH, meta_path: Path = META_PATH):
        model_path = Path(model_path)
        meta_path = Path(meta_path)

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.img_size = int(meta.get("img_size", 224))
        self.mean = np.array(
            meta.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32
        ).reshape(3, 1, 1)
        self.std = np.array(
            meta.get("std", [0.229, 0.224, 0.225]), dtype=np.float32
        ).reshape(3, 1, 1)

        raw_map = meta["idx_to_label"]
        sorted_items = sorted(
            ((int(k), v) for k, v in raw_map.items()), key=lambda x: x[0]
        )
        self.idx_to_label = {idx: name for idx, name in sorted_items}

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _preprocess(self, image_bytes: bytes) -> np.ndarray:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
            resized = rgb_img.resize(
                (self.img_size, self.img_size), Image.Resampling.BILINEAR
            )

        # Convert HWC uint8 [0..255] -> CHW float32 [0.0..1.0] -> normalize
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        normalized = (chw - self.mean) / self.std
        return np.expand_dims(normalized.astype(np.float32), axis=0)

    def predict_bytes(self, image_bytes: bytes) -> dict:
        if not image_bytes:
            raise ValueError("Uploaded image data is empty.")

        input_tensor = self._preprocess(image_bytes)
        logits = self.session.run(
            [self.output_name], {self.input_name: input_tensor}
        )[0][0]
        probs = softmax_1d(logits)

        ranked_indices = np.argsort(-probs)
        top_idx = int(ranked_indices[0])
        top_class = self.idx_to_label[top_idx]
        top_confidence = float(probs[top_idx])
        is_low_confidence = top_confidence < CONFIDENCE_THRESHOLD

        ranked_predictions = [
            {
                "label": self.idx_to_label[int(idx)],
                "confidence": round(float(probs[idx]) * 100, 2),
                "probability": float(probs[idx]),
            }
            for idx in ranked_indices
        ]

        del input_tensor, logits
        gc.collect()

        return {
            "predicted_class": top_class,
            "confidence_percent": round(top_confidence * 100, 2),
            "low_confidence": is_low_confidence,
            "low_confidence_note": (
                "Confidence is relatively low. The photo may be blurry, dimly lit, or outside the "
                "trained categories—treat this output cautiously or try a clearer image."
                if is_low_confidence
                else None
            ),
            "ranked_predictions": ranked_predictions,
            "preventive_tips": get_tips_for_label(top_class),
            "disclaimer": DISCLAIMER,
        }


def get_classifier(
    model_path: Path = ONNX_PATH, meta_path: Path = META_PATH
) -> DentalClassifier:
    global _CACHED_CLASSIFIER
    if (
        _CACHED_CLASSIFIER is None
        or Path(model_path) != ONNX_PATH
        or Path(meta_path) != META_PATH
    ):
        classifier = DentalClassifier(model_path=model_path, meta_path=meta_path)
        if Path(model_path) == ONNX_PATH and Path(meta_path) == META_PATH:
            _CACHED_CLASSIFIER = classifier
        return classifier
    return _CACHED_CLASSIFIER


def predict_image(
    image_input: Union[bytes, bytearray, BinaryIO],
    model_path: Path = ONNX_PATH,
    meta_path: Path = META_PATH,
) -> dict:
    if isinstance(image_input, (bytes, bytearray)):
        raw_bytes = bytes(image_input)
    else:
        if hasattr(image_input, "seek"):
            image_input.seek(0)
        raw_bytes = image_input.read()

    classifier = get_classifier(model_path=model_path, meta_path=meta_path)
    return classifier.predict_bytes(raw_bytes)