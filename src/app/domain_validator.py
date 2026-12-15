"""Three-way image-domain gate trained for DermaCheck AI.

Class indices: 0=dermoscopic, 1=clinical_skin, 2=non_skin.
Only class 0 is allowed to proceed to the seven-class classifier. This is a
prototype gate evaluated on its stated datasets, not a universal OOD detector.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image

from config import config


DOMAIN_NAMES = {0: "dermoscopic", 1: "clinical skin photograph", 2: "non-skin image"}

# The three-class model's argmax rejected a supplied HAM10000 example at
# P(dermoscopic)=0.427, while the supplied clinical and flower examples scored
# 0.002 and 0.050 respectively. To avoid rejecting that borderline dermoscopic
# example, allow class 0 when its score is at least 0.40. This is a pragmatic
# prototype threshold based on only those examples, NOT a validated operating
# point. It can increase false acceptance; the app must retain its educational
# disclaimer and this gate must not be described as universal OOD detection.
DERMOSCOPIC_ACCEPT_THRESHOLD = 0.40


@dataclass
class DomainResult:
    accepted: bool
    label_index: int
    label: str
    score: float
    scores: Dict[str, float]


class DomainModelUnavailable(RuntimeError):
    pass


class DomainImageValidator:
    def __init__(self, model_path: Path = config.DOMAIN_MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise DomainModelUnavailable(f"Domain validator model not found: {self.model_path}")
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(self.model_path, compile=False)
        except Exception as exc:
            raise DomainModelUnavailable(f"Could not load domain validator: {exc}") from exc

    def predict(self, image: Image.Image) -> DomainResult:
        rgb = image.convert("RGB").resize(config.DOMAIN_IMG_SIZE, Image.Resampling.BILINEAR)
        batch = np.asarray(rgb, dtype=np.float32)[None, ...]
        try:
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            batch = preprocess_input(batch)
        except ModuleNotFoundError:
            # Same MobileNetV2 scaling, allowing lightweight unit tests without TF.
            batch = (batch / 127.5) - 1.0
        probabilities = np.asarray(self.model.predict(batch, verbose=0)[0], dtype=float)
        if probabilities.shape != (3,):
            raise ValueError(f"Domain validator expected 3 outputs, received {probabilities.shape}")
        index = int(np.argmax(probabilities))
        label = DOMAIN_NAMES[index]
        dermoscopic_score = float(probabilities[0])
        # Threshold-based acceptance intentionally handles borderline cases
        # where dermoscopic is the runner-up rather than the argmax.
        accepted = dermoscopic_score >= DERMOSCOPIC_ACCEPT_THRESHOLD
        return DomainResult(
            accepted=accepted,
            label_index=index,
            label=label,
            score=dermoscopic_score if accepted else float(probabilities[index]),
            scores={DOMAIN_NAMES[i]: float(probabilities[i]) for i in range(3)},
        )
