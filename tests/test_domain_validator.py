from __future__ import annotations

import numpy as np
from PIL import Image

from src.app.domain_validator import DomainImageValidator


class FakeModel:
    def __init__(self, probabilities):
        self.probabilities = np.asarray([probabilities], dtype=float)

    def predict(self, batch, verbose=0):
        return self.probabilities


def validator_with(probabilities):
    validator = DomainImageValidator.__new__(DomainImageValidator)
    validator.model = FakeModel(probabilities)
    return validator


def test_borderline_dermoscopic_runner_up_is_allowed():
    image = Image.new("RGB", (600, 450), (180, 120, 110))
    result = validator_with([0.427, 0.5728, 0.0002]).predict(image)
    assert result.accepted is True
    assert result.label == "clinical skin photograph"  # argmax is retained transparently
    assert result.score == 0.427


def test_clear_clinical_skin_is_rejected():
    image = Image.new("RGB", (600, 450), (180, 120, 110))
    result = validator_with([0.002, 0.9979, 0.0001]).predict(image)
    assert result.accepted is False


def test_non_skin_is_rejected():
    image = Image.new("RGB", (600, 450), (180, 120, 110))
    result = validator_with([0.05, 0.2251, 0.7249]).predict(image)
    assert result.accepted is False
