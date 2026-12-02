"""``fake-patient``: a weight-free patient encoder for the tests, registered on import.

A patient's embedding is the mean of its slides' ``fake-slide`` embeddings: the slides are
tiled and embedded as for ``fake``, so the patient-encoder path (tile features cached,
pooled into one cached vector per patient) runs with no weights, no GPU and no network.
"""

from __future__ import annotations

import torch
from slide2vec.encoders.base import PatientEncoder
from slide2vec.encoders.registry import encoder_registry

__all__ = ["FAKE_PATIENT_ENCODER", "FakePatientEncoder"]

FAKE_PATIENT_ENCODER = "fake-patient"


class FakePatientEncoder(PatientEncoder):
    """A patient's embedding is the mean of its slides' ``fake-slide`` ones."""

    def __init__(self, **kwargs) -> None:
        self._device = torch.device("cpu")

    @property
    def encode_dim(self) -> int:
        return 3

    @property
    def device(self) -> torch.device:
        return self._device

    def to(self, device):
        self._device = torch.device(device)
        return self

    def encode_slide(self, tile_features, coordinates=None, *, tile_size_lv0=None):
        return tile_features.float().mean(dim=0)

    def encode_patient(self, slide_embeddings):
        return slide_embeddings.float().mean(dim=0)


if FAKE_PATIENT_ENCODER not in encoder_registry:
    encoder_registry.register(
        FAKE_PATIENT_ENCODER,
        FakePatientEncoder,
        metadata={
            "level": "patient",
            "tile_encoder": "fake",
            "tile_encoder_output_variant": "default",
            "output_variants": {"default": {"encode_dim": 3}},
            "default_output_variant": "default",
            "supported_spacing_um": [0.5],
            "default_spacing_um": 0.5,
            "precision": "fp32",
            "source": "",
        },
    )
