"""SGFormer v2 entry point."""

from .. import MODEL_NAME
from .v2 import VesselSegV2


def build_model(cfg: dict) -> VesselSegV2:
    if cfg["model"].get("name", MODEL_NAME) != MODEL_NAME:
        raise ValueError(f"Only the {MODEL_NAME} model is supported")
    return VesselSegV2(cfg)
