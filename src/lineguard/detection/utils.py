from __future__ import annotations


def train_imgsz(model, default: int = 640) -> int:
    """Image size the weights were trained with (stored in the checkpoint)."""
    return int(model.overrides.get("imgsz", default))
