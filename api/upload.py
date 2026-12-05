from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Any

import numpy as np
import torch

EXPECTED_VECTORS: dict[str, int] = {
    "titan": 768,
    "prism": 1280,
    "prism2": 2560,
}
LATENTS_SHAPE = (1, 256, 2560)


class UploadError(ValueError):
    """Raised when an uploaded .pt slide embedding violates the contract."""


@dataclass
class UploadedSlide:
    """Validated embeddings and PRISM2 latents from an uploaded .pt file."""

    filename: str
    vectors: dict[str, np.ndarray]
    latents: torch.Tensor
    n_tiles: int
    max_tiles: int


def parse_pt_upload(raw_bytes: bytes, filename: str) -> UploadedSlide:
    """Validate and unpack an uploaded .pt embedding dictionary."""
    if not filename.lower().endswith(".pt"):
        raise UploadError("only .pt embedding files are accepted")
    if not raw_bytes:
        raise UploadError("uploaded .pt file is empty")
    try:
        payload: Any = torch.load(
            io.BytesIO(raw_bytes),
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        raise UploadError(
            "file is not a readable PyTorch .pt dict of tensors"
        ) from exc
    if not isinstance(payload, dict):
        raise UploadError("uploaded .pt payload must be a dict")
    vectors: dict[str, np.ndarray] = {}
    for key, dim in EXPECTED_VECTORS.items():
        if key not in payload:
            raise UploadError(f"missing required key: {key}")
        tensor = payload[key]
        if not isinstance(tensor, torch.Tensor):
            raise UploadError(f"{key} must be a torch.Tensor")
        if tensor.dtype != torch.float32:
            raise UploadError(f"{key} must have dtype float32")
        if tuple(tensor.shape) != (dim,):
            raise UploadError(f"{key} must have shape ({dim},)")
        vectors[key] = tensor.detach().cpu().numpy().astype(np.float32)
    if "latents" not in payload:
        raise UploadError("missing required key: latents")
    latents = payload["latents"]
    if not isinstance(latents, torch.Tensor):
        raise UploadError("latents must be a torch.Tensor")
    if latents.dtype != torch.bfloat16:
        raise UploadError("latents must have dtype bfloat16")
    if tuple(latents.shape) == LATENTS_SHAPE[1:]:
        latents = latents.unsqueeze(0)
    if tuple(latents.shape) != LATENTS_SHAPE:
        raise UploadError(
            f"latents must have shape {LATENTS_SHAPE} or {LATENTS_SHAPE[1:]}"
        )
    for key in ("n_tiles", "max_tiles"):
        if key not in payload:
            raise UploadError(f"missing required key: {key}")
        val = payload[key]
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise UploadError(f"{key} must be a positive integer")
    out = UploadedSlide(
        filename=filename,
        vectors=vectors,
        latents=latents,
        n_tiles=int(payload["n_tiles"]),
        max_tiles=int(payload["max_tiles"]),
    )
    return out
