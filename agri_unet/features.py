"""Reflectance scaling and spectral indices for pixel time series."""

from __future__ import annotations

import numpy as np

from . import BAND_ORDER

SCALE = 10000.0
INDEX_NAMES = ["NDVI", "NDRE", "NDWI", "NDMI"]


def reflectance(x: np.ndarray) -> np.ndarray:
    return np.clip(x.astype(np.float32) / SCALE, 0.0, 1.5)


def add_indices(x: np.ndarray) -> np.ndarray:
    """x [..., C] reflectance in BAND_ORDER -> [..., C + 4]."""
    b = {name: x[..., i] for i, name in enumerate(BAND_ORDER)}

    def nd(a, c):
        return (a - c) / np.maximum(a + c, 1e-6)

    extra = [nd(b["B08"], b["B04"]), nd(b["B08"], b["B05"]),
             nd(b["B03"], b["B08"]), nd(b["B08"], b["B11"])]
    return np.concatenate([x, np.stack(extra, axis=-1)], axis=-1)


def pixel_features(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Raw uint16 [N, T, C] + valid [N, T] -> gap-filled float32 [N, T, C + 4]."""
    from .dataset import fill_gaps
    return add_indices(fill_gaps(reflectance(x), valid)).astype(np.float32)
