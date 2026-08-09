from __future__ import annotations

import numpy as np
from Encryption_algorithm.JPEG.zigzag import zigzag_indices


def vli_length(values: np.ndarray) -> np.ndarray:
    mag = np.abs(np.asarray(values, dtype=np.int64))
    out = np.zeros(mag.shape, dtype=np.float32)
    nz = mag > 0
    out[nz] = np.floor(np.log2(mag[nz])).astype(np.float32) + 1.0
    return out


def component_vli(blocks: np.ndarray) -> np.ndarray:
    zz = zigzag_indices(8)
    flat = np.stack([
        np.array([block[i, j] for i, j in zz], dtype=np.int32)
        for block in blocks
    ], axis=0)
    return vli_length(flat)


def length_sequence_all_component(coefficients: np.ndarray) -> np.ndarray:
    """Return the NETEIR/EViT-compatible 128-D VLI token for every block.

    Y contributes all 64 zigzag positions. Cb and Cr each contribute the first
    32 positions, producing 64 + 32 + 32 = 128 dimensions per block.
    """
    coefficients = np.asarray(coefficients)
    if coefficients.ndim != 4 or coefficients.shape[0] != 3 or coefficients.shape[-2:] != (8, 8):
        raise ValueError('Expected coefficients with shape [3, B, 8, 8].')
    y = component_vli(coefficients[0])
    cb = component_vli(coefficients[1])[:, :32]
    cr = component_vli(coefficients[2])[:, :32]
    return np.concatenate([y, cb, cr], axis=1).astype(np.float32)
