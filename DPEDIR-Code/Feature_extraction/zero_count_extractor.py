from __future__ import annotations

import numpy as np
from Encryption_algorithm.JPEG.zigzag import zigzag_indices


def zero_count_all_components(coefficients: np.ndarray) -> np.ndarray:
    """Return normalized AC zero counts [z_Y, z_Cb, z_Cr] for each block.

    DC is excluded. Each count is divided by 63, so every entry lies in [0, 1].
    """
    coefficients = np.asarray(coefficients)
    if coefficients.ndim != 4 or coefficients.shape[0] != 3:
        raise ValueError('Expected coefficients with shape [3, B, 8, 8].')
    zz = zigzag_indices(8)[1:]
    b = coefficients.shape[1]
    out = np.zeros((b, 3), dtype=np.float32)
    for c in range(3):
        for bi, block in enumerate(coefficients[c]):
            ac = np.array([block[i, j] for i, j in zz], dtype=np.int32)
            out[bi, c] = float(np.sum(ac == 0)) / 63.0
    return out
