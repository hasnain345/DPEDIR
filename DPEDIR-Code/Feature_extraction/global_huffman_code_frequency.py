from __future__ import annotations

import numpy as np
from Encryption_algorithm.JPEG.zigzag import zigzag_indices
from Encryption_algorithm.entropy_profiles import remap_histogram

COMPONENTS = ('Y', 'Cb', 'Cr')
DC_BINS = 12
AC_BINS = 162


def _category(v: int, maximum: int) -> int:
    v = abs(int(v))
    if v == 0:
        return 0
    return min(int(np.floor(np.log2(v))) + 1, maximum)


def _ac_symbol_index(run: int, size: int) -> int:
    # 0 = EOB, 1 = ZRL, then 160 run-size pairs.
    return 2 + int(run) * 10 + (int(size) - 1)


def _component_hist(blocks: np.ndarray, profile: str, component: str) -> np.ndarray:
    dc_hist = np.zeros(DC_BINS, dtype=np.float32)
    ac_hist = np.zeros(AC_BINS, dtype=np.float32)
    zz = zigzag_indices(8)
    previous_dc = 0

    for block in blocks:
        dc = int(block[0, 0])
        dc_diff = dc - previous_dc
        previous_dc = dc
        dc_hist[_category(dc_diff, 11)] += 1.0

        ac = [int(block[i, j]) for i, j in zz[1:]]
        run = 0
        emitted_any_after_last_nonzero = False
        for v in ac:
            if v == 0:
                run += 1
                continue
            while run >= 16:
                ac_hist[1] += 1.0  # ZRL
                run -= 16
            size = max(1, _category(v, 10))
            ac_hist[_ac_symbol_index(run, size)] += 1.0
            run = 0
            emitted_any_after_last_nonzero = True
        if run > 0 or not emitted_any_after_last_nonzero:
            ac_hist[0] += 1.0  # EOB

    # Profile-dependent codeword identities. Standard is identity.
    dc_hist = remap_histogram(dc_hist, profile, component, 'dc')
    ac_hist = remap_histogram(ac_hist, profile, component, 'ac')
    joint = np.concatenate([dc_hist, ac_hist])
    total = float(joint.sum())
    if total > 0:
        joint /= total
    return joint.astype(np.float32)


def global_feature(coefficients: np.ndarray, entropy_profile: str) -> np.ndarray:
    """Return 522 normalized Huffman-frequency features.

    Each component contributes 12 DC-category bins and 162 AC run-size/code bins,
    yielding 174 x 3 = 522 dimensions.
    """
    coefficients = np.asarray(coefficients)
    if coefficients.ndim != 4 or coefficients.shape[0] != 3:
        raise ValueError('Expected coefficients with shape [3, B, 8, 8].')
    feats = [_component_hist(coefficients[c], entropy_profile, COMPONENTS[c]) for c in range(3)]
    return np.concatenate(feats, axis=0).astype(np.float32)
