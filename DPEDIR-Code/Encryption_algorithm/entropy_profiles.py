from __future__ import annotations

import hashlib
import numpy as np

PROFILE_NAMES = (
    'Standard JPEG Huffman Profile',
    'Alternative Huffman Profile A',
    'Alternative Huffman Profile B',
    'Held-out Huffman Profile C',
)


def _stable_seed(profile: str, component: str, kind: str) -> int:
    data = f'{profile}|{component}|{kind}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'little', signed=False)


def profile_permutation(profile: str, component: str, bins: int, kind: str) -> np.ndarray:
    """Return a deterministic profile-dependent codeword-index mapping.

    The Standard JPEG Huffman Profile is identity. Alternative profiles use fixed
    bijections of codeword identities. This keeps the symbol alphabet cardinality
    unchanged while allowing profile-dependent Huffman-frequency descriptors.
    """
    if profile not in PROFILE_NAMES:
        raise ValueError(f'Unsupported entropy profile: {profile}')
    if profile == 'Standard JPEG Huffman Profile':
        return np.arange(bins, dtype=np.int64)
    rng = np.random.default_rng(_stable_seed(profile, component, kind))
    return rng.permutation(bins).astype(np.int64)


def remap_histogram(hist: np.ndarray, profile: str, component: str, kind: str) -> np.ndarray:
    hist = np.asarray(hist, dtype=np.float32)
    perm = profile_permutation(profile, component, hist.size, kind)
    out = np.zeros_like(hist)
    out[perm] = hist
    return out
