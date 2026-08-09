from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

EntropyProfile = Literal[
    'Standard JPEG Huffman Profile',
    'Alternative Huffman Profile A',
    'Alternative Huffman Profile B',
    'Held-out Huffman Profile C',
]

TRAIN_PROFILES = (
    'Standard JPEG Huffman Profile',
    'Alternative Huffman Profile A',
    'Alternative Huffman Profile B',
)
HELDOUT_PROFILE = 'Held-out Huffman Profile C'
TRAIN_QUALITIES = (75, 85, 95)
HELDOUT_QUALITIES = (65, 90)

@dataclass(frozen=True)
class KeyConfig:
    permutation_seed: int
    sign_seed: int
    quality: int
    entropy_profile: EntropyProfile
    sign_probability: float = 0.50


def _randint_inclusive(rng: np.random.Generator, low: int, high: int) -> int:
    return int(rng.integers(low, high + 1))


def sample_key(rng: np.random.Generator, mode: str = 'train') -> KeyConfig:
    """Sample the key components using the manuscript Table 12 protocol.

    Modes:
      train: encoder-training support
      matched: new realizations from the matched-distribution support
      unseen_permutation: only permutation uses held-out support
      unseen_sign: only sign seed uses held-out support
      unseen_quality: only JPEG quality uses held-out support
      unseen_entropy: only entropy profile uses held-out support
      full_drift: all four components use held-out support
    """
    mode = str(mode)
    if mode not in {
        'train', 'matched', 'unseen_permutation', 'unseen_sign',
        'unseen_quality', 'unseen_entropy', 'full_drift'
    }:
        raise ValueError(f'Unknown key mode: {mode}')

    if mode == 'train':
        perm = _randint_inclusive(rng, 0, 899_999)
        sign = _randint_inclusive(rng, 2_000_000, 2_899_999)
    else:
        perm = _randint_inclusive(rng, 900_000, 949_999)
        sign = _randint_inclusive(rng, 2_900_000, 2_949_999)

    quality = int(rng.choice(TRAIN_QUALITIES))
    entropy_profile = str(rng.choice(TRAIN_PROFILES))

    if mode in {'unseen_permutation', 'full_drift'}:
        perm = _randint_inclusive(rng, 1_000_000, 1_049_999)
    if mode in {'unseen_sign', 'full_drift'}:
        sign = _randint_inclusive(rng, 3_000_000, 3_049_999)
    if mode in {'unseen_quality', 'full_drift'}:
        quality = int(rng.choice(HELDOUT_QUALITIES))
    if mode in {'unseen_entropy', 'full_drift'}:
        entropy_profile = HELDOUT_PROFILE

    return KeyConfig(
        permutation_seed=perm,
        sign_seed=sign,
        quality=quality,
        entropy_profile=entropy_profile,
        sign_probability=0.50,
    )


def key_to_dict(key: KeyConfig) -> dict:
    return {
        'permutation_seed': int(key.permutation_seed),
        'sign_seed': int(key.sign_seed),
        'quality': int(key.quality),
        'entropy_profile': str(key.entropy_profile),
        'sign_probability': float(key.sign_probability),
    }


def key_from_dict(d: dict) -> KeyConfig:
    return KeyConfig(
        permutation_seed=int(d['permutation_seed']),
        sign_seed=int(d['sign_seed']),
        quality=int(d['quality']),
        entropy_profile=str(d['entropy_profile']),
        sign_probability=float(d.get('sign_probability', 0.50)),
    )
