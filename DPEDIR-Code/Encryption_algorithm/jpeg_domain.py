from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from PIL import Image

from .JPEG.DCT import dct2, idct2
from .JPEG.Quantization import quality_table
from .key_schedule import KeyConfig, key_to_dict, key_from_dict

COMPONENTS = ('Y', 'Cb', 'Cr')

@dataclass
class EncryptedJPEGDomain:
    coefficients: np.ndarray  # [3, B, 8, 8], quantized, permuted, sign-perturbed
    key: KeyConfig
    original_size: tuple[int, int]
    image_size: int


def _prepare_image(image_or_path, image_size: int) -> np.ndarray:
    if isinstance(image_or_path, (str, Path)):
        img = Image.open(image_or_path).convert('YCbCr')
    elif isinstance(image_or_path, Image.Image):
        img = image_or_path.convert('YCbCr')
    else:
        arr = np.asarray(image_or_path)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError('Expected an HxWx3 image array.')
        img = Image.fromarray(arr.astype(np.uint8), mode='RGB').convert('YCbCr')
    orig = img.size
    if image_size:
        img = img.resize((image_size, image_size), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32)
    return arr, (orig[1], orig[0])


def _quantized_blocks(channel: np.ndarray, quality: int, component: str) -> np.ndarray:
    h, w = channel.shape
    if h % 8 or w % 8:
        raise ValueError('Image dimensions must be multiples of 8 after preprocessing.')
    q = quality_table(quality, component)
    blocks = []
    centered = channel - 128.0
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            coeff = dct2(centered[y:y + 8, x:x + 8])
            blocks.append(np.rint(coeff / q).astype(np.int16))
    return np.stack(blocks, axis=0)


def _channel_rng(base_seed: int, channel_index: int) -> np.random.Generator:
    ss = np.random.SeedSequence([int(base_seed), int(channel_index), 0xD0E1])
    return np.random.default_rng(ss)


def encrypt_image(image_or_path, key: KeyConfig, image_size: int = 128) -> EncryptedJPEGDomain:
    arr, original_size = _prepare_image(image_or_path, image_size=image_size)
    channel_blocks = []
    for c, component in enumerate(COMPONENTS):
        blocks = _quantized_blocks(arr[:, :, c], key.quality, component)

        # Table 12: channel-specific random generators are derived from the base seed.
        perm_rng = _channel_rng(key.permutation_seed, c)
        perm = perm_rng.permutation(blocks.shape[0])
        blocks = blocks[perm]

        # Independent sign perturbation of nonzero quantized DCT coefficients.
        sign_rng = _channel_rng(key.sign_seed, c)
        flip = sign_rng.random(blocks.shape) < key.sign_probability
        nz = blocks != 0
        blocks = blocks.copy()
        blocks[flip & nz] *= -1
        channel_blocks.append(blocks.astype(np.int16))

    coeffs = np.stack(channel_blocks, axis=0)
    return EncryptedJPEGDomain(coeffs, key, original_size, image_size)


def approximate_cipher_image(rep: EncryptedJPEGDomain) -> np.ndarray:
    """Reconstruct the protected transform coefficients for visualization only."""
    coeffs = rep.coefficients
    b = coeffs.shape[1]
    side_blocks = int(round(np.sqrt(b)))
    if side_blocks * side_blocks != b:
        raise ValueError('Visualization requires a square resized image.')
    out = np.zeros((rep.image_size, rep.image_size, 3), dtype=np.float32)
    for c, component in enumerate(COMPONENTS):
        q = quality_table(rep.key.quality, component)
        idx = 0
        for by in range(side_blocks):
            for bx in range(side_blocks):
                block = idct2(coeffs[c, idx].astype(np.float32) * q) + 128.0
                out[by * 8:(by + 1) * 8, bx * 8:(bx + 1) * 8, c] = block
                idx += 1
    out = np.clip(out, 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(out, mode='YCbCr').convert('RGB'))


def save_encrypted(rep: EncryptedJPEGDomain, path: str | Path, include_secret: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key_meta = key_to_dict(rep.key) if include_secret else {
        'permutation_seed': -1, 'sign_seed': -1, 'quality': int(rep.key.quality),
        'entropy_profile': str(rep.key.entropy_profile), 'sign_probability': float(rep.key.sign_probability),
    }
    metadata = {
        'key': key_meta,
        'original_size': list(rep.original_size),
        'image_size': int(rep.image_size),
        'secret_key_embedded': bool(include_secret),
    }
    np.savez_compressed(path, coefficients=rep.coefficients, metadata=json.dumps(metadata))


def load_encrypted(path: str | Path) -> EncryptedJPEGDomain:
    z = np.load(path, allow_pickle=False)
    metadata = json.loads(str(z['metadata']))
    return EncryptedJPEGDomain(
        coefficients=z['coefficients'].astype(np.int16),
        key=key_from_dict(metadata['key']),
        original_size=tuple(metadata['original_size']),
        image_size=int(metadata['image_size']),
    )
