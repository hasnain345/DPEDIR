from __future__ import annotations

import argparse
import math
from pathlib import Path
import numpy as np
from PIL import Image

from Encryption_algorithm.jpeg_domain import encrypt_image, approximate_cipher_image
from Encryption_algorithm.key_schedule import sample_key


def psnr(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    return float('inf') if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)


def global_ssim(a, b):
    a = np.asarray(a, dtype=np.float64).mean(axis=2)
    b = np.asarray(b, dtype=np.float64).mean(axis=2)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = ((a - ma) * (b - mb)).mean()
    return float(((2*ma*mb+c1)*(2*cov+c2))/((ma*ma+mb*mb+c1)*(va+vb+c2)))


def npcr(a, b):
    a = np.asarray(a, dtype=np.uint8)
    b = np.asarray(b, dtype=np.uint8)
    return float(100.0 * np.mean(a != b))


def uaci(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(100.0 * np.mean(np.abs(a-b)) / 255.0)


def entropy_u8(img):
    x = np.asarray(img, dtype=np.uint8).reshape(-1)
    h = np.bincount(x, minlength=256).astype(np.float64)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def adjacent_correlation(img):
    g = np.asarray(img, dtype=np.float64).mean(axis=2)
    x, y = g[:, :-1].reshape(-1), g[:, 1:].reshape(-1)
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0,1])


def main():
    parser = argparse.ArgumentParser(description='Visual-obfuscation metrics for the DPEDIR JPEG-domain layer')
    parser.add_argument('--image', required=True)
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    key = sample_key(rng, 'matched')
    original = Image.open(args.image).convert('RGB').resize((args.image_size,args.image_size), Image.Resampling.BICUBIC)
    arr = np.asarray(original, dtype=np.uint8)
    changed = arr.copy()
    changed[0,0,0] = np.uint8((int(changed[0,0,0]) + 1) % 256)
    c1 = approximate_cipher_image(encrypt_image(arr, key, args.image_size))
    c2 = approximate_cipher_image(encrypt_image(changed, key, args.image_size))
    print(f'PSNR(original,cipher)={psnr(arr,c1):.4f} dB')
    print(f'SSIM(original,cipher)={global_ssim(arr,c1):.6f}')
    print(f'NPCR(one-pixel differential)={npcr(c1,c2):.4f}%')
    print(f'UACI(one-pixel differential)={uaci(c1,c2):.4f}%')
    print(f'Cipher entropy={entropy_u8(c1):.6f}')
    print(f'Cipher adjacent-pixel correlation={adjacent_correlation(c1):.6f}')
    print('Note: these are visual/statistical obfuscation metrics, not a cryptographic security proof.')

if __name__ == '__main__':
    main()
