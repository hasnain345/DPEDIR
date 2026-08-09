from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from .jpeg_domain import encrypt_image, save_encrypted
from .key_schedule import sample_key

EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def main():
    parser = argparse.ArgumentParser(description='DPEDIR client-side JPEG-domain encryption')
    parser.add_argument('--input', required=True, help='Image file or directory')
    parser.add_argument('--output', required=True, help='Output directory for .npz encrypted representations')
    parser.add_argument('--mode', default='train', choices=['train','matched','unseen_permutation','unseen_sign','unseen_quality','unseen_entropy','full_drift'])
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    src = Path(args.input)
    files = [src] if src.is_file() else sorted(p for p in src.rglob('*') if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit('No supported images found.')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for fp in files:
        key = sample_key(rng, args.mode)
        rep = encrypt_image(fp, key, image_size=args.image_size)
        save_encrypted(rep, out / f'{fp.stem}.npz')
        print(f'Encrypted: {fp.name}')

if __name__ == '__main__':
    main()
