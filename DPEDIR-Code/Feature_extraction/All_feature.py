from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

from Encryption_algorithm.jpeg_domain import EncryptedJPEGDomain, load_encrypted
from .local_length_sequency import length_sequence_all_component
from .zero_count_extractor import zero_count_all_components
from .global_huffman_code_frequency import global_feature

@dataclass
class EDDescriptor:
    vli: np.ndarray       # [B, 128]
    tzcpb: np.ndarray     # [B, 3]
    huffman: np.ndarray   # [522]

    @property
    def num_blocks(self) -> int:
        return int(self.vli.shape[0])

    def flatten(self) -> np.ndarray:
        return np.concatenate([
            self.vli.reshape(-1), self.tzcpb.reshape(-1), self.huffman.reshape(-1)
        ]).astype(np.float32)

    @classmethod
    def from_flat(cls, vector: np.ndarray, num_blocks: int) -> 'EDDescriptor':
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        nv = num_blocks * 128
        nz = num_blocks * 3
        expected = nv + nz + 522
        if vector.size != expected:
            raise ValueError(f'Expected flattened descriptor of length {expected}, got {vector.size}.')
        vli = vector[:nv].reshape(num_blocks, 128)
        tz = vector[nv:nv + nz].reshape(num_blocks, 3)
        h = vector[nv + nz:]
        return cls(vli.astype(np.float32), tz.astype(np.float32), h.astype(np.float32))


def extract_descriptor(rep: EncryptedJPEGDomain) -> EDDescriptor:
    coeffs = rep.coefficients
    vli = length_sequence_all_component(coeffs)
    tz = zero_count_all_components(coeffs)
    h = global_feature(coeffs, rep.key.entropy_profile)
    return EDDescriptor(vli, tz, h)


def save_descriptor(desc: EDDescriptor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, vli=desc.vli, tzcpb=desc.tzcpb, huffman=desc.huffman)


def load_descriptor(path: str | Path) -> EDDescriptor:
    z = np.load(path, allow_pickle=False)
    return EDDescriptor(z['vli'].astype(np.float32), z['tzcpb'].astype(np.float32), z['huffman'].astype(np.float32))


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Extract DPEDIR VLI, TZCPB, and Huffman-frequency features')
    parser.add_argument('--input', required=True, help='Encrypted .npz file or directory')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    src = Path(args.input)
    files = [src] if src.is_file() else sorted(src.glob('*.npz'))
    if not files:
        raise SystemExit('No encrypted .npz files found.')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for fp in files:
        rep = load_encrypted(fp)
        desc = extract_descriptor(rep)
        save_descriptor(desc, out / fp.name)
        print(f'Features: {fp.name} -> VLI {desc.vli.shape}, TZCPB {desc.tzcpb.shape}, Huffman {desc.huffman.shape}')

if __name__ == '__main__':
    main()
