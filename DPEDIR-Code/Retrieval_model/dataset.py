from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np
import torch
from torch.utils.data import Dataset

from Encryption_algorithm.jpeg_domain import encrypt_image
from Encryption_algorithm.key_schedule import sample_key
from Feature_extraction.All_feature import extract_descriptor, EDDescriptor
from Privacy.dp_mechanism import DPConfig, privatize_vector

EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def list_class_folder(root: str | Path):
    root = Path(root)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    if not classes:
        raise ValueError(f'No class subdirectories found under {root}.')
    class_to_idx = {c: i for i, c in enumerate(classes)}
    paths, labels = [], []
    for c in classes:
        for fp in sorted((root / c).rglob('*')):
            if fp.suffix.lower() in EXTS:
                paths.append(str(fp))
                labels.append(class_to_idx[c])
    if not paths:
        raise ValueError(f'No images found under {root}.')
    return paths, labels, class_to_idx


def stratified_split(paths: Sequence[str], labels: Sequence[int], train_ratio: float = 0.7, seed: int = 42):
    paths = np.asarray(paths)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for y in sorted(np.unique(labels).tolist()):
        idx = np.flatnonzero(labels == y)
        rng.shuffle(idx)
        n = max(1, int(round(train_ratio * len(idx))))
        if n >= len(idx) and len(idx) > 1:
            n = len(idx) - 1
        tr.extend(idx[:n].tolist())
        te.extend(idx[n:].tolist())
    return paths[tr].tolist(), labels[tr].tolist(), paths[te].tolist(), labels[te].tolist()


def _protected_descriptor(path: str, rng: np.random.Generator, key_mode: str, dp_config: DPConfig, image_size: int, analytical_gaussian: bool):
    key = sample_key(rng, key_mode)
    rep = encrypt_image(path, key, image_size=image_size)
    desc = extract_descriptor(rep)
    vec = desc.flatten()
    released, _ = privatize_vector(vec, dp_config, rng=rng, analytical=analytical_gaussian)
    return EDDescriptor.from_flat(released, desc.num_blocks)


def _to_tensors(desc: EDDescriptor):
    return (
        torch.from_numpy(desc.vli).float(),
        torch.from_numpy(desc.tzcpb).float(),
        torch.from_numpy(desc.huffman).float(),
    )


class DPEDIRPairDataset(Dataset):
    """Two independently encrypted and independently privatized training views."""
    def __init__(self, paths, labels, dp_config: DPConfig, image_size: int = 128, seed: int = 42, analytical_gaussian: bool = True):
        self.paths = list(paths)
        self.labels = list(map(int, labels))
        self.dp_config = dp_config
        self.image_size = int(image_size)
        self.seed = int(seed)
        self.epoch = 0
        self.analytical_gaussian = bool(analytical_gaussian)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.paths)

    def _rng(self, index: int, view: int):
        return np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(index), int(view), 2026]))

    def __getitem__(self, index):
        a = _protected_descriptor(self.paths[index], self._rng(index, 0), 'train', self.dp_config, self.image_size, self.analytical_gaussian)
        b = _protected_descriptor(self.paths[index], self._rng(index, 1), 'train', self.dp_config, self.image_size, self.analytical_gaussian)
        va, za, ha = _to_tensors(a)
        vb, zb, hb = _to_tensors(b)
        return va, za, ha, vb, zb, hb, torch.tensor(self.labels[index], dtype=torch.long)


class DPEDIRSingleViewDataset(Dataset):
    def __init__(self, paths, labels, dp_config: DPConfig, image_size: int = 128, seed: int = 42, key_mode: str = 'matched', analytical_gaussian: bool = True):
        self.paths = list(paths)
        self.labels = list(map(int, labels))
        self.dp_config = dp_config
        self.image_size = int(image_size)
        self.seed = int(seed)
        self.key_mode = str(key_mode)
        self.analytical_gaussian = bool(analytical_gaussian)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(index), 909]))
        d = _protected_descriptor(self.paths[index], rng, self.key_mode, self.dp_config, self.image_size, self.analytical_gaussian)
        v, z, h = _to_tensors(d)
        return v, z, h, torch.tensor(self.labels[index], dtype=torch.long), self.paths[index]
