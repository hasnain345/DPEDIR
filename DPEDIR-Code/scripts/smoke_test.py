from __future__ import annotations

import json
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from Encryption_algorithm.key_schedule import sample_key
from Encryption_algorithm.jpeg_domain import encrypt_image
from Feature_extraction.All_feature import extract_descriptor, EDDescriptor
from Privacy.dp_mechanism import DPConfig, privatize_vector, analytical_gaussian_sigma
from Privacy.query_cache import SessionQueryCache
from Retrieval_model.dataset import list_class_folder, DPEDIRPairDataset
from Retrieval_model.backbone import DPEDIRRetrievalModel
from Retrieval_model.losses import symmetric_contrastive_loss


def make_synthetic(root: Path):
    rng = np.random.default_rng(7)
    for cls in range(2):
        d = root / f'class_{cls}'
        d.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            base = np.zeros((32,32,3), dtype=np.uint8)
            if cls == 0:
                base[:, :16, 0] = 180
                base[8:24, 8:24, 1] = 80 + i * 10
            else:
                base[:16, :, 2] = 180
                base[8:24, 8:24, 1] = 80 + i * 10
            noise = rng.integers(0, 15, size=base.shape, dtype=np.uint8)
            Image.fromarray(np.clip(base + noise,0,255).astype(np.uint8)).save(d / f'{i}.png')


def main():
    torch.manual_seed(3)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / 'data'
        make_synthetic(root)
        paths, labels, _ = list_class_folder(root)
        rng = np.random.default_rng(5)
        key = sample_key(rng, 'train')
        rep = encrypt_image(paths[0], key, image_size=32)
        desc = extract_descriptor(rep)
        assert desc.vli.shape == (16,128)
        assert desc.tzcpb.shape == (16,3)
        assert desc.huffman.shape == (522,)

        dp = DPConfig(epsilon=5.0, delta=1e-5, clip_bound=1.0)
        released_vec, meta = privatize_vector(desc.flatten(), dp, rng=np.random.default_rng(11))
        released = EDDescriptor.from_flat(released_vec, desc.num_blocks)
        assert released.vli.shape == desc.vli.shape
        assert meta['sigma'] > 0

        # Two independently encrypted and independently privatized training views.
        train_ds = DPEDIRPairDataset(paths, labels, DPConfig(float('inf'),1e-5,1.0), image_size=32, seed=9)
        loader = DataLoader(train_ds, batch_size=4, shuffle=False)
        va, za, ha, vb, zb, hb, y = next(iter(loader))
        assert not torch.equal(va, vb), 'Independent key views unexpectedly matched exactly.'

        model = DPEDIRRetrievalModel(
            num_classes=2, embedding_dim=64, num_layers=2, num_heads=4,
            feedforward_dim=128, dropout=0.1, attention_dropout=0.1, max_blocks=16,
        )
        z1, l1 = model(va, za, ha)
        z2, l2 = model(vb, zb, hb)
        loss = 0.5*(F.cross_entropy(l1,y)+F.cross_entropy(l2,y)) + 0.5*symmetric_contrastive_loss(z1,z2,0.07)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.allclose(torch.linalg.vector_norm(z1, dim=1), torch.ones(z1.shape[0]), atol=1e-4)

        cache = SessionQueryCache(session_key=b'x'*32)
        cache.put(paths[0], released)
        assert cache.get(paths[0]) is not None
        assert cache.identifier(paths[0]) == cache.identifier(paths[0])

        print(json.dumps({
            'status': 'PASS',
            'descriptor_shapes': {'vli': list(desc.vli.shape), 'tzcpb': list(desc.tzcpb.shape), 'huffman': list(desc.huffman.shape)},
            'analytical_sigma_epsilon_5': analytical_gaussian_sigma(5.0,1e-5,2.0),
            'two_view_training': True,
            'loss': float(loss.item()),
            'embedding_norm_mean': float(torch.linalg.vector_norm(z1,dim=1).mean().detach()),
            'query_cache_exact_reuse': True,
        }, indent=2))

if __name__ == '__main__':
    main()
