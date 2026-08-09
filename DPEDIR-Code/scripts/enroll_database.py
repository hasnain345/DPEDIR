from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from Encryption_algorithm.jpeg_domain import encrypt_image, save_encrypted
from Encryption_algorithm.key_schedule import sample_key, key_to_dict
from Feature_extraction.All_feature import extract_descriptor, EDDescriptor, save_descriptor
from Privacy.dp_mechanism import DPConfig, privatize_vector
from Retrieval_model.dataset import list_class_folder
from Retrieval_model.evaluate import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description='Algorithm 1 Phase 2: database enrollment and index construction')
    parser.add_argument('--data', required=True, help='Class-folder database')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', default='cloud_store')
    parser.add_argument('--device', default=None)
    parser.add_argument('--seed', type=int, default=900001)
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt['config']
    p = cfg['privacy']
    dp = DPConfig(float(ckpt.get('epsilon', p['epsilon'])), float(p['delta']), float(p['clip_bound']), str(p.get('adjacency','replacement')))
    analytical = bool(p.get('analytical_gaussian', True))
    image_size = int(cfg['image_size'])

    paths, labels, _ = list_class_folder(args.data)
    out = Path(args.out)
    enc_dir = out / 'encrypted_objects'
    desc_dir = out / 'privatized_descriptors'
    enc_dir.mkdir(parents=True, exist_ok=True)
    desc_dir.mkdir(parents=True, exist_ok=True)
    local_keys = []
    embeddings, ids = [], []
    rng = np.random.default_rng(args.seed)

    model.eval()
    with torch.no_grad():
        for idx, path in enumerate(paths):
            key = sample_key(rng, 'matched')
            rep = encrypt_image(path, key, image_size=image_size)
            clean = extract_descriptor(rep)
            released_vec, _ = privatize_vector(clean.flatten(), dp, rng=rng, analytical=analytical)
            released = EDDescriptor.from_flat(released_vec, clean.num_blocks)

            object_id = f'{idx:08d}'
            save_encrypted(rep, enc_dir / f'{object_id}.npz', include_secret=False)
            save_descriptor(released, desc_dir / f'{object_id}.npz')
            # Key record remains client-side and is not part of the cloud store.
            local_keys.append({'object_id': object_id, 'source': path, 'key': key_to_dict(key)})

            v = torch.from_numpy(released.vli).unsqueeze(0).to(device)
            z = torch.from_numpy(released.tzcpb).unsqueeze(0).to(device)
            h = torch.from_numpy(released.huffman).unsqueeze(0).to(device)
            emb = model.encode(v.float(), z.float(), h.float()).cpu().numpy()[0]
            embeddings.append(emb)
            ids.append({'object_id': object_id, 'label': int(labels[idx]), 'source_name': Path(path).name})

    np.save(out / 'retrieval_index_embeddings.npy', np.stack(embeddings).astype(np.float32))
    (out / 'retrieval_index_metadata.json').write_text(json.dumps(ids, indent=2), encoding='utf-8')
    client_dir = out.parent / f'{out.name}_client_private'
    client_dir.mkdir(parents=True, exist_ok=True)
    (client_dir / 'image_keys.json').write_text(json.dumps(local_keys, indent=2), encoding='utf-8')
    print(f'Enrolled {len(ids)} images into {out}')
    print(f'Client-only key records: {client_dir / "image_keys.json"}')

if __name__ == '__main__':
    main()
