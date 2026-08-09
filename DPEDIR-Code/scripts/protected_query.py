from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import numpy as np
import torch

from Encryption_algorithm.jpeg_domain import encrypt_image
from Encryption_algorithm.key_schedule import sample_key
from Feature_extraction.All_feature import extract_descriptor, EDDescriptor, save_descriptor, load_descriptor
from Privacy.dp_mechanism import DPConfig, privatize_vector
from Privacy.query_cache import cache_identifier
from Privacy.accountant import ReleaseLedger
from Retrieval_model.evaluate import load_checkpoint


def _session_key(session_dir: Path) -> bytes:
    fp = session_dir / 'session_key.bin'
    if fp.exists():
        return fp.read_bytes()
    key = os.urandom(32)
    fp.write_bytes(key)
    return key


def _load_ledger(path: Path, eps_limit: float, delta_limit: float) -> ReleaseLedger:
    ledger = ReleaseLedger(eps_limit, delta_limit)
    if path.exists():
        rows = json.loads(path.read_text(encoding='utf-8'))
        ledger.releases = [(float(r['epsilon']), float(r['delta']), str(r['release_id'])) for r in rows]
    return ledger


def _save_ledger(path: Path, ledger: ReleaseLedger):
    rows = [{'epsilon': e, 'delta': d, 'release_id': rid} for e, d, rid in ledger.releases]
    path.write_text(json.dumps(rows, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Algorithm 1 Phase 3: protected query processing with exact-query reuse')
    parser.add_argument('--query', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--cloud-store', default='cloud_store')
    parser.add_argument('--session-dir', default='query_session')
    parser.add_argument('--k', type=int, default=100)
    parser.add_argument('--device', default=None)
    parser.add_argument('--seed', type=int, default=314159)
    parser.add_argument('--epsilon-limit', type=float, default=math.inf)
    parser.add_argument('--delta-limit', type=float, default=1.0)
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt['config']
    p = cfg['privacy']
    eps = float(ckpt.get('epsilon', p['epsilon']))
    dp = DPConfig(eps, float(p['delta']), float(p['clip_bound']), str(p.get('adjacency','replacement')))
    analytical = bool(p.get('analytical_gaussian', True))

    session = Path(args.session_dir)
    cache_dir = session / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    sk = _session_key(session)
    uid = cache_identifier(args.query, sk)
    cache_file = cache_dir / f'{uid}.npz'
    ledger_file = session / 'privacy_ledger.json'
    ledger = _load_ledger(ledger_file, args.epsilon_limit, args.delta_limit)

    if cache_file.exists():
        desc = load_descriptor(cache_file)
        cache_status = 'reused exact-session descriptor'
    else:
        if not ledger.can_release(dp.epsilon, dp.delta):
            raise SystemExit('Approved cumulative privacy budget is insufficient for a fresh release.')
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, len(ledger.releases), 77]))
        key = sample_key(rng, 'matched')
        rep = encrypt_image(args.query, key, image_size=int(cfg['image_size']))
        clean = extract_descriptor(rep)
        vec, _ = privatize_vector(clean.flatten(), dp, rng=rng, analytical=analytical)
        desc = EDDescriptor.from_flat(vec, clean.num_blocks)
        save_descriptor(desc, cache_file)
        ledger.record(dp.epsilon, dp.delta, uid)
        _save_ledger(ledger_file, ledger)
        cache_status = 'fresh privatized descriptor released'

    model.eval()
    with torch.no_grad():
        v = torch.from_numpy(desc.vli).unsqueeze(0).float().to(device)
        z = torch.from_numpy(desc.tzcpb).unsqueeze(0).float().to(device)
        h = torch.from_numpy(desc.huffman).unsqueeze(0).float().to(device)
        q = model.encode(v, z, h).cpu().numpy()[0]

    cloud = Path(args.cloud_store)
    gallery = np.load(cloud / 'retrieval_index_embeddings.npy').astype(np.float32)
    meta = json.loads((cloud / 'retrieval_index_metadata.json').read_text(encoding='utf-8'))
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-12
    q = q / (np.linalg.norm(q) + 1e-12)
    scores = gallery @ q
    k = min(args.k, len(scores))
    order = np.argsort(-scores)[:k]
    result = [{**meta[i], 'score': float(scores[i])} for i in order]
    print(json.dumps({
        'cache_status': cache_status,
        'release_count': len(ledger.releases),
        'epsilon_spent_basic_composition': ledger.epsilon_spent,
        'delta_spent_basic_composition': ledger.delta_spent,
        'top_k': result,
    }, indent=2))

if __name__ == '__main__':
    main()
