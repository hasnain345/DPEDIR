from __future__ import annotations

import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from Privacy.dp_mechanism import DPConfig
from Retrieval_model.dataset import list_class_folder, stratified_split, DPEDIRSingleViewDataset
from Retrieval_model.evaluate import load_checkpoint, collect_embeddings
from Retrieval_model.metrics import retrieval_metrics

MODES = ['matched','unseen_permutation','unseen_sign','unseen_quality','unseen_entropy','full_drift']


def main():
    parser = argparse.ArgumentParser(description='Table 12 key-component drift evaluation')
    parser.add_argument('--data', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--k', type=int, default=100)
    parser.add_argument('--device', default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt['config']
    p = cfg['privacy']
    dp = DPConfig(float(ckpt.get('epsilon', p['epsilon'])), float(p['delta']), float(p['clip_bound']), str(p.get('adjacency','replacement')))
    analytical = bool(p.get('analytical_gaussian', True))

    paths, labels, _ = list_class_folder(args.data)
    gallery_p, gallery_y, query_p, query_y = stratified_split(paths, labels, train_ratio=0.7, seed=args.seed)
    if not query_p:
        raise SystemExit('Need at least two images per class for a query/gallery split.')
    batch = min(int(cfg['training']['batch_size']), max(1, len(gallery_p)))

    gallery_ds = DPEDIRSingleViewDataset(gallery_p, gallery_y, dp, int(cfg['image_size']), args.seed + 10, 'matched', analytical)
    gallery_loader = DataLoader(gallery_ds, batch_size=batch, shuffle=False, num_workers=0)
    g_emb, g_lab, _ = collect_embeddings(model, gallery_loader, device)

    results = {}
    matched_map = None
    for mi, mode in enumerate(MODES):
        query_ds = DPEDIRSingleViewDataset(query_p, query_y, dp, int(cfg['image_size']), args.seed + 100 + mi, mode, analytical)
        query_loader = DataLoader(query_ds, batch_size=min(batch, len(query_ds)), shuffle=False, num_workers=0)
        q_emb, q_lab, _ = collect_embeddings(model, query_loader, device)
        m = retrieval_metrics(q_emb, q_lab, g_emb, g_lab, args.k)
        if mode == 'matched':
            matched_map = m['mAP@K']
        drop = 0.0 if mode == 'matched' or not matched_map else 100.0 * (matched_map - m['mAP@K']) / matched_map
        results[mode] = {**m, 'relative_mAP_drop_percent': float(drop)}
    print(json.dumps(results, indent=2))

if __name__ == '__main__':
    main()
