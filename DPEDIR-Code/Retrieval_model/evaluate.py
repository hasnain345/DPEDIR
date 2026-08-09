from __future__ import annotations

import argparse
import json
import math
import numpy as np
import torch
from torch.utils.data import DataLoader

from Privacy.dp_mechanism import DPConfig
from .dataset import list_class_folder, DPEDIRSingleViewDataset
from .backbone import DPEDIRRetrievalModel
from .metrics import retrieval_metrics

@torch.no_grad()
def collect_embeddings(model, loader, device):
    model.eval()
    embs, labels, paths = [], [], []
    for v, z, h, y, p in loader:
        e = model.encode(v.to(device), z.to(device), h.to(device))
        embs.append(e.cpu().numpy())
        labels.append(y.numpy())
        paths.extend(list(p))
    return np.concatenate(embs, axis=0), np.concatenate(labels, axis=0), paths


def load_checkpoint(path: str, device: str):
    ckpt = torch.load(path, map_location=device)
    model = DPEDIRRetrievalModel(num_classes=int(ckpt['num_classes']), **ckpt['model_kwargs'])
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device), ckpt


def main():
    parser = argparse.ArgumentParser(description='Evaluate DPEDIR retrieval')
    parser.add_argument('--data', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--mode', default='matched', choices=['matched','unseen_permutation','unseen_sign','unseen_quality','unseen_entropy','full_drift'])
    parser.add_argument('--k', type=int, default=100)
    parser.add_argument('--device', default=None)
    parser.add_argument('--epsilon', type=float, default=None)
    args = parser.parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt['config']
    p = cfg['privacy']
    eps = float(ckpt.get('epsilon', p['epsilon'])) if args.epsilon is None else float(args.epsilon)
    dp = DPConfig(eps, float(p['delta']), float(p['clip_bound']), str(p.get('adjacency','replacement')))
    paths, labels, _ = list_class_folder(args.data)
    ds = DPEDIRSingleViewDataset(paths, labels, dp, image_size=int(cfg['image_size']), seed=int(cfg.get('seed',42))+501, key_mode=args.mode, analytical_gaussian=bool(p.get('analytical_gaussian',True)))
    loader = DataLoader(ds, batch_size=min(int(cfg['training']['batch_size']), len(ds)), shuffle=False, num_workers=0)
    emb, lab, _ = collect_embeddings(model, loader, device)
    print(json.dumps(retrieval_metrics(emb, lab, emb, lab, args.k), indent=2))

if __name__ == '__main__':
    main()
