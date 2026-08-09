from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm

from Privacy.dp_mechanism import DPConfig
from .dataset import list_class_folder, stratified_split, DPEDIRPairDataset, DPEDIRSingleViewDataset
from .backbone import DPEDIRRetrievalModel
from .losses import symmetric_contrastive_loss
from .evaluate import collect_embeddings
from .metrics import retrieval_metrics


def _load_config(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def train_model(data_root: str, config_path: str, output_dir: str, epsilon: float | None = None, device: str | None = None):
    cfg = _load_config(config_path)
    seed = int(cfg.get('seed', 42))
    torch.manual_seed(seed)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    paths, labels, class_to_idx = list_class_folder(data_root)
    tr_p, tr_y, te_p, te_y = stratified_split(paths, labels, train_ratio=0.7, seed=seed)
    if len(te_p) == 0:
        raise ValueError('The split produced no evaluation images. Add at least two images per class.')

    p_cfg = cfg['privacy']
    eps = float(p_cfg['epsilon']) if epsilon is None else float(epsilon)
    dp_cfg = DPConfig(epsilon=eps, delta=float(p_cfg['delta']), clip_bound=float(p_cfg['clip_bound']), adjacency=str(p_cfg.get('adjacency','replacement')))
    analytical = bool(p_cfg.get('analytical_gaussian', True))
    image_size = int(cfg['image_size'])

    train_ds = DPEDIRPairDataset(tr_p, tr_y, dp_cfg, image_size=image_size, seed=seed, analytical_gaussian=analytical)
    eval_ds = DPEDIRSingleViewDataset(te_p, te_y, dp_cfg, image_size=image_size, seed=seed + 1, key_mode='matched', analytical_gaussian=analytical)
    tcfg = cfg['training']
    batch_size = min(int(tcfg['batch_size']), max(1, len(train_ds)))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    eval_loader = DataLoader(eval_ds, batch_size=min(batch_size, len(eval_ds)), shuffle=False, num_workers=0)

    mcfg = cfg['model']
    max_blocks = (image_size // int(cfg['block_size'])) ** 2
    model_kwargs = dict(
        embedding_dim=int(mcfg['embedding_dim']), num_layers=int(mcfg['num_layers']),
        num_heads=int(mcfg['num_heads']), feedforward_dim=int(mcfg['feedforward_dim']),
        dropout=float(mcfg['dropout']), attention_dropout=float(mcfg.get('attention_dropout', mcfg['dropout'])),
        max_blocks=max_blocks,
    )
    model = DPEDIRRetrievalModel(num_classes=len(class_to_idx), **model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg['learning_rate']), weight_decay=float(tcfg['weight_decay']))
    temperature = float(tcfg['temperature'])
    contrastive_weight = float(tcfg['contrastive_weight'])
    epochs = int(tcfg['epochs'])

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    history = []
    best_map = -1.0
    for epoch in range(1, epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        n_seen = 0
        bar = tqdm(train_loader, desc=f'Epoch {epoch}/{epochs}', leave=False)
        for va, za, ha, vb, zb, hb, y in bar:
            va, za, ha = va.to(device), za.to(device), ha.to(device)
            vb, zb, hb = vb.to(device), zb.to(device), hb.to(device)
            y = y.to(device)
            z_a, logits_a = model(va, za, ha)
            z_b, logits_b = model(vb, zb, hb)
            sup = 0.5 * (F.cross_entropy(logits_a, y) + F.cross_entropy(logits_b, y))
            con = symmetric_contrastive_loss(z_a, z_b, temperature) if y.numel() > 1 else torch.zeros((), device=device)
            loss = sup + contrastive_weight * con
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * y.numel()
            n_seen += y.numel()
            bar.set_postfix(loss=f'{loss_sum/max(1,n_seen):.4f}')

        emb, lab, _ = collect_embeddings(model, eval_loader, device)
        metrics = retrieval_metrics(emb, lab, emb, lab, k=min(int(cfg['retrieval']['k']), max(1, len(lab))))
        rec = {'epoch': epoch, 'loss': loss_sum / max(1, n_seen), **metrics}
        history.append(rec)
        print(json.dumps(rec))
        if metrics['mAP@K'] > best_map:
            best_map = metrics['mAP@K']
            torch.save({
                'state_dict': model.state_dict(), 'model_kwargs': model_kwargs, 'num_classes': len(class_to_idx),
                'class_to_idx': class_to_idx, 'config': cfg, 'epsilon': eps,
            }, out / 'model_best.pt')

    torch.save({
        'state_dict': model.state_dict(), 'model_kwargs': model_kwargs, 'num_classes': len(class_to_idx),
        'class_to_idx': class_to_idx, 'config': cfg, 'epsilon': eps,
    }, out / 'model_last.pt')
    (out / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    return history


def main():
    parser = argparse.ArgumentParser(description='Train DPEDIR with two key-rotated protected views')
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', default='config/default.yaml')
    parser.add_argument('--out', default='runs/dpedir')
    parser.add_argument('--epsilon', type=float, default=None)
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    train_model(args.data, args.config, args.out, args.epsilon, args.device)

if __name__ == '__main__':
    main()
