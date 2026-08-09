from __future__ import annotations

import torch
import torch.nn.functional as F


def symmetric_contrastive_loss(z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    if z_a.shape != z_b.shape:
        raise ValueError('Positive-view embeddings must have the same shape.')
    logits = z_a @ z_b.T / float(temperature)
    labels = torch.arange(z_a.shape[0], device=z_a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
