from __future__ import annotations

import numpy as np


def cosine_similarity_matrix(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    q = np.asarray(query, dtype=np.float32)
    g = np.asarray(gallery, dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
    return q @ g.T


def retrieval_metrics(query_emb, query_labels, gallery_emb, gallery_labels, k: int = 100) -> dict:
    query_emb = np.asarray(query_emb)
    gallery_emb = np.asarray(gallery_emb)
    query_labels = np.asarray(query_labels)
    gallery_labels = np.asarray(gallery_labels)
    sims = cosine_similarity_matrix(query_emb, gallery_emb)
    k_eff = min(int(k), gallery_emb.shape[0])
    aps, ps, rs = [], [], []
    for qi in range(query_emb.shape[0]):
        order = np.argsort(-sims[qi])[:k_eff]
        rel = (gallery_labels[order] == query_labels[qi]).astype(np.float32)
        total_rel = int(np.sum(gallery_labels == query_labels[qi]))
        if total_rel == 0:
            continue
        prec = np.cumsum(rel) / (np.arange(k_eff) + 1.0)
        aps.append(float(np.sum(prec * rel) / min(total_rel, k_eff)))
        ps.append(float(rel.mean()))
        rs.append(float(rel.sum() / total_rel))
    return {
        'mAP@K': float(np.mean(aps)) if aps else 0.0,
        'P@K': float(np.mean(ps)) if ps else 0.0,
        'R@K': float(np.mean(rs)) if rs else 0.0,
        'K': int(k_eff),
    }
