from __future__ import annotations

import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from scipy.stats import gaussian_kde


def topk_score_features(score_matrix: np.ndarray, k: int = 100) -> np.ndarray:
    s = np.sort(np.asarray(score_matrix, dtype=np.float32), axis=1)[:, ::-1]
    k = min(k, s.shape[1])
    top = s[:, :k]
    # Keep the top-K scores and several compact statistics used by score attacks.
    return np.concatenate([
        top,
        top.mean(axis=1, keepdims=True),
        top.std(axis=1, keepdims=True),
        top[:, :1] - top[:, -1:],
    ], axis=1)


def _metrics(y_true, prob):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_true, prob)
    valid = np.where(fpr <= 0.01)[0]
    tpr1 = float(tpr[valid[-1]]) if valid.size else 0.0
    return {
        'accuracy': float(accuracy_score(y_true, pred)),
        'auc': float(roc_auc_score(y_true, prob)),
        'tpr_at_1pct_fpr': tpr1,
    }


def score_statistic_attack(member_scores, nonmember_scores, k: int = 100, seed: int = 42):
    xm = topk_score_features(member_scores, k)
    xn = topk_score_features(nonmember_scores, k)
    x = np.concatenate([xm, xn])
    y = np.concatenate([np.ones(len(xm)), np.zeros(len(xn))])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    split = len(y) // 2
    tr, te = idx[:split], idx[split:]
    clf = LogisticRegression(max_iter=2000).fit(x[tr], y[tr])
    return _metrics(y[te], clf.predict_proba(x[te])[:, 1])


def likelihood_ratio_attack(member_scores, nonmember_scores, k: int = 100):
    # One-dimensional calibrated score-density estimate based on maximum similarity.
    sm = np.sort(member_scores, axis=1)[:, -1]
    sn = np.sort(nonmember_scores, axis=1)[:, -1]
    kde_m, kde_n = gaussian_kde(sm), gaussian_kde(sn)
    values = np.concatenate([sm, sn])
    y = np.concatenate([np.ones(len(sm)), np.zeros(len(sn))])
    pm = kde_m(values) + 1e-12
    pn = kde_n(values) + 1e-12
    prob = pm / (pm + pn)
    return _metrics(y, prob)


def main():
    parser = argparse.ArgumentParser(description='MIA utilities for saved member/non-member similarity matrices')
    parser.add_argument('--member-scores', required=True, help='.npy matrix')
    parser.add_argument('--nonmember-scores', required=True, help='.npy matrix')
    parser.add_argument('--k', type=int, default=100)
    args = parser.parse_args()
    m = np.load(args.member_scores)
    n = np.load(args.nonmember_scores)
    print(json.dumps({
        'score_statistic_lr': score_statistic_attack(m, n, args.k),
        'likelihood_ratio_mia': likelihood_ratio_attack(m, n, args.k),
        'shadow_model_mia_note': 'Use score_statistic_attack on shadow-model generated member/non-member score matrices.',
    }, indent=2))

if __name__ == '__main__':
    main()
