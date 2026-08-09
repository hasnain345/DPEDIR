from __future__ import annotations

import argparse
import time
import numpy as np


def main():
    parser = argparse.ArgumentParser(description='System-level embedding search latency and storage measurement')
    parser.add_argument('--sizes', nargs='+', type=int, default=[10000,50000,100000,500000])
    parser.add_argument('--dim', type=int, default=256)
    parser.add_argument('--queries', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    for n in args.sizes:
        gallery = rng.normal(size=(n, args.dim)).astype(np.float32)
        gallery /= np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-12
        q = rng.normal(size=(args.queries, args.dim)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
        t0 = time.perf_counter()
        for row in q:
            scores = gallery @ row
            np.argpartition(scores, -min(100,n))[-min(100,n):]
        ms = 1000.0 * (time.perf_counter() - t0) / args.queries
        storage_mb = gallery.nbytes / (1024.0 ** 2)
        print(f'N={n:>7} dim={args.dim} storage_MB={storage_mb:.2f} mean_query_ms={ms:.3f}')

if __name__ == '__main__':
    main()
