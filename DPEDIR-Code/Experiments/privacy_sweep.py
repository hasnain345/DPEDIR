from __future__ import annotations

import argparse
from pathlib import Path
from Retrieval_model.train import train_model


def main():
    parser = argparse.ArgumentParser(description='Train the manuscript privacy-budget sweep')
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', default='config/default.yaml')
    parser.add_argument('--out', default='runs/privacy_sweep')
    parser.add_argument('--device', default=None)
    parser.add_argument('--epsilons', nargs='*', type=float, default=[0.5,1.0,2.0,5.0,10.0,float('inf')])
    args = parser.parse_args()
    for eps in args.epsilons:
        tag = 'inf' if eps == float('inf') else str(eps).replace('.','p')
        print(f'=== epsilon={eps} ===')
        train_model(args.data, args.config, str(Path(args.out) / f'eps_{tag}'), eps, args.device)

if __name__ == '__main__':
    main()
