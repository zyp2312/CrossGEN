# CrossGEN

Code for **cross-city traffic forecasting with limited target training-node coverage**.

## Installation

Use Python >=3.9 and install [PyTorch](https://pytorch.org/get-started/locally/) (`torch>=2.1,<3`), then run from the repository root:

```bash
python -m pip install 'numpy>=1.24,<2' 'torch-geometric>=2.6,<3' 'PyYAML>=6,<7'
```

## Run

Download and prepare data using [data/README.md](data/README.md). Example: PEMS04 → PEMS03.

```bash
# Pretrain on PEMS04.
python main.py pretrain --config configs/pems04.yaml --data data/prepared/PEMS04 --output outputs/pretrain/PEMS04 --device cuda:0

# Train CrossGEN on PEMS03.
python main.py train --config configs/pems03.yaml --data data/prepared/PEMS03 --split data/splits/PEMS03_10.json --source-checkpoint outputs/pretrain/PEMS04/best.pt --seed 0 --output outputs/PEMS04_to_PEMS03/seed-0 --device cuda:0

# Evaluate the saved checkpoint.
python main.py evaluate --checkpoint outputs/PEMS04_to_PEMS03/seed-0/best.pt --data data/prepared/PEMS03 --output outputs/PEMS04_to_PEMS03/seed-0/evaluation.json --device cuda:0
```

Use `--device cpu` without CUDA. Training accepts `--epochs`, `--seed`, `--coverage`
and `--variant {stfit,nt,crossgen-w,crossgen}`; source weights are required only for
`crossgen-w` and `crossgen`. Settings are in `configs/*.yaml`.
Use a new output directory per run, or add `--resume` with the same code and settings.

## Other commands

```bash
# Generate a new node split; pass its path with train --split and match --coverage.
python main.py make-split --nodes 358 --coverage 0.25 --node-seed 0 --output data/splits/PEMS03_25_generated.json

# Dry-run 80 train commands (16 pairs x 5 seeds); --execute checks data, splits, checkpoints and runs.
python main.py batch --matrix configs/experiments.json --data-root data/prepared --checkpoint-root outputs/pretrain --split-root data/splits --output outputs/paper --device cuda:0

# Average horizon-12 MAE per node group over complete adapt runs; writes summary.json.
python main.py summarize outputs/PEMS04_to_PEMS03/seed-*/result.json --output outputs/PEMS04_to_PEMS03/summary.json

# Smoke-test the whole pipeline on synthetic data; empty --output.
python main.py demo --config configs/defaults.yaml --output outputs/demo
```

Use `python main.py <command> --help` for all options.

## Acknowledgements and licenses

The ST-FiT baseline components in `models/` are adapted from
[InductiveST](https://github.com/LzyFischer/InductiveST) (no explicit license);
STGCN-derived portions are LGPL-2.1, see [LICENSE.txt](LICENSE.txt).
