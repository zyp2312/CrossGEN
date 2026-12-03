# Data

Download to `data/raw/`:

- **PEMS03/04/08:** [Zenodo](https://doi.org/10.5281/zenodo.7816008).
- **CA03/CA06:** extract `CA03_CA06_20261202.zip` to `data/raw/`, keeping the `CA03/` and `CA06/` directories.
- **Shenzhen/Chengdu:** [SZ_DIDI.zip](https://huggingface.co/datasets/hkuds/OpenCity-dataset/resolve/6fbaa4d0bb99bfef7ee635326d4d09332d8f4d7b/SZ_DIDI.zip) / [CD_DIDI.zip](https://huggingface.co/datasets/hkuds/OpenCity-dataset/resolve/6fbaa4d0bb99bfef7ee635326d4d09332d8f4d7b/CD_DIDI.zip).

From the repository root, prepare NPY or NPZ (`data` key) arrays shaped `[time,nodes,channels]` or `[time,nodes]`:

```bash
python main.py prepare --input data/raw/PEMS04.npz --dataset PEMS04 --channel 0 --output data/prepared/PEMS04
python main.py prepare --input data/raw/PEMS03.npz --dataset PEMS03 --channel 0 --output data/prepared/PEMS03
python main.py prepare --input data/raw/PEMS08.npz --dataset PEMS08 --channel 0 --output data/prepared/PEMS08
python main.py prepare --input data/raw/CA03/CA03.npz --dataset CA03 --channel 0 --output data/prepared/CA03
python main.py prepare --input data/raw/CA06/CA06.npz --dataset CA06 --channel 0 --output data/prepared/CA06

unzip data/raw/SZ_DIDI.zip -d data/raw
unzip data/raw/CD_DIDI.zip -d data/raw
python main.py prepare --input data/raw/SZ_DIDI/SZ_DIDI.npz --dataset Shenzhen --channel 0 --sampling-minutes 10 --output data/prepared/Shenzhen
python main.py prepare --input data/raw/CD_DIDI/CD_DIDI.npz --dataset Chengdu --channel 0 --sampling-minutes 10 --output data/prepared/Chengdu
```

For local PEMS `.npy` copies, replace the `.npz` input suffix with `.npy`. Already prepared datasets can be used directly.

Use the flow-dataset splits in `data/splits/`. The Shenzhen/Chengdu `*_10_generated.json` files are newly sampled splits (node seed 0). Create other splits with `make-split`.

`raw/` stores downloaded data; `prepared/` stores training arrays. Both are ignored by Git.
