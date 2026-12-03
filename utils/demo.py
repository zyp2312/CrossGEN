"""Small synthetic end-to-end example; its results are never paper measurements."""
from pathlib import Path
import numpy as np
from utils.config import merge
from utils.data import prepare_data, generate_split
from utils.train import run_training, evaluate_checkpoint
from utils.metrics import summarize
from utils.common import atomic_json


def run_demo(config, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Demo output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(23)
    times = np.arange(144, dtype=np.float32)[:, None]
    for name, nodes in (("synthetic-source", 8), ("synthetic-target", 10)):
        values = (20 + 3 * np.sin(times / 8 + np.arange(nodes)[None] / 3)
                  + rng.normal(0, 0.2, size=(144, nodes))).astype("float32")[..., None]
        raw = output / f"{name}.npy"
        np.save(raw, values)
        prepare_data(raw, output / name, name)
    split = output / "target-split.json"
    generate_split(10, 0.5, 7, split)
    common = merge(config, {"epochs": 2, "hidden_channels": 8, "latent_dim": 8,
                           "vae_hidden_dim": 8, "vae_layers": 1, "vae_dropout": 0.0,
                           "dropout": 0.0, "batch_size": 8, "eval_batch_size": 8,
                           "coverage": 0.5})
    source_cfg = merge(common, {"dataset": "synthetic-source"})
    source_cfg.pop("expected_shape", None)
    run_training(source_cfg, output / "synthetic-source", output / "pretrain", stage="pretrain")
    result_paths = []
    for variant, recipe, seed in (("stfit", "baseline", 0), ("nt", "window", 0),
                                  ("crossgen-w", "window", 0), ("crossgen", "joint", 0),
                                  ("crossgen", "joint", 10)):
        target_cfg = merge(common, {"dataset": "synthetic-target", "variant": variant,
                           "recipe": recipe, "seed": seed,
                           "graph_normalization": "sample",
                           "window_anchor": 0.001 if variant.startswith("crossgen") else 0.0,
                           "backbone_anchor": 1e-5 if variant == "crossgen" else 0.0})
        target_cfg.pop("expected_shape", None)
        directory = output / f"{variant}-s{seed}"
        source = output / "pretrain/best.pt" if variant.startswith("crossgen") else None
        run_training(target_cfg, output / "synthetic-target", directory, split, source)
        result_paths.append(directory / "result.json")
    evaluated = evaluate_checkpoint(output / "crossgen-s0/best.pt", output / "synthetic-target",
                                    output / "evaluation.json")
    import json
    original = json.loads((output / "crossgen-s0/result.json").read_text())
    if evaluated["metrics"] != original["metrics"]:
        raise AssertionError("Saved evaluation RNG did not reproduce target metrics")
    summarize(result_paths, output / "summary.json")
    atomic_json(output / "demo.json", {"status": "complete", "data": "synthetic only",
                 "checks": ["source pretraining", "four variants", "two model seeds",
                            "checkpoint loading", "saved stochastic evaluation", "group metrics", "aggregation"]})
    return {"status": "complete", "output": str(output), "data": "synthetic only"}

