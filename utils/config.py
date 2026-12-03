"""Explicit YAML composition without working-directory or import-path mutation."""
from copy import deepcopy
from pathlib import Path
import math
import yaml


def merge(left, right):
    result = deepcopy(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path, _stack=()):
    path = Path(path).resolve()
    if path in _stack:
        raise ValueError(f"Circular configuration inheritance: {path.name}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("Configuration must be a YAML mapping")
    result = {}
    parents = payload.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    for parent in parents:
        result = merge(result, load_config(path.parent / parent, (*_stack, path)))
    return merge(result, payload)


def select_variant(cfg, variant):
    """Select a paper variant without duplicating dataset configuration files."""
    recipes = {"stfit": "baseline", "nt": "window",
               "crossgen-w": "window", "crossgen": "joint"}
    if variant not in recipes:
        raise ValueError("Unknown model variant")
    result = merge(cfg, {"variant": variant, "recipe": recipes[variant]})
    if variant in ("stfit", "nt"):
        result.update(window_anchor=0.0, backbone_anchor=0.0)
    elif variant == "crossgen-w":
        result["backbone_anchor"] = 0.0
    return result


def validate_config(cfg):
    if cfg["variant"] not in ("stfit", "nt", "crossgen-w", "crossgen"):
        raise ValueError("Unknown model variant")
    if cfg["recipe"] not in ("baseline", "window", "joint"):
        raise ValueError("Unknown training recipe")
    expected = {"stfit": "baseline", "crossgen-w": "window", "crossgen": "joint"}
    if cfg["variant"] in expected and cfg["recipe"] != expected[cfg["variant"]]:
        raise ValueError("Variant and training recipe do not match")
    if cfg["variant"] == "nt" and cfg["recipe"] not in ("window", "joint"):
        raise ValueError("NT must use a source-free window or joint recipe")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    for key in ("epochs", "batch_size", "eval_batch_size", "hidden_channels", "latent_dim",
                "vae_hidden_dim", "vae_layers", "tolerance", "threads"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["epochs"] < 2:
        raise ValueError("At least two epochs are needed for alternating training and validation")
    if cfg["history"] != 12 or cfg["horizon"] != 12 or cfg["channels"] != 1:
        raise ValueError("This implementation supports the single-channel P=Q=12 backbone")
    if type(cfg["coverage"]) not in (int, float) or not math.isfinite(cfg["coverage"]) or not 0 < cfg["coverage"] <= 1:
        raise ValueError("coverage must lie in (0, 1]")
    if cfg["window_split"] != "historical":
        raise ValueError("Only documented historical window boundaries are implemented")
    if cfg["graph_normalization"] not in ("sample", "batch"):
        raise ValueError("graph_normalization must be sample or batch")
    if cfg["vae_hidden_dim"] != cfg["latent_dim"]:
        # Keep dimensions compatible with the supported pretrained checkpoint layout.
        raise ValueError("The archived baseline layout requires vae_hidden_dim == latent_dim")
    for key in ("lr", "weight_decay", "window_anchor", "backbone_anchor"):
        if type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if cfg["lr"] == 0:
        raise ValueError("lr must be positive")
    for key in ("mix_lambda", "dropout", "vae_dropout"):
        if type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]) or not 0 <= cfg[key] <= 1:
            raise ValueError(f"{key} must be finite in [0,1]")
    if type(cfg["gamma"]) not in (int, float) or not math.isfinite(cfg["gamma"]) or cfg["gamma"] <= 0:
        raise ValueError("gamma must be finite and positive")
    if not isinstance(cfg["milestones"], (list, tuple)) or any(
            type(step) is not int or step < 0 for step in cfg["milestones"]):
        raise ValueError("milestones must be a list of nonnegative integers")
    if cfg["variant"] in ("stfit", "nt") and (cfg["window_anchor"] or cfg["backbone_anchor"]):
        raise ValueError("Source-free variants must have zero source anchoring")
    if cfg["recipe"] != "joint" and cfg["backbone_anchor"]:
        raise ValueError("Backbone anchoring requires the joint recipe")
    return cfg


def model_config(cfg, num_nodes):
    """Translate public options once; retain the checkpoint-compatible module API."""
    return {
        "model": {"num_nodes": num_nodes, "in_channels": cfg["channels"],
                  "hidden_channels": cfg["hidden_channels"], "out_channels": cfg["horizon"],
                  "kernel_size": 3, "K": 2, "normalization": "sym", "bias": True},
        "vae": {"input_dim": cfg["channels"], "hidden_dim": cfg["vae_hidden_dim"],
                "latent_dim": cfg["latent_dim"], "num_layers": cfg["vae_layers"],
                "dropout": cfg["vae_dropout"], "variance": 0.1},
        "graph": {"hidden_dim": cfg["hidden_channels"], "node2edge_type": "cosine"},
        "input_size": cfg["channels"], "window_size": cfg["history"] + cfg["horizon"],
        "horizon": cfg["horizon"], "train_node_ratio": cfg["coverage"],
        "dropout": cfg["dropout"], "batch_norm": False, "aug_node": True,
        "sim_loss": True, "aug_loss": "MSE", "anchor_lambda": cfg["mix_lambda"],
        "vae_loss_weight": 2, "dynamic_graph": True, "random_graph": False,
        "gumbel_softmax": True, "sparse_threshold": 0.9, "gumbel_tau": 1,
        "graph_normalization": cfg["graph_normalization"],
    }

