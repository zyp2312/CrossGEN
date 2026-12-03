"""Source pretraining, alternating target adaptation and checkpoint evaluation."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import platform
import time
import numpy as np
import torch
from utils import __version__
from utils.checkpoints import initialize_source
from utils.config import model_config, validate_config
from utils.data import load_prepared, fit_scaler, historical_ranges, load_nodes, make_loader
from utils.metrics import evaluate
from models.crossgen import CrossGEN
from models.stfit import STFiT
from utils.common import atomic_json, atomic_torch, restore_rng, rng_state, seed_all, sha256


def make_optimizer(model, cfg):
    if cfg["recipe"] == "joint":
        slow, fast = [], []
        for name, parameter in model.named_parameters():
            is_slow = name.startswith(("graph_learner.", "st_block_")) and ".residual_" not in name
            (slow if is_slow else fast).append(parameter)
        optimizer = torch.optim.Adam([
            {"params": fast, "lr": cfg["lr"], "role": "head_vae_residual"},
            {"params": slow, "lr": cfg["lr"] * 0.1, "role": "source_backbone"},
        ], weight_decay=cfg["weight_decay"])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, cfg["milestones"], gamma=cfg["gamma"])
    return optimizer, scheduler


def anchor_loss(model, anchors, window_phase):
    loss = next(model.parameters()).new_zeros(())
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and name in anchors and name.startswith("vae.") == window_phase:
            loss = loss + (parameter - anchors[name].to(parameter)).square().sum()
    return loss


def train_epoch(model, loader, scaler, optimizer, anchors, cfg, epoch, device):
    model.train()
    # Even epochs update the window generator; odd epochs update graph/backbone.
    window_phase = epoch % 2 == 0
    mean, std = scaler.flatten().to(device)
    total, batches = 0.0, 0
    for windows in loader:
        # Restore flags before forward as in the archived trainers. Freezing
        # after forward allows forecasts to supervise the window generator.
        for parameter in model.parameters():
            parameter.requires_grad = True
        windows = windows.to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction, future, _, vae_loss = model(windows[..., :12], windows[..., -12:])
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith("vae.") == window_phase
        if window_phase:
            nodes = windows.shape[1]
            truth, prediction = future[:, nodes:, 0], prediction[:, nodes:]
            # ST-FiT supervises virtual forecasts on the original scale; NT/transfer do not.
            if cfg["recipe"] == "baseline":
                truth, prediction = truth * std + mean, prediction * std + mean
            loss = 0.01 * vae_loss + (truth - prediction).abs().mean()
            if cfg["window_anchor"]:
                loss = loss + cfg["window_anchor"] * anchor_loss(model, anchors, True)
        else:
            truth = windows[..., 0, -12:] * std + mean
            prediction = prediction[:, :windows.shape[1]] * std + mean
            loss = (truth - prediction).abs().mean()
            if cfg["backbone_anchor"]:
                loss = loss + cfg["backbone_anchor"] * anchor_loss(model, anchors, False)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        # Warm up target-specific parameters before updating the slow source group.
        if cfg["recipe"] == "joint" and epoch < 10:
            for parameter in optimizer.param_groups[1]["params"]:
                parameter.grad = None
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("Nonfinite gradient")
        optimizer.step()
        total += loss.item()
        batches += 1
    if not batches:
        raise ValueError("Training loader is empty")
    return total / batches


def build_model(cfg, num_nodes):
    cls = CrossGEN if cfg["recipe"] == "joint" else STFiT
    return cls(model_config(cfg, num_nodes))


def code_hash():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    paths = [root / "main.py"]
    for directory in ("models", "utils"):
        paths.extend((root / directory).glob("*.py"))
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def canonical_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def groups_for_nodes(nodes):
    observed = set(nodes["train_nodes"])
    return {"all": list(range(len(nodes["test_nodes"]))),
            "observed": [i for i, node in enumerate(nodes["test_nodes"]) if node in observed],
            "unobserved": [i for i, node in enumerate(nodes["test_nodes"]) if node not in observed]}


def run_training(config, data_dir, output_dir, split_path=None, source_checkpoint=None,
                 device="cpu", stage="adapt", resume=False):
    cfg = deepcopy(config)
    cfg.pop("node_seed", None)
    if stage == "pretrain":
        cfg.update(variant="nt", recipe="window", coverage=1.0, window_anchor=0.0,
                   backbone_anchor=0.0, graph_normalization="sample")
        if source_checkpoint:
            raise ValueError("Pretraining starts from scratch; no source checkpoint")
    validate_config(cfg)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    flow, manifest = load_prepared(data_dir, cfg["dataset"])
    if "expected_shape" in cfg and list(flow.shape) != cfg["expected_shape"]:
        raise ValueError("Prepared shape differs from the registered dataset shape")
    if "sampling_minutes" in cfg and manifest["sampling_minutes"] != cfg["sampling_minutes"]:
        raise ValueError("Prepared sampling interval differs from the registered dataset setting")
    if stage == "pretrain" or cfg["coverage"] == 1 and split_path is None:
        every = list(range(flow.shape[1]))
        nodes = {"train_nodes": every, "val_nodes": every, "test_nodes": every}
    else:
        if split_path is None:
            raise ValueError("Pass a fixed --split; use python main.py make-split for new experiments")
        nodes = load_nodes(split_path, flow.shape[1], cfg["coverage"])
    if len(nodes["train_nodes"]) < 1:
        raise ValueError("No training nodes selected")
    seed_all(cfg["seed"], cfg["threads"])
    model = build_model(cfg, flow.shape[1]).to(device)
    anchors, transfer = initialize_source(model, source_checkpoint, cfg["variant"])
    source_metadata = transfer.get("source_metadata", {})
    if source_metadata.get("dataset") == cfg["dataset"]:
        raise ValueError("Cross-city transfer cannot use a source checkpoint from the target dataset")
    identity = {"config": {k: v for k, v in cfg.items() if k != "epochs"},
                "flow_sha256": manifest["flow_sha256"], "nodes_sha256": canonical_hash(nodes),
                "source_sha256": sha256(source_checkpoint) if source_checkpoint else None,
                "code_sha256": code_hash(), "stage": stage}
    fingerprint = canonical_hash(identity)
    output = Path(output_dir)
    state = None
    if resume:
        # last.pt contains Python/NumPy RNG states and is a trusted local resume
        # artifact. Public source loading uses weights_only=True separately.
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Resume configuration, data, split, source or code changed")
        if cfg["epochs"] < state["epoch"] + 1:
            raise ValueError("Cannot resume to an earlier epoch")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run output must be empty, or pass --resume: {output}")
    output.mkdir(parents=True, exist_ok=True)
    scaler = state["scaler"] if state else fit_scaler(flow, nodes["train_nodes"])
    starts = historical_ranges(len(flow))
    train = make_loader(flow, nodes["train_nodes"], starts["train"], scaler, cfg["batch_size"], True)
    val = make_loader(flow, nodes["val_nodes"], starts["val"], scaler, cfg["eval_batch_size"])
    optimizer, scheduler = make_optimizer(model, cfg)
    best, best_loss, best_epoch, patience, first_epoch = None, float("inf"), None, 0, 0
    if state:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best, best_loss, best_epoch = state["best"], state["best_loss"], state["best_epoch"]
        patience, first_epoch = state["patience"], state["epoch"] + 1
        restore_rng(state["rng"])
    metadata = {"schema": "crossgen.run.v1", "stage": stage, "dataset": cfg["dataset"],
                "variant": cfg["variant"], "recipe": cfg["recipe"], "seed": cfg["seed"],
                "version": __version__, "fingerprint": fingerprint,
                "flow_sha256": manifest["flow_sha256"], "nodes_sha256": identity["nodes_sha256"],
                "source_sha256": identity["source_sha256"]}
    metadata["experiment_sha256"] = canonical_hash({
        **identity, "config": {k: v for k, v in cfg.items() if k != "seed"}})
    metadata["source_dataset"] = source_metadata.get("dataset")
    atomic_json(output / "config.json", {"config": cfg, "identity": identity, "transfer": transfer,
                "nodes": nodes, "scaler": scaler.flatten().tolist(),
                "window_ranges": {k: [r.start, r.stop] for k, r in starts.items()},
                "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                                "numpy": np.__version__, "device": device}})
    started = time.perf_counter()
    for epoch in range(first_epoch, cfg["epochs"]):
        if patience >= cfg["tolerance"] and stage != "pretrain":
            break
        loss = train_epoch(model, train, scaler, optimizer, anchors, cfg, epoch, device)
        val_loss = None
        if epoch % 2 == 1:
            scheduler.step()
            val_loss = evaluate(model, val, scaler, {"all": list(range(len(nodes["val_nodes"])))}, device)["all"]["12"]["mae"]
            if val_loss < best_loss:
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_loss, best_epoch, patience = val_loss, epoch, 0
            else:
                patience += 1
        state = {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                 "best": best, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "epoch": epoch, "best_epoch": best_epoch, "best_loss": best_loss, "patience": patience,
                 "rng": rng_state(), "scaler": scaler.cpu(), "fingerprint": fingerprint}
        atomic_torch(output / "last.pt", state)
        event = {"epoch": epoch, "phase": "window" if epoch % 2 == 0 else "graph_backbone",
                 "train_loss": loss, "validation_mae": val_loss, "best_epoch": best_epoch,
                 "learning_rates": [g["lr"] for g in optimizer.param_groups]}
        with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
        print(json.dumps(event), flush=True)
    if best is None:
        raise RuntimeError("No finite validation-selected model")
    model.load_state_dict(best, strict=True)
    evaluation_rng = {"torch": torch.get_rng_state()}
    if device.startswith("cuda"):
        evaluation_rng["cuda"] = torch.cuda.get_rng_state_all()
    public_checkpoint = {"model": best, "config": cfg, "scaler": scaler.cpu(), "nodes": nodes,
                         "num_nodes": flow.shape[1], "metadata": metadata,
                         "evaluation_rng": evaluation_rng}
    atomic_torch(output / "best.pt", public_checkpoint)
    # Test is constructed only after checkpoint selection. Source pretraining
    # selects on source validation but does not inspect a test split.
    metrics = None
    if stage != "pretrain":
        test = make_loader(flow, nodes["test_nodes"], starts["test"], scaler, cfg["eval_batch_size"])
        metrics = evaluate(model, test, scaler, groups_for_nodes(nodes), device)
    result = {**metadata, "status": "complete", "epochs_executed": state["epoch"] + 1,
              "best_epoch": best_epoch, "validation_mae": best_loss, "coverage": cfg["coverage"],
              "metrics": metrics, "metric_scope": "cumulative first 3/6/12 forecast steps; original scale",
              "checkpoint_sha256": sha256(output / "best.pt"),
              "current_invocation_seconds": time.perf_counter() - started,
              "test_evaluations": 0 if stage == "pretrain" else 1}
    atomic_json(output / "result.json", result)
    return result


def evaluate_checkpoint(checkpoint, data_dir, output_path, device="cpu", eval_seed=None):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg, nodes = payload["config"], payload["nodes"]
    validate_config(cfg)
    flow, manifest = load_prepared(data_dir, cfg["dataset"])
    if manifest["flow_sha256"] != payload["metadata"]["flow_sha256"]:
        raise ValueError("Evaluation data differs from training data")
    if payload["metadata"]["stage"] == "pretrain":
        raise ValueError("Evaluate an adapted target checkpoint; pretraining does not use the test split")
    if Path(output_path).exists():
        raise FileExistsError(output_path)
    seed_all(cfg["seed"] if eval_seed is None else eval_seed, cfg["threads"])
    model = build_model(cfg, payload["num_nodes"]).to(device)
    model.load_state_dict(payload["model"], strict=True)
    loader = make_loader(flow, nodes["test_nodes"], historical_ranges(len(flow))["test"],
                         payload["scaler"], cfg["eval_batch_size"])
    if eval_seed is None:
        torch.set_rng_state(payload["evaluation_rng"]["torch"])
        if device.startswith("cuda") and "cuda" in payload["evaluation_rng"]:
            torch.cuda.set_rng_state_all(payload["evaluation_rng"]["cuda"])
    result = {"metadata": payload["metadata"], "eval_seed": eval_seed,
              "rng": "saved test state" if eval_seed is None else "explicit evaluation seed",
              "metrics": evaluate(model, loader, payload["scaler"], groups_for_nodes(nodes), device)}
    atomic_json(output_path, result)
    return result
