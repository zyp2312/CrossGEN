"""Tensor-only public checkpoints and explicit source-module loading."""
import torch


def read_weights(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = {}
    if isinstance(payload, dict) and "model" in payload:
        metadata = payload.get("metadata", {})
        payload = payload["model"]
    if not isinstance(payload, dict) or not payload or not all(isinstance(v, torch.Tensor) for v in payload.values()):
        raise ValueError("Checkpoint must contain a tensor state_dict or a public model checkpoint")
    normalized = {k.removeprefix("module."): v for k, v in payload.items()}
    if len(normalized) != len(payload):
        raise ValueError("Duplicate parameter names after removing module. prefix")
    if not all(torch.isfinite(v).all() for v in normalized.values()):
        raise ValueError("Checkpoint contains nonfinite tensors")
    return normalized, metadata


def initialize_source(model, path, variant):
    """Load selected source tensors strictly, excluding residuals from loading and anchors."""
    if variant not in ("crossgen-w", "crossgen"):
        if path:
            raise ValueError("Source-free variants cannot load source weights")
        return {}, {"loaded_keys": [], "tensor_count": 0}
    if path is None:
        raise ValueError("Transfer requires --source-checkpoint from source pretraining")
    source, metadata = read_weights(path)
    prefixes = ("vae.",) if variant == "crossgen-w" else (
        "vae.", "graph_learner.", "st_block_1.", "st_block_2.", "output_layer.")
    state = model.state_dict()
    expected = sorted(k for k in state if k.startswith(prefixes) and ".residual_" not in k)
    if not expected or not any(k.startswith("vae.") for k in expected):
        raise ValueError("Target model has no window generator parameters")
    for key in expected:
        if key not in source or source[key].shape != state[key].shape:
            raise ValueError(f"Missing or incompatible source tensor: {key}")
        state[key] = source[key].to(state[key]).clone()
    model.load_state_dict(state, strict=True)
    anchors = {k: source[k].detach().clone() for k in expected}
    return anchors, {"loaded_keys": expected, "tensor_count": len(expected),
                     "parameter_elements": sum(source[k].numel() for k in expected),
                     "source_metadata": metadata,
                     "residual_initialization": "target initialized; excluded from loading and anchors"}

