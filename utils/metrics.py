"""Streaming evaluation metrics and aggregation across completed training runs."""
from collections import defaultdict
from pathlib import Path
import json
import math
import statistics
import numpy as np
import torch
from utils.common import atomic_json


class MetricSums:
    """Cumulative first-horizon metrics; MAPE is a fraction, not a percentage."""
    def __init__(self, groups, horizons=(3, 6, 12)):
        self.groups = groups
        self.sums = {g: {h: np.zeros(5, dtype=np.float64) for h in horizons} for g in groups}

    def update(self, truth, prediction):
        if not torch.isfinite(truth).all() or not torch.isfinite(prediction).all():
            raise FloatingPointError("Nonfinite evaluation input")
        for group, indices in self.groups.items():
            for horizon, total in self.sums[group].items():
                y = truth[:, indices, :horizon].detach().cpu()
                error = (y - prediction[:, indices, :horizon].detach().cpu()).abs()
                mask = y >= 1  # Only MAPE masks targets. MAE and RMSE include zeros.
                total += [error.sum(dtype=torch.float64).item(),
                          error.square().sum(dtype=torch.float64).item(), error.numel(),
                          (error[mask] / y[mask]).sum(dtype=torch.float64).item(), mask.sum().item()]

    def result(self):
        return {g: {str(h): {"mae": ae / n if n else None,
                             "rmse": math.sqrt(se / n) if n else None,
                             "mape": ape / m if m else None,
                             "elements": int(n), "mape_elements": int(m)}
                    for h, (ae, se, n, ape, m) in horizons.items()}
                for g, horizons in self.sums.items()}


@torch.no_grad()
def evaluate(model, loader, scaler, groups, device):
    model.eval()
    metrics = MetricSums(groups)
    mean, std = scaler.flatten().to(device)
    for windows in loader:
        windows = windows.to(device)
        prediction, _, _, _ = model(windows[..., :12], windows[..., -12:])
        metrics.update(windows[..., 0, -12:] * std + mean, prediction * std + mean)
    result = metrics.result()
    if not result["all"]["12"]["elements"]:
        raise ValueError("Evaluation loader is empty")
    return result


def summarize(paths, output):
    groups = defaultdict(list)
    seen = set()
    for path in paths:
        result = json.loads(Path(path).read_text())
        if result.get("schema") != "crossgen.run.v1" or result.get("status") != "complete" or result.get("stage") != "adapt":
            raise ValueError(f"Not a completed adaptation run: {path}")
        key = (result["dataset"], result["variant"], result["recipe"], result["coverage"],
               result["nodes_sha256"], result["source_sha256"],
               result["experiment_sha256"])
        unique = (*key, result["seed"])
        if unique in seen:
            raise ValueError(f"Duplicate seed in the same experiment: {path}")
        seen.add(unique)
        groups[key].append(result)
    if not groups:
        raise ValueError("No result files supplied")
    rows = []
    for key, runs in groups.items():
        for node_group in ("all", "observed", "unobserved"):
            values = [r["metrics"][node_group]["12"]["mae"] for r in runs]
            if all(value is None for value in values):
                mean = deviation = None
            elif any(value is None for value in values):
                raise ValueError("Inconsistent empty node groups")
            else:
                mean = statistics.mean(values)
                deviation = statistics.stdev(values) if len(values) > 1 else None
            rows.append({"dataset": key[0], "variant": key[1], "recipe": key[2],
                         "coverage": key[3], "nodes_sha256": key[4],
                         "source_sha256": key[5], "node_group": node_group,
                         "experiment_sha256": key[6], "source_dataset": runs[0].get("source_dataset"),
                         "runs": len(runs), "seeds": sorted(r["seed"] for r in runs),
                         "mae_mean": mean, "mae_sample_std": deviation})
    if Path(output).exists():
        raise FileExistsError(output)
    atomic_json(output, {"schema": "crossgen.summary.v1", "rows": rows})
    return rows
