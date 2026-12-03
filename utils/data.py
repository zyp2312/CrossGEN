"""Data preparation, fixed node splits, normalization and lazy forecast windows."""
from pathlib import Path
import json
import math
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from utils.common import atomic_json, sha256


def prepare_data(input_path, output_dir, dataset, channel=0, key="data", sampling_minutes=5):
    input_path, output_dir = Path(input_path), Path(output_dir)
    if not dataset or Path(dataset).name != dataset:
        raise ValueError("dataset must be a simple name")
    if not math.isfinite(sampling_minutes) or sampling_minutes <= 0:
        raise ValueError("sampling_minutes must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Prepared output is not empty: {output_dir}")
    if input_path.suffix == ".npz":
        with np.load(input_path, allow_pickle=False) as archive:
            if key not in archive:
                raise ValueError(f"NPZ does not contain key {key!r}")
            values = archive[key]
    elif input_path.suffix == ".npy":
        values = np.load(input_path, mmap_mode="r", allow_pickle=False)
    else:
        raise ValueError("Input must be .npy or .npz")
    if values.ndim == 2:
        values = values[..., None]
    if values.ndim != 3 or not 0 <= channel < values.shape[2] or min(values.shape) < 1:
        raise ValueError("Expected nonempty [T,N,C] values and a valid channel")
    if values.shape[0] < 125:
        raise ValueError("At least 125 time steps are needed for historical train/val/test windows")
    output_dir.mkdir(parents=True, exist_ok=True)
    shape = (*values.shape[:2], 1)
    temporary = output_dir / "flow.npy.tmp"
    try:
        flow = np.lib.format.open_memmap(temporary, mode="w+", dtype="float32", shape=shape)
        for start in range(0, len(values), 2048):
            chunk = np.asarray(values[start:start + 2048, :, channel:channel + 1], dtype=np.float32)
            if not np.isfinite(chunk).all():
                raise ValueError("Data contains nonfinite values; define preprocessing explicitly")
            flow[start:start + len(chunk)] = chunk
        flow.flush()
        del flow
        temporary.replace(output_dir / "flow.npy")
        manifest = {"schema": "crossgen.prepared.v1", "dataset": dataset, "shape": list(shape),
                    "dtype": "float32", "selected_channel": channel,
                    "sampling_minutes": sampling_minutes, "raw_sha256": sha256(input_path),
                    "flow_sha256": sha256(output_dir / "flow.npy"),
                    "transforms": "channel selection and float32 conversion; preserve order and zero values"}
        atomic_json(output_dir / "manifest.json", manifest)
        return manifest
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def load_prepared(directory, expected_dataset=None):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest.get("schema") != "crossgen.prepared.v1":
        raise ValueError("Use python main.py prepare to create a public prepared-data directory")
    if expected_dataset is not None and manifest["dataset"] != expected_dataset:
        raise ValueError("Prepared dataset does not match the experiment configuration")
    if sha256(directory / "flow.npy") != manifest["flow_sha256"]:
        raise ValueError("Prepared data hash differs from its manifest")
    flow = np.load(directory / "flow.npy", mmap_mode="r", allow_pickle=False)
    if list(flow.shape) != manifest["shape"] or flow.dtype != np.float32 or flow.shape[-1] != 1:
        raise ValueError("Prepared data shape or dtype differs from its manifest")
    return flow, manifest


def generate_split(num_nodes, coverage, node_seed, output):
    """Sample a new split in the same three-list format as data/splits/*.json."""
    if num_nodes < 1 or not math.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError("Require num_nodes>=1 and coverage in (0,1]")
    count = int(coverage * num_nodes)
    if count < 1:
        raise ValueError("Coverage selects no training nodes")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    train = sorted(np.random.default_rng(node_seed).choice(num_nodes, count, replace=False).tolist())
    payload = {"train_nodes": train, "val_nodes": train, "test_nodes": list(range(num_nodes))}
    atomic_json(output, payload)
    return payload


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def historical_ranges(length):
    a, b = (int(0.6 * length), int(0.8 * length))
    result = {'train': range(0, a - 24), 'val': range(a - 24, b - 24), 'test': range(b - 24, length - 24)}
    if any((len(r) == 0 for r in result.values())):
        raise ValueError('Sequence too short for the historical 24-step windows')
    return result

def fit_scaler(flow, train_nodes, chunk_size=2048):
    """Fit only training nodes/windows, counting overlapping samples repeatedly.

    Float64 reductions avoid materializing repeated windows; the final scaler
    is float32. This can round differently from materialized float32 reductions.
    """
    starts = historical_ranges(len(flow))['train']
    n = len(starts)
    t = np.arange(n + 23, dtype=np.int64)
    weights = np.minimum(t, n - 1) - np.maximum(0, t - 23) + 1
    count = int(weights.sum()) * len(train_nodes)
    total = 0.0
    for offset in range(0, len(weights), chunk_size):
        w = weights[offset:offset + chunk_size]
        x = np.asarray(flow[offset:offset + len(w), train_nodes, 0], dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite value in training scaler inputs')
        total += float(np.sum(x.astype(np.float64) * w[:, None], dtype=np.float64))
    mean = total / count
    variance = 0.0
    for offset in range(0, len(weights), chunk_size):
        w = weights[offset:offset + chunk_size]
        x = np.asarray(flow[offset:offset + len(w), train_nodes, 0], dtype=np.float64)
        variance += float(np.sum((x - mean) ** 2 * w[:, None], dtype=np.float64))
    std = math.sqrt(variance / count)
    if not math.isfinite(std) or std <= 0:
        raise ValueError('Historical normalization requires a positive finite train std')
    return torch.tensor([mean, std], dtype=torch.float32).reshape(2, 1, 1, 1)

class LazyWindows(Dataset):
    """Return normalized [nodes,channels,24] windows (12 history + 12 future)."""

    def __init__(self, flow, nodes, starts, scaler):
        self.flow, self.nodes, self.starts = (flow, np.asarray(nodes, dtype=np.int64), starts)
        self.mean = np.float32(scaler[0].item())
        self.std = np.float32(scaler[1].item())

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        x = np.array(self.flow[start:start + 24, self.nodes, :], dtype=np.float32, copy=True)
        x = ((x - self.mean) / self.std).transpose(1, 2, 0).copy()
        return torch.from_numpy(x)

def load_nodes(path, node_count, ratio):
    payload = json_read(path)
    nodes = {}
    for name in ('train_nodes', 'val_nodes', 'test_nodes'):
        values = payload[name]
        if not values or any((type(v) is not int for v in values)):
            raise ValueError(f'{name} must contain integer positional IDs')
        if len(set(values)) != len(values) or min(values) < 0 or max(values) >= node_count:
            raise ValueError(f'Invalid/duplicate {name}')
        nodes[name] = values
    if len(nodes['train_nodes']) != int(ratio * node_count):
        raise ValueError('Fixed train split size differs from historical floor(ratio*N)')
    if nodes['val_nodes'] != nodes['train_nodes']:
        raise ValueError('val_node_ratio=0 requires the same ordered train/val node IDs')
    if set(nodes['test_nodes']) != set(range(node_count)):
        raise ValueError('Test nodes must include every node exactly once')
    return nodes

def make_loader(flow, nodes, starts, scaler, batch_size, shuffle=False):
    return DataLoader(LazyWindows(flow, nodes, starts, scaler), batch_size=batch_size, shuffle=shuffle, num_workers=0, drop_last=False)
