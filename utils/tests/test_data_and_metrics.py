import json
import numpy as np
import pytest
import torch
from utils.data import prepare_data, load_prepared, generate_split, historical_ranges, fit_scaler, load_nodes
from utils.metrics import MetricSums, summarize


def test_historical_boundaries_explicitly_retain_label_overlap():
    starts = historical_ranges(1000)
    assert (starts["train"].start, starts["train"].stop) == (0, 576)
    assert (starts["val"].start, starts["val"].stop) == (576, 776)
    assert (starts["test"].start, starts["test"].stop) == (776, 976)
    last_train_labels = set(range(starts["train"][-1] + 12, starts["train"][-1] + 24))
    first_val_labels = set(range(starts["val"][0] + 12, starts["val"][0] + 24))
    assert len(last_train_labels & first_val_labels) == 11


def test_scaler_matches_materialized_train_windows_and_ignores_other_values():
    flow = np.random.default_rng(5).normal(size=(144, 5, 1)).astype("float32")
    nodes = [0, 2]
    expected = np.stack([flow[s:s + 24, nodes] for s in historical_ranges(144)["train"]])
    scaler = fit_scaler(flow, nodes)
    np.testing.assert_allclose(scaler.flatten().numpy(), [expected.mean(dtype=np.float64), expected.std(dtype=np.float64)], rtol=1e-6)
    other = flow.copy()
    other[:, [1, 3, 4]] = 1e6
    other[100:] = -1e6
    torch.testing.assert_close(fit_scaler(other, nodes), scaler, rtol=0, atol=0)


def test_preparation_preserves_order_and_zeros_and_detects_tampering(tmp_path):
    raw = np.arange(144 * 3 * 2, dtype="float32").reshape(144, 3, 2)
    np.savez(tmp_path / "raw.npz", data=raw)
    prepare_data(tmp_path / "raw.npz", tmp_path / "prepared", "test", channel=0)
    flow, manifest = load_prepared(tmp_path / "prepared", "test")
    np.testing.assert_array_equal(flow, raw[..., :1])
    assert flow[0, 0, 0] == 0
    with (tmp_path / "prepared/flow.npy").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="hash"):
        load_prepared(tmp_path / "prepared")


def test_generated_split_round_trips_with_minimal_format_across_model_seeds(tmp_path):
    split = generate_split(20, 0.25, 7, tmp_path / "split.json")
    loaded = load_nodes(tmp_path / "split.json", 20, 0.25)
    assert len(loaded["train_nodes"]) == 5
    assert loaded["val_nodes"] == loaded["train_nodes"]
    assert set(split) == {"train_nodes", "val_nodes", "test_nodes"}
    assert loaded == split == json.loads((tmp_path / "split.json").read_text())
    torch.manual_seed(42)
    np.random.seed(42)
    repeated = generate_split(20, 0.25, 7, tmp_path / "repeated.json")
    assert repeated == split
    payload = json.loads((tmp_path / "split.json").read_text())
    payload["train_nodes"][0] = payload["train_nodes"][1]
    (tmp_path / "split.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="duplicate"):
        load_nodes(tmp_path / "split.json", 20, 0.25)


def test_metrics_include_zeros_and_average_first_steps_with_correct_groups():
    y = torch.zeros(1, 2, 12)
    y[:, 1] = 2
    prediction = torch.zeros_like(y)
    prediction[:, 0] = torch.arange(1, 13)
    metrics = MetricSums({"all": [0, 1], "observed": [0], "unobserved": [1], "empty": []})
    metrics.update(y, prediction)
    result = metrics.result()
    assert result["all"]["12"]["mae"] == 4.25
    assert result["observed"]["3"]["mae"] == 2.0
    assert result["all"]["12"]["elements"] == 24
    assert result["all"]["12"]["mape_elements"] == 12
    assert result["all"]["12"]["mape"] == 1.0
    assert result["empty"]["12"]["mae"] is None


def test_summary_groups_by_actual_nodes_and_ignores_legacy_node_seed(tmp_path):
    base = {"schema": "crossgen.run.v1", "status": "complete", "stage": "adapt",
            "dataset": "synthetic", "variant": "nt", "recipe": "window", "coverage": 0.5,
            "seed": 0, "nodes_sha256": "split-a", "source_sha256": None,
            "experiment_sha256": "experiment-a",
            "metrics": {group: {"12": {"mae": 2.0}}
                        for group in ("all", "observed", "unobserved")}}
    paths = []
    for index, extra in enumerate(({"node_seed": 7}, {"seed": 10, "node_seed": 123},
                                    {"nodes_sha256": "split-b"})):
        path = tmp_path / f"run-{index}.json"
        path.write_text(json.dumps({**base, **extra}))
        paths.append(path)
    rows = summarize(paths, tmp_path / "summary.json")
    all_rows = {row["nodes_sha256"]: row for row in rows if row["node_group"] == "all"}
    assert all_rows["split-a"]["seeds"] == [0, 10]
    assert all_rows["split-a"]["runs"] == 2
    assert all_rows["split-a"]["mae_mean"] == 2.0
    assert all_rows["split-a"]["mae_sample_std"] == 0.0
    assert all_rows["split-b"]["seeds"] == [0]
    assert all("node_seed" not in row for row in rows)
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(json.dumps({**base, "node_seed": 999}))
    with pytest.raises(ValueError, match="Duplicate seed"):
        summarize([paths[0], duplicate], tmp_path / "duplicate-summary.json")

