from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from utils.config import load_config, merge
from utils.checkpoints import initialize_source
from models.residual import build_provenance, sparse_relation
from utils.train import build_model, run_training, make_optimizer, train_epoch
from utils.data import prepare_data, generate_split
from utils.common import seed_all
from utils.metrics import summarize


@pytest.fixture
def cfg():
    root = Path(__file__).resolve().parents[2]
    return merge(load_config(root / "configs/defaults.yaml"), {
        "dataset": "synthetic", "variant": "nt", "recipe": "joint", "coverage": 0.5,
        "window_anchor": 0.0, "backbone_anchor": 0.0, "hidden_channels": 8,
        "latent_dim": 8, "vae_hidden_dim": 8, "vae_layers": 1,
        "vae_dropout": 0.0, "dropout": 0.0, "batch_size": 16, "eval_batch_size": 16})


def test_strict_source_loading_excludes_target_residuals(cfg, tmp_path):
    seed_all(1)
    source = build_model(merge(cfg, {"recipe": "window"}), 10)
    torch.save(source.state_dict(), tmp_path / "source.pt")
    target = build_model(cfg, 20)
    before = deepcopy(target.state_dict())
    anchors, report = initialize_source(target, tmp_path / "source.pt", "crossgen")
    assert anchors and any(k.startswith("graph_learner.") for k in anchors)
    assert all(".residual_" not in key for key in anchors)
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, source.state_dict()[key] if key in anchors else before[key], rtol=0, atol=0)
    broken = source.state_dict()
    del broken["graph_learner.fc.weight"]
    torch.save(broken, tmp_path / "broken.pt")
    with pytest.raises(ValueError, match="graph_learner.fc.weight"):
        initialize_source(target, tmp_path / "broken.pt", "crossgen")


def test_window_only_loading_leaves_backbone_random(cfg, tmp_path):
    seed_all(1)
    source = build_model(merge(cfg, {"recipe": "window"}), 10)
    torch.save(source.state_dict(), tmp_path / "source.pt")
    target = build_model(merge(cfg, {"recipe": "window"}), 20)
    before = deepcopy(target.state_dict())
    anchors, _ = initialize_source(target, tmp_path / "source.pt", "crossgen-w")
    assert all(k.startswith("vae.") for k in anchors)
    torch.testing.assert_close(target.graph_learner.fc.weight, before["graph_learner.fc.weight"])


def test_augmentation_only_in_training_and_graphs_do_not_cross_batches(cfg):
    seed_all(4)
    model = build_model(cfg, 10)
    history, future = torch.randn(2, 5, 1, 12), torch.randn(2, 5, 1, 12)
    model.train()
    prediction, virtual_future, _, loss = model(history, future)
    assert prediction.shape == (2, 10, 12)
    assert virtual_future.shape == (2, 10, 1, 12)
    assert loss.isfinite()
    model.eval()
    prediction, same_future, _, loss = model(torch.randn(1, 17, 1, 12), torch.randn(1, 17, 1, 12))
    assert prediction.shape == (1, 17, 12) and same_future.shape == (1, 17, 1, 12)
    assert loss.item() == 0
    assert model.st_block_1.residual_scale.item() == 0


def test_alternating_steps_and_source_freeze(cfg):
    seed_all(4)
    cfg = merge(cfg, {"window_anchor": 0.001, "backbone_anchor": 1e-5})
    model = build_model(cfg, 10)
    optimizer, _ = make_optimizer(model, cfg)
    anchors = {k: v.detach().clone() for k, v in model.named_parameters() if ".residual_" not in k}
    before = deepcopy(model.state_dict())
    batch = torch.randn(2, 5, 1, 24)
    scaler = torch.tensor([10., 3.]).reshape(2, 1, 1, 1)
    train_epoch(model, [batch], scaler, optimizer, anchors, cfg, 0, "cpu")
    assert not torch.equal(model.vae.encoder.oneshot_fc_mu.weight, before["vae.encoder.oneshot_fc_mu.weight"])
    torch.testing.assert_close(model.graph_learner.fc.weight, before["graph_learner.fc.weight"], rtol=0, atol=0)
    vae_after = model.vae.encoder.oneshot_fc_mu.weight.clone()
    train_epoch(model, [batch], scaler, optimizer, anchors, cfg, 1, "cpu")
    torch.testing.assert_close(model.vae.encoder.oneshot_fc_mu.weight, vae_after, rtol=0, atol=0)
    torch.testing.assert_close(model.graph_learner.fc.weight, before["graph_learner.fc.weight"], rtol=0, atol=0)
    assert not torch.equal(model.output_layer.weight, before["output_layer.weight"])
    train_epoch(model, [batch], scaler, optimizer, anchors, cfg, 11, "cpu")
    assert not torch.equal(model.graph_learner.fc.weight, before["graph_learner.fc.weight"])


def test_sparse_residual_has_separate_neighbor_budgets(cfg):
    seed_all(8)
    model = build_model(cfg, 10)
    parents = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]])
    provenance = build_provenance(5, parents, 0.5)
    relation = sparse_relation(torch.randn(2, 10, 1, 12), model.graph_learner.fc, provenance)
    torch.testing.assert_close(relation.sum(-1), torch.ones(2, 10))
    assert (relation[..., 5:].sum(-1) <= 1 / 3 + 1e-6).all()
    assert ((relation[..., :5] > 0).sum(-1) <= 4).all()
    assert ((relation[..., 5:] > 0).sum(-1) <= 4).all()


def test_disabled_anchor_does_not_decay_inactive_parameters(cfg):
    seed_all(4)
    cfg = merge(cfg, {"recipe": "baseline", "variant": "stfit"})
    model = build_model(cfg, 10)
    optimizer, _ = make_optimizer(model, cfg)
    anchors = {k: v.detach().clone() + 1 for k, v in model.named_parameters()}
    before = model.vae.encoder.lstm.weight_ih_l0.detach().clone()
    train_epoch(model, [torch.randn(2, 5, 1, 24)], torch.tensor([10., 3.]),
                optimizer, anchors, cfg, 0, "cpu")
    torch.testing.assert_close(model.vae.encoder.lstm.weight_ih_l0, before, rtol=0, atol=0)


def test_resume_matches_uninterrupted_rng_and_parameters(cfg, tmp_path):
    raw = np.random.default_rng(1).normal(20, 2, (144, 10, 1)).astype("float32")
    np.save(tmp_path / "raw.npy", raw)
    prepare_data(tmp_path / "raw.npy", tmp_path / "data", "synthetic")
    nodes = generate_split(10, 0.5, 7, tmp_path / "split.json")
    full = run_training(merge(cfg, {"epochs": 4}), tmp_path / "data", tmp_path / "full", tmp_path / "split.json")
    legacy_cfg = merge(cfg, {"epochs": 2, "node_seed": 123})
    run_training(legacy_cfg, tmp_path / "data", tmp_path / "resumed", tmp_path / "split.json")
    assert legacy_cfg["node_seed"] == 123
    resumed = run_training(merge(cfg, {"epochs": 4}), tmp_path / "data", tmp_path / "resumed", tmp_path / "split.json", resume=True)
    assert full["metrics"] == resumed["metrics"]
    a = torch.load(tmp_path / "full/best.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed/best.pt", weights_only=True)
    recorded = json.loads((tmp_path / "resumed/config.json").read_text())
    assert a["nodes"] == b["nodes"] == recorded["nodes"] == nodes
    assert all("node_seed" not in value for value in (
        full, resumed, a["metadata"], b["metadata"], a["config"], b["config"],
        recorded["config"], recorded["identity"]["config"]))
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="changed"):
        run_training(merge(cfg, {"epochs": 6, "seed": 10}), tmp_path / "data", tmp_path / "resumed", tmp_path / "split.json", resume=True)
    with pytest.raises(ValueError, match="Duplicate seed"):
        summarize([tmp_path / "full/result.json", tmp_path / "resumed/result.json"], tmp_path / "summary.json")


@pytest.mark.parametrize("variant,recipe,window_anchor,backbone_anchor", [
    ("stfit", "baseline", 0.0, 0.0),
    ("nt", "window", 0.0, 0.0),
    ("crossgen-w", "window", 0.001, 0.0),
    ("crossgen", "joint", 0.001, 1e-5),
])
def test_cli_selects_paper_variant_without_losing_dataset_settings(
        monkeypatch, variant, recipe, window_anchor, backbone_anchor):
    import main as cli
    import utils.train as training
    captured = {}

    def capture(config, *args):
        captured.update(config)
        return {"status": "checked"}

    monkeypatch.setattr(training, "run_training", capture)
    root = Path(__file__).resolve().parents[2]
    cli.main(["train", "--config", str(root / "configs/pems04.yaml"),
              "--variant", variant, "--coverage", "0.25", "--seed", "10",
              "--data", "unused", "--output", "unused"])
    assert captured["dataset"] == "PEMS04"
    assert captured["expected_shape"] == [16992, 307, 1]
    assert (captured["variant"], captured["recipe"]) == (variant, recipe)
    assert (captured["window_anchor"], captured["backbone_anchor"]) == (window_anchor, backbone_anchor)
    assert captured["coverage"] == 0.25 and captured["seed"] == 10
    assert captured["epochs"] == 100


@pytest.mark.parametrize("extra,epochs", [([], 50), (["--epochs", "2"], 2)])
def test_cli_pretraining_epoch_default_and_override(monkeypatch, extra, epochs):
    import main as cli
    import utils.train as training
    captured = {}

    def capture(config, *args):
        captured.update(config)
        assert args[-2] == "pretrain"
        return {"status": "checked"}

    monkeypatch.setattr(training, "run_training", capture)
    root = Path(__file__).resolve().parents[2]
    cli.main(["pretrain", "--config", str(root / "configs/pems04.yaml"),
              "--data", "unused", "--output", "unused", *extra])
    assert captured["epochs"] == epochs



@pytest.mark.parametrize("field,value", [
    ("gamma", float("nan")), ("gamma", float("inf")), ("gamma", 0),
    ("gamma", -0.5), ("gamma", "0.5"), ("gamma", True),
    ("dropout", float("nan")), ("dropout", float("inf")),
    ("dropout", -0.1), ("dropout", 1.1), ("dropout", "0.2"),
    ("vae_dropout", float("nan")), ("vae_dropout", -0.1), ("vae_dropout", 1.1),
    ("milestones", None), ("milestones", "1,30"),
    ("milestones", [1.5]), ("milestones", [-1]), ("milestones", [True]),
    ("coverage", float("nan")), ("coverage", "0.1"),
    ("mix_lambda", float("inf")), ("mix_lambda", "0.5"),
    ("lr", "0.002"), ("weight_decay", float("nan")),
])
def test_invalid_hyperparameters_fail_before_loading_data(cfg, tmp_path, field, value):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match=field):
        run_training(merge(cfg, {field: value}), tmp_path / "missing-data", output)
    assert not output.exists()


@pytest.mark.parametrize("updates", [
    {"dropout": 0, "vae_dropout": 1, "milestones": []},
    {"dropout": 1, "vae_dropout": 0, "milestones": [0, 1, 1]},
    {"gamma": 1.5},
])
def test_valid_scheduler_and_dropout_boundaries(cfg, updates):
    from utils.config import validate_config
    validated = validate_config(merge(cfg, updates))
    model = build_model(validated, 10)
    make_optimizer(model, validated)
