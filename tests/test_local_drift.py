import copy
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from semantic_drift.codebook import _tensor_sha256
from semantic_drift.drift_data import (
    endpoint_indices,
    file_hash,
    load_drift_config,
    split_probe_anchor,
    write_json,
)
from semantic_drift.local_drift import (
    CachedHead,
    evaluate_pair,
    level_for_round,
    linear_cka,
    local_window,
    state_hash,
    update_local,
    update_prototypes,
)

ROOT = Path(__file__).resolve().parents[1]


def test_holdout_partitions_are_disjoint_and_cover_original_validation():
    labels = torch.arange(10).repeat_interleave(20)
    partitions = split_probe_anchor(labels, 3, 2, 7)
    assert {k: len(v) for k, v in partitions.items()} == {
        "validation": 150,
        "probe": 30,
        "anchor": 20,
    }
    assert len(set(sum(partitions.values(), []))) == len(labels)
    assert partitions == split_probe_anchor(labels, 3, 2, 7)


def test_local_ownership_and_windows_use_only_owned_balanced_training_ids():
    labels = torch.arange(10).repeat_interleave(30)
    owners = endpoint_indices(labels, 42)
    assert not set(owners["tx"]) & set(owners["rx"])
    assert len(set(owners["tx"] + owners["rx"])) == 300
    window = local_window(labels, owners["tx"], 5, 42, 1)
    assert len(window.unique()) == len(window) == 50
    assert set(window.tolist()) <= set(owners["tx"])
    assert torch.equal(torch.bincount(labels[window]), torch.full((10,), 5))
    assert torch.equal(window, local_window(labels, owners["tx"], 5, 42, 1))
    assert not torch.equal(window, local_window(labels, owners["tx"], 5, 42, 2))


def test_blur_schedule_is_predeclared_and_stepwise():
    levels = [0, 0.5, 1, 1.5, 2]
    assert [level_for_round(r, 20, levels) for r in range(1, 21)] == sum(
        [[i] * 4 for i in range(5)], []
    )
    with pytest.raises(ValueError):
        level_for_round(0, 20, levels)


def test_prototype_ema_uses_local_means_then_renormalizes_without_mutating_input():
    book = torch.eye(3)
    original = book.clone()
    embeddings = torch.tensor([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    updated = update_prototypes(book, embeddings, torch.arange(3), 0.2)
    expected = F.normalize(0.8 * original + 0.2 * F.normalize(embeddings, dim=1), dim=1)
    torch.testing.assert_close(updated, expected)
    assert torch.equal(book, original)
    with pytest.raises(ValueError, match="Every class"):
        update_prototypes(book, embeddings[:2], torch.arange(2), 0.2)


def test_local_learning_changes_only_active_head_and_is_reproducible():
    torch.manual_seed(4)
    original = CachedHead(6, 4, 3)
    cfg = {
        "local_epochs": 1,
        "batch_size": 6,
        "label_smoothing": 0.1,
        "prototype_update_weight": 0.2,
    }
    features, labels = torch.rand(18, 6), torch.arange(3).repeat(6)
    book = F.normalize(torch.rand(3, 4), dim=1)
    frozen = copy.deepcopy(original)
    initial = state_hash(original)
    results = []
    for _ in range(2):
        active = copy.deepcopy(original)
        opt = torch.optim.AdamW(active.parameters(), lr=0.01)
        new_book, loss = update_local(active, book, opt, features, labels, cfg, 42, 1)
        results.append((state_hash(active), new_book, loss))
    assert results[0][0] != initial
    assert results[0][0] == results[1][0]
    torch.testing.assert_close(results[0][1], results[1][1])
    assert state_hash(frozen) == initial


def test_clean_delivery_can_fail_from_codebook_mismatch_without_noise():
    head = CachedHead(3, 3, 3)
    with torch.no_grad():
        head.projection[0].weight.copy_(torch.eye(3))
        head.projection[0].bias.zero_()
    features, labels = torch.eye(3), torch.arange(3)
    aligned = evaluate_pair(head, head, torch.eye(3), torch.eye(3), features, labels)
    mismatched = evaluate_pair(head, head, torch.eye(3), torch.eye(3).roll(1, 0), features, labels)
    assert aligned["receiver_accuracy"] == 1
    assert mismatched["transmitter_accuracy"] == 1
    assert mismatched["receiver_accuracy"] == 0
    assert mismatched["tx_rx_agreement"] == 0
    assert mismatched["mismatch_added_errors"] == 3


def test_cka_matches_identity_and_handles_constant_features():
    x = torch.randn(20, 5)
    assert linear_cka(x, x) == pytest.approx(1)
    assert linear_cka(x, 3 * x + 7) == pytest.approx(1)
    assert linear_cka(torch.ones(20, 5), x) is None


def test_staged_pipeline_freezes_validation_before_test_and_preserves_endpoint(
    tmp_path, monkeypatch
):
    from semantic_drift import local_drift_cli as cli

    cfg = load_drift_config(ROOT / "configs/drift/cifar10_blur.yaml")
    cfg.update(
        rounds=2,
        seeds=[7],
        blur_sigmas=[0, 1],
        batch_size=6,
        samples_per_class_per_round=2,
        local_pool_per_class=8,
        probe_per_class=2,
        anchor_per_class=1,
        conditions=["no_update", "tx_only_clean", "tx_only_blur", "rx_only_blur"],
        cache_dir=str(tmp_path / "cache"),
        output_dir=str(tmp_path / "output"),
        checkpoint=str(tmp_path / "model.pt"),
        codebook_dir=str(tmp_path / "books"),
    )
    torch.manual_seed(17)
    head = CachedHead(6, 4, 3)
    with torch.no_grad():
        head.projection[0].bias.fill_(1.0)
    torch.save({"model_state": head.state_dict(), "epoch": 9}, cfg["checkpoint"])
    Path(cfg["codebook_dir"]).mkdir()
    book = F.normalize(torch.rand(3, 4), dim=1)
    for name in ["transmitter", "receiver"]:
        torch.save({"codebook": book}, Path(cfg["codebook_dir"]) / f"{name}_codebook.pt")
    labels = torch.arange(3).repeat_interleave(8)
    identity = {
        "partitions": {
            "local_training_original_indices": list(range(24)),
            "evaluation_positions": {
                "validation": list(range(6)),
                "probe": list(range(6, 12)),
                "anchor": list(range(12, 15)),
            },
        }
    }
    cache_dir = Path(cfg["cache_dir"])
    write_json(cache_dir / "identity.json", identity)
    for name, n, y in [
        ("local_blur_0", 24, labels),
        ("local_blur_1", 24, labels),
        ("validation", 15, torch.arange(3).repeat(5)),
        ("test", 12, torch.arange(3).repeat(4)),
    ]:
        x = torch.rand(n, 6)
        torch.save(
            {
                "features": x,
                "labels": y,
                "features_sha256": _tensor_sha256(x),
                "labels_sha256": _tensor_sha256(y),
                "identity_sha256": file_hash(cache_dir / "identity.json"),
            },
            cache_dir / f"{name}.pt",
        )
    with pytest.raises(ValueError, match="validation stage"):
        cli.run_test(cfg, "cpu")
    calls = []
    real_load = cli.load_features

    def monitored_load(c, name):
        calls.append(name)
        return real_load(c, name)

    monkeypatch.setattr(cli, "load_features", monitored_load)
    cli.run_validation(cfg)
    assert "test" not in calls
    guard = Path(cfg["output_dir"]) / "validation_complete.json"

    def checked_prepare(*args, **kwargs):
        assert guard.exists()
        assert kwargs["include_test"]

    monkeypatch.setattr(cli, "prepare_features", checked_prepare)
    cli.run_test(cfg, "cpu")
    output = json.loads((Path(cfg["output_dir"]) / "summary.json").read_text())
    assert len(output["results"]) == 4 * 3 * 3
    control = [
        r for r in output["results"] if r["condition"] == "no_update" and r["split"] == "test"
    ]
    assert len({r["receiver_accuracy"] for r in control}) == 1
    assert all(r["prototype_cosine_distance"] == 0 for r in control)
    assert all(
        r["realignment_events"] == 0 and r["channel_noise_std"] == 0 for r in output["results"]
    )
    checks = output["validation_lock"]["trials"]
    assert all(r["frozen_endpoint_unchanged_all_rounds"] for r in checks)
