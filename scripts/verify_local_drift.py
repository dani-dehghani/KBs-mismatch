"""Audit the saved local-drift run, including every test-round prediction."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from semantic_drift.channel_cli import _load_codebook
from semantic_drift.codebook import _tensor_sha256
from semantic_drift.drift_data import file_hash, load_features, write_json
from semantic_drift.local_drift import load_head, state_hash

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/drift_no_realignment_blur_v1"


@torch.inference_mode()
def verify(directory=DATA):
    evidence = json.loads((directory / "summary.json").read_text())
    cfg = evidence["protocol"]["config"]
    rows = evidence["results"]
    n_rounds = cfg["rounds"] + 1
    n_trials = len(cfg["seeds"]) * len(cfg["conditions"])
    keys = {(r["seed"], r["condition"], r["round"], r["split"]): r for r in rows}
    assert len(keys) == len(rows) == n_trials * n_rounds * 3
    assert evidence["test_coverage"]["samples"] == 10000
    assert evidence["test_coverage"]["class_counts"] == [1000] * 10
    protocol = evidence["protocol"]
    partitions = protocol["cache_identity"]["partitions"]
    assert file_hash(cfg["checkpoint"]) == protocol["cache_identity"]["checkpoint_sha256"]
    assert not set(partitions["local_training_original_indices"]) & set(
        partitions["validation_original_indices"]
    )
    splits = partitions["evaluation_positions"]
    assert len(set().union(*map(set, splits.values()))) == 5000
    assert sum(map(len, splits.values())) == 5000
    counts = {"validation": len(splits["validation"]), "probe": len(splits["probe"]), "test": 10000}
    for row in rows:
        assert row["samples"] == counts[row["split"]]
        assert row["receiver_accuracy"] == row["receiver_correct"] / row["samples"]
        assert row["transmitter_accuracy"] == row["transmitter_correct"] / row["samples"]
        assert row["transmitter_correct"] - row["receiver_correct"] == (
            row["mismatch_added_errors"] - row["mismatch_rescued_errors"]
        )
        assert row["channel_noise_std"] == row["channel_erasure_probability"] == 0
        assert row["realignment_events"] == 0
        assert row["probe_zero_tx_embeddings"] == row["probe_zero_rx_embeddings"] == 0
        if row["round"] == 0 or row["condition"] == "no_update":
            assert row["prototype_cosine_distance"] == row["prototype_euclidean_distance"] == 0
            assert row["tx_rx_agreement"] == 1
            if row["split"] == "test":
                assert row["receiver_correct"] == 8536
    initial = load_head(cfg["checkpoint"])
    initial_hash = state_hash(initial)
    initial_book = _load_codebook(Path(cfg["codebook_dir"]) / "transmitter_codebook.pt")
    assert _tensor_sha256(initial_book) == protocol["initial_codebook_sha256"]
    assert torch.equal(
        initial_book, _load_codebook(Path(cfg["codebook_dir"]) / "receiver_codebook.pt")
    )
    test = load_features(cfg, "test")
    local_labels = load_features(cfg, "local_blur_0")["labels"]
    assert all(r["frozen_head_sha256"] == initial_hash for r in rows)
    lock = json.loads((directory / "validation_complete.json").read_text())
    assert lock == evidence["validation_lock"]
    assert lock["protocol_sha256"] == file_hash(directory / "protocol.json")
    assert lock["validation_metrics_sha256"] == file_hash(directory / "validation_metrics.json")
    checked = 0
    for trial in lock["trials"]:
        seed, condition = trial["seed"], trial["condition"]
        path = directory / f"{condition}_seed_{seed}" / "trajectory.pt"
        assert file_hash(path) == trial["trajectory_sha256"]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["protocol_sha256"] == lock["protocol_sha256"]
        ownership = json.loads((directory / f"ownership_seed_{seed}.json").read_text())
        assert not set(ownership["tx"]) & set(ownership["rx"])
        assert set(ownership["tx"] + ownership["rx"]) == set(
            partitions["local_training_original_indices"]
        )
        assert len(ownership["tx"]) == len(ownership["rx"]) == 3000
        side = saved["active_side"]
        for snap in saved["snapshots"]:
            assert _tensor_sha256(snap["codebook"]) == snap["codebook_sha256"]
            assert torch.allclose(snap["codebook"].norm(dim=1), torch.ones(10), atol=1e-6)
            positions = snap["local_window_positions"]
            if positions:
                assert len(set(positions)) == len(positions) == 1280
                ids = {partitions["local_training_original_indices"][i] for i in positions}
                assert ids <= set(ownership[side])
                assert torch.bincount(local_labels[positions]).tolist() == [128] * 10
            # Independent replay: explicit linear transform and 10-class lookup.
            state = snap["head"] if side == "tx" else initial.state_dict()
            z = F.relu(
                F.linear(test["features"], state["projection.0.weight"], state["projection.0.bias"])
            )
            tx_book = snap["codebook"] if side == "tx" else initial_book
            rx_book = initial_book if side == "tx" else snap["codebook"]
            tx_book, rx_book = F.normalize(tx_book, dim=1), F.normalize(rx_book, dim=1)
            selected = (F.normalize(z, dim=1) @ tx_book.T).argmax(1)
            mapping = (tx_book @ rx_book.T).argmax(1)
            decoded = mapping[selected]
            row = keys[seed, condition, snap["round"], "test"]
            assert row["semantic_decoder_class_map"] == mapping.tolist()
            assert row["transmitter_correct"] == int((selected == test["labels"]).sum())
            assert row["receiver_correct"] == int((decoded == test["labels"]).sum())
            assert row["tx_rx_agreement"] == float((selected == decoded).double().mean())
            checked += 1
    # Paired clean/blur conditions are numerically identical before blur begins.
    for seed in cfg["seeds"]:
        for side in ("tx", "rx"):
            for round_index in range(5):
                for split in counts:
                    a = keys[seed, f"{side}_only_clean", round_index, split]
                    b = keys[seed, f"{side}_only_blur", round_index, split]
                    assert {k: v for k, v in a.items() if k != "condition"} == {
                        k: v for k, v in b.items() if k != "condition"
                    }
    audit = {
        "passed": True,
        "metric_rows_checked": len(rows),
        "test_rounds_independently_replayed": checked,
        "test_predictions_replayed": checked * 10000,
        "split_sizes": counts,
        "all_test_images_per_point": True,
        "all_frozen_endpoint_checks_passed": True,
        "original_checkpoint_and_codebooks_unchanged": True,
        "paired_clean_blur_rounds_0_through_4_equal": True,
        "training_evaluation_partitions_disjoint": True,
        "summary_sha256": file_hash(directory / "summary.json"),
        "implementation_sha256": {
            str(path.relative_to(ROOT)): file_hash(path)
            for path in [
                ROOT / "src/semantic_drift/drift_data.py",
                ROOT / "src/semantic_drift/local_drift.py",
                ROOT / "src/semantic_drift/local_drift_cli.py",
                ROOT / "scripts/verify_local_drift.py",
            ]
        },
    }
    write_json(directory / "audit.json", audit)
    print(json.dumps(audit, indent=2))
    return evidence


if __name__ == "__main__":
    verify()
