"""Independently audit direct-embedding replay without changing source artifacts.

The decision replay deliberately does not import the direct-embedding evaluator.
It constructs the saved projection with functional linear/ReLU operations, and
uses only the receiver codebook to classify transmitted image embeddings.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from semantic_drift.codebook import _tensor_sha256
from semantic_drift.drift_data import file_hash, load_features, write_json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/drift_no_realignment_blur_v1"
DATA = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/direct_embedding_blur_v1"
CONDITIONS = {"no_update", "tx_only_clean", "tx_only_blur", "rx_only_clean", "rx_only_blur"}
SEEDS = {42, 43, 44}


def require(condition, message):
    """Keep audit checks active even when Python runs with optimization enabled."""
    if not condition:
        raise ValueError(message)


def resolve(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def head_hash(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(_tensor_sha256(tensor).encode())
    return digest.hexdigest()


def keyed_rows(rows, name):
    keys = [(r["seed"], r["condition"], r["round"], r["split"]) for r in rows]
    expected = {
        (seed, condition, round_index, split)
        for seed in SEEDS
        for condition in CONDITIONS
        for round_index in range(21)
        for split in ("validation", "probe", "test")
    }
    require(len(rows) == len(set(keys)) == 945, f"{name}: expected 945 unique rows")
    require(set(keys) == expected, f"{name}: missing or unexpected trial/round/split keys")
    return dict(zip(keys, rows, strict=True))


def normalized_book(book, name):
    require(tuple(book.shape) == (10, 128), f"{name}: invalid codebook shape")
    require(bool(torch.isfinite(book).all()), f"{name}: nonfinite codebook")
    require(
        torch.allclose(book.norm(dim=1), torch.ones(10), atol=1e-6),
        f"{name}: prototypes are not unit normalized",
    )
    return F.normalize(book, dim=1)


def explicit_embedding(features, state):
    weight, bias = state["projection.0.weight"], state["projection.0.bias"]
    require(tuple(weight.shape) == (128, 512), "Unexpected projection weight shape")
    require(tuple(bias.shape) == (128,), "Unexpected projection bias shape")
    embeddings = F.relu(F.linear(features, weight, bias))
    require(bool(torch.isfinite(embeddings).all()), "Nonfinite replayed embeddings")
    require(not bool((embeddings == 0).all(dim=1).any()), "Zero replayed embeddings")
    return embeddings


def compare(value, expected, label):
    require(value == expected, f"{label}: observed {value!r}; expected {expected!r}")


def source_manifest(directory, cfg):
    """Hash the original run, original model/codebooks and reused feature cache."""
    paths = {path.resolve() for path in directory.rglob("*") if path.is_file()}
    paths.add(resolve(cfg["checkpoint"]))
    paths.update(resolve(cfg["codebook_dir"]).glob("*.pt"))
    paths.update(
        resolve(cfg["cache_dir"]) / name
        for name in ("identity.json", "validation.pt", "test.pt", "local_blur_0.pt")
    )
    return {str(path): file_hash(path) for path in sorted(paths)}


def load_source(directory):
    """Check archived identities and partitions without invoking its writing audit."""
    evidence = read_json(directory / "summary.json")
    protocol = read_json(directory / "protocol.json")
    compare(protocol, evidence["protocol"], "Archived protocol")
    cfg = protocol["config"]
    compare(set(cfg["seeds"]), SEEDS, "Source seeds")
    compare(set(cfg["conditions"]), CONDITIONS, "Source conditions")
    compare(cfg["rounds"], 20, "Source round count")
    keys = keyed_rows(evidence["results"], "Source summary")
    cache_cfg = {**cfg, "cache_dir": str(resolve(cfg["cache_dir"]))}
    identity = read_json(resolve(cfg["cache_dir"]) / "identity.json")
    compare(identity, protocol["cache_identity"], "Feature cache identity")
    compare(file_hash(resolve(cfg["checkpoint"])), identity["checkpoint_sha256"], "Checkpoint")
    checkpoint = torch.load(resolve(cfg["checkpoint"]), map_location="cpu", weights_only=False)
    initial_state = {
        name: tensor
        for name, tensor in checkpoint["model_state"].items()
        if name.startswith(("projection.", "classifier."))
    }
    initial_book = torch.load(
        resolve(cfg["codebook_dir"]) / "transmitter_codebook.pt",
        map_location="cpu",
        weights_only=False,
    )["codebook"]
    rx_book = torch.load(
        resolve(cfg["codebook_dir"]) / "receiver_codebook.pt",
        map_location="cpu",
        weights_only=False,
    )["codebook"]
    require(torch.equal(initial_book, rx_book), "Initial endpoint codebooks differ")
    compare(_tensor_sha256(initial_book), protocol["initial_codebook_sha256"], "Initial book")
    normalized_book(initial_book, "Initial book")
    for row in evidence["results"]:
        compare(row["frozen_head_sha256"], head_hash(initial_state), "Frozen endpoint head")
    partitions = identity["partitions"]
    training_ids = partitions["local_training_original_indices"]
    validation_ids = partitions["validation_original_indices"]
    require(len(training_ids) == len(set(training_ids)) == 6000, "Invalid local training pool")
    require(len(validation_ids) == len(set(validation_ids)) == 5000, "Invalid validation pool")
    require(not set(training_ids) & set(validation_ids), "Training/evaluation overlap")
    positions = partitions["evaluation_positions"]
    compare(
        {name: len(ids) for name, ids in positions.items()},
        {"validation": 3500, "probe": 1000, "anchor": 500},
        "Partition sizes",
    )
    require(
        sum(map(len, positions.values()))
        == len(set().union(*map(set, positions.values())))
        == 5000,
        "Evaluation partitions overlap",
    )
    compare(set().union(*map(set, positions.values())), set(range(5000)), "Evaluation coverage")
    test = load_features(cache_cfg, "test")
    validation = load_features(cache_cfg, "validation")
    local = load_features(cache_cfg, "local_blur_0")
    compare(tuple(test["features"].shape), (10000, 512), "Test feature shape")
    compare(tuple(validation["features"].shape), (5000, 512), "Validation feature shape")
    compare(
        torch.bincount(test["labels"], minlength=10).tolist(), [1000] * 10, "Test class coverage"
    )
    for name in ("features_sha256", "labels_sha256"):
        compare(test[name], evidence["test_coverage"][name], f"Source test {name}")
    for split in ("probe", "anchor"):
        compare(
            torch.bincount(validation["labels"][positions[split]], minlength=10).tolist(),
            [len(positions[split]) // 10] * 10,
            f"{split} class balance",
        )
    lock = read_json(directory / "validation_complete.json")
    compare(lock, evidence["validation_lock"], "Source validation lock")
    compare(lock["protocol_sha256"], file_hash(directory / "protocol.json"), "Protocol lock")
    compare(
        lock["validation_metrics_sha256"],
        file_hash(directory / "validation_metrics.json"),
        "Validation metric lock",
    )
    trial_keys = [(trial["seed"], trial["condition"]) for trial in lock["trials"]]
    require(len(trial_keys) == len(set(trial_keys)) == 15, "Missing/duplicate source trials")
    compare(set(trial_keys), {(s, c) for s in SEEDS for c in CONDITIONS}, "Source trial coverage")
    source_audit = read_json(directory / "audit.json")
    require(source_audit["passed"], "Source audit did not pass")
    compare(
        source_audit["summary_sha256"],
        file_hash(directory / "summary.json"),
        "Source audited summary",
    )
    for name, digest in source_audit["implementation_sha256"].items():
        compare(file_hash(resolve(name)), digest, f"Archived implementation {name}")
    for seed in SEEDS:
        ownership = read_json(directory / f"ownership_seed_{seed}.json")
        require(not set(ownership["tx"]) & set(ownership["rx"]), "Endpoint pools overlap")
        compare(set(ownership["tx"] + ownership["rx"]), set(training_ids), "Ownership coverage")
        compare(
            [len(ownership[side]) for side in ("tx", "rx")], [3000, 3000], "Ownership pool sizes"
        )
    return evidence, keys, cfg, initial_state, initial_book, test, local, validation


def validate_row(row, old, counts):
    """Validate every reported count and its arithmetic, including non-test rows."""
    n = counts[row["split"]]
    compare(row["samples"], n, "Row sample count")
    compare(row["prototype_receiver_correct"], old["receiver_correct"], "Paired source count")
    compare(
        row["historical_source_transmitter_correct"],
        old["transmitter_correct"],
        "Historical Tx count",
    )
    compare(
        row["historical_source_transmitter_accuracy"],
        old["transmitter_accuracy"],
        "Historical Tx accuracy",
    )
    for metric in ("prototype_cosine_distance", "prototype_euclidean_distance"):
        compare(row[f"historical_source_{metric}"], old[metric], f"Historical {metric}")
    for metric in ("active_side", "blur_sigma", "local_samples", "probe_samples"):
        compare(row[metric], old[metric], f"Source metadata {metric}")
    for metric in (
        "channel_noise_std",
        "channel_erasure_probability",
        "realignment_events",
        "zero_tx_embeddings",
    ):
        compare(row[metric], 0, metric)
    compare(row["raw_messages_all_finite"], True, "Finite messages")
    require(
        0
        < row["raw_message_norm_min"]
        <= row["raw_message_norm_mean"]
        <= row["raw_message_norm_max"],
        "Invalid raw message norm range",
    )
    require(0 <= row["prediction_agreement_with_prototype"] <= 1, "Invalid agreement")
    require(0 <= row["probe_linear_cka_similarity"] <= 1, "Invalid probe CKA")
    compare(sum(row["class_counts"]), n, "Class counts total")
    require(len(row["class_counts"]) == 10, "Invalid class count length")
    for mode in ("direct", "prototype"):
        correct = row[f"{mode}_receiver_correct"]
        require(isinstance(correct, int) and 0 <= correct <= n, "Invalid correct count")
        compare(row[f"{mode}_receiver_accuracy"], correct / n, f"{mode} accuracy identity")
        matrix = row[f"{mode}_confusion_matrix"]
        require(
            len(matrix) == 10 and all(len(items) == 10 for items in matrix),
            "Invalid confusion matrix shape",
        )
        require(
            all(isinstance(v, int) and v >= 0 for items in matrix for v in items),
            "Invalid confusion matrix counts",
        )
        compare([sum(items) for items in matrix], row["class_counts"], "Confusion row totals")
        compare(
            [matrix[k][k] for k in range(10)], row[f"{mode}_correct_by_class"], "Confusion diagonal"
        )
        compare(sum(row[f"{mode}_correct_by_class"]), correct, "Per-class correct total")
    gains, losses = row["paired_gain_correct"], row["paired_loss_correct"]
    require(
        all(isinstance(v, int) and 0 <= v <= n for v in (gains, losses)),
        "Invalid paired gain/loss count",
    )
    require(gains + losses <= n, "Paired changes exceed sample count")
    compare(
        row["direct_receiver_correct"] - row["prototype_receiver_correct"],
        gains - losses,
        "Paired count identity",
    )
    compare(row["paired_net_gain_accuracy"], (gains - losses) / n, "Paired accuracy identity")
    if row["round"] == 0 or row["condition"] == "no_update":
        compare(gains, 0, "Initial/control gains")
        compare(losses, 0, "Initial/control losses")
        compare(row["prediction_agreement_with_prototype"], 1, "Initial/control agreement")
        if row["split"] == "test":
            compare(row["direct_receiver_correct"], 8536, "Full-test direct baseline")


def replay_row(row, old, features, labels, tx_state, rx_state, rx_book, tx_book):
    """Decode direct messages before touching the historical transmitter book."""
    raw = explicit_embedding(features, tx_state)
    received_book = normalized_book(rx_book, "Receiver book")
    unit_messages = F.normalize(raw, dim=1)
    direct = (unit_messages @ received_book.T).argmax(dim=1)
    require(
        torch.equal(direct, (raw @ received_book.T).argmax(dim=1)),
        "Raw-dot and cosine decisions differ on nonzero messages",
    )
    # Historical comparator only: this lookup never enters direct decisions above.
    historical_book = normalized_book(tx_book, "Historical transmitter book")
    selected = (unit_messages @ historical_book.T).argmax(dim=1)
    mapping = (historical_book @ received_book.T).argmax(dim=1)
    prototype = mapping[selected]
    compare(mapping.tolist(), old["semantic_decoder_class_map"], "Historical class map")
    compare(int((selected == labels).sum()), old["transmitter_correct"], "Replayed old Tx")
    compare(int((prototype == labels).sum()), old["receiver_correct"], "Replayed old Rx")
    compare(
        float((selected == prototype).double().mean()),
        old["tx_rx_agreement"],
        "Historical agreement",
    )
    raw_norms = raw.norm(dim=1)
    expected = {
        "raw_message_sha256": _tensor_sha256(raw),
        "direct_receiver_pred_sha256": _tensor_sha256(direct),
        "prototype_receiver_pred_sha256": _tensor_sha256(prototype),
        "tx_head_sha256": head_hash(tx_state),
        "rx_head_sha256": head_hash(rx_state),
        "receiver_codebook_sha256": _tensor_sha256(rx_book),
        "class_counts": torch.bincount(labels, minlength=10).tolist(),
    }
    direct_ok, prototype_ok = direct == labels, prototype == labels
    expected["paired_gain_correct"] = int((direct_ok & ~prototype_ok).sum())
    expected["paired_loss_correct"] = int((~direct_ok & prototype_ok).sum())
    expected["prediction_agreement_with_prototype"] = float((direct == prototype).double().mean())
    for mode, predictions in (("direct", direct), ("prototype", prototype)):
        matrix = [
            torch.bincount(predictions[labels == k], minlength=10).tolist() for k in range(10)
        ]
        expected[f"{mode}_confusion_matrix"] = matrix
        expected[f"{mode}_correct_by_class"] = [matrix[k][k] for k in range(10)]
        expected[f"{mode}_receiver_correct"] = int((predictions == labels).sum())
    for metric, value in expected.items():
        compare(
            row[metric], value, f"Replay {row['condition']}/{row['round']}/{row['split']} {metric}"
        )
    for metric, value in (
        ("min", float(raw_norms.min())),
        ("mean", float(raw_norms.mean())),
        ("max", float(raw_norms.max())),
    ):
        require(
            math.isclose(row[f"raw_message_norm_{metric}"], value, rel_tol=1e-7, abs_tol=1e-7),
            f"Raw message norm {metric} mismatch",
        )
    rx_raw = explicit_embedding(features, rx_state)
    rx_self = (F.normalize(rx_raw, dim=1) @ received_book.T).argmax(dim=1)
    compare(
        row["receiver_self_accuracy"],
        float((rx_self == labels).double().mean()),
        "Receiver-self diagnostic",
    )


@torch.inference_mode()
def verify(directory=DATA):
    """Return report evidence after independent replay; write only the new audit."""
    torch.set_num_threads(4)
    directory = resolve(directory)
    require(directory == DATA.resolve(), "Audit output must be direct_embedding_blur_v1")
    evidence = read_json(directory / "summary.json")
    protocol = read_json(directory / "protocol.json")
    compare(evidence["protocol"], protocol, "Direct summary protocol")
    source_dir = resolve(protocol["source_dir"])
    require(source_dir == SOURCE.resolve() and source_dir != directory, "Unexpected source run")
    compare(protocol["active_transmitter_codebook"], False, "Direct Tx book disabled")
    compare(protocol["active_transmitter_classifier_decision"], False, "Direct classifier disabled")
    compare(protocol["embedding_dimension"], 128, "Message dimension")
    source = load_source(source_dir)
    old_evidence, old_keys, cfg, initial_state, initial_book, test, local, validation = source
    compare(protocol["source_config"], cfg, "Reused source configuration")
    before = source_manifest(source_dir, cfg)
    for name, digest in protocol["source_files_sha256"].items():
        compare(file_hash(resolve(name)), digest, f"Recorded source hash {name}")
    for name, digest in protocol["implementation_sha256"].items():
        compare(file_hash(resolve(name)), digest, f"Replay implementation {name}")
    new_files_before = {
        str(directory / name): file_hash(directory / name)
        for name in (
            "summary.json",
            "protocol.json",
            "validation_complete.json",
            "validation_metrics.json",
            "test_metrics.json",
            "metrics.json",
        )
    }
    rows = evidence["results"]
    compare(rows, read_json(directory / "metrics.json"), "Combined metrics")
    compare(
        rows,
        read_json(directory / "validation_metrics.json")
        + read_json(directory / "test_metrics.json"),
        "Split metrics",
    )
    keys = keyed_rows(rows, "Direct summary")
    lock = read_json(directory / "validation_complete.json")
    compare(lock, evidence["validation_lock"], "Direct validation lock")
    compare(lock["protocol_sha256"], file_hash(directory / "protocol.json"), "Direct protocol lock")
    compare(
        lock["validation_metrics_sha256"],
        file_hash(directory / "validation_metrics.json"),
        "Direct validation metrics lock",
    )
    compare(lock["model_selection_performed"], False, "No model selection")
    partitions = old_evidence["protocol"]["cache_identity"]["partitions"]
    positions = partitions["evaluation_positions"]
    sets = {
        split: (validation["features"][positions[split]], validation["labels"][positions[split]])
        for split in ("validation", "probe")
    }
    sets["test"] = test["features"], test["labels"]
    counts = {split: len(labels) for split, (_, labels) in sets.items()}
    compare(set(evidence["coverage"]), set(sets), "Covered splits")
    for split, (features, labels) in sets.items():
        coverage = evidence["coverage"][split]
        expected = {
            "samples_per_point": len(labels),
            "points": 315,
            "prediction_evaluations": 315 * len(labels),
            "all_samples_included": True,
            "features_sha256": _tensor_sha256(features),
            "labels_sha256": _tensor_sha256(labels),
            "class_counts": torch.bincount(labels, minlength=10).tolist(),
        }
        compare(coverage, expected, f"{split} coverage")
    for key, row in keys.items():
        validate_row(row, old_keys[key], counts)
    checked, test_checked = 0, 0
    for trial in old_evidence["validation_lock"]["trials"]:
        seed, condition = trial["seed"], trial["condition"]
        path = source_dir / f"{condition}_seed_{seed}" / "trajectory.pt"
        compare(file_hash(path), trial["trajectory_sha256"], "Locked trajectory")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        side = "none" if condition == "no_update" else condition.split("_")[0]
        compare(saved["active_side"], side, "Trajectory active side")
        compare(
            saved["protocol_sha256"],
            old_evidence["validation_lock"]["protocol_sha256"],
            "Trajectory protocol",
        )
        compare(saved["initial_head_sha256"], head_hash(initial_state), "Trajectory initial head")
        compare([snap["round"] for snap in saved["snapshots"]], list(range(21)), "Snapshot rounds")
        ownership = read_json(source_dir / f"ownership_seed_{seed}.json")
        for snap in saved["snapshots"]:
            compare(head_hash(snap["head"]), snap["head_sha256"], "Snapshot head hash")
            compare(_tensor_sha256(snap["codebook"]), snap["codebook_sha256"], "Snapshot book hash")
            normalized_book(snap["codebook"], "Snapshot book")
            compare(snap["metadata"]["frozen_head_sha256"], head_hash(initial_state), "Frozen head")
            if snap["round"] == 0 or side == "none":
                compare(snap["head_sha256"], head_hash(initial_state), "Initial/control head")
                require(torch.equal(snap["codebook"], initial_book), "Initial/control book changed")
            window = snap["local_window_positions"]
            if window:
                require(len(window) == len(set(window)) == 1280, "Invalid local window")
                ids = {partitions["local_training_original_indices"][i] for i in window}
                require(ids <= set(ownership[side]), "Window outside endpoint ownership")
                compare(
                    torch.bincount(local["labels"][window]).tolist(),
                    [128] * 10,
                    "Local window class counts",
                )
            tx_state = snap["head"] if side == "tx" else initial_state
            rx_state = initial_state if side == "tx" else snap["head"]
            rx_book = initial_book if side == "tx" else snap["codebook"]
            tx_book = snap["codebook"] if side == "tx" else initial_book
            probe_tx = explicit_embedding(sets["probe"][0], tx_state)
            probe_rx = explicit_embedding(sets["probe"][0], rx_state)
            x = probe_tx.double() - probe_tx.double().mean(dim=0, keepdim=True)
            y = probe_rx.double() - probe_rx.double().mean(dim=0, keepdim=True)
            cka = float(
                ((x.T @ y).square().sum() / ((x.T @ x).norm() * (y.T @ y).norm())).clamp(0, 1)
            )
            probe_cosine = float(F.cosine_similarity(probe_tx, probe_rx, dim=1).mean())
            for split, (features, labels) in sets.items():
                key = seed, condition, snap["round"], split
                row = keys[key]
                for metric, value in snap["metadata"].items():
                    compare(old_keys[key][metric], value, f"Archived metadata {metric}")
                require(
                    abs(row["probe_linear_cka_similarity"] - cka) < 1e-12,
                    "Independent probe CKA mismatch",
                )
                require(
                    abs(row["probe_representation_cosine_similarity"] - probe_cosine) < 1e-7,
                    "Independent probe cosine mismatch",
                )
                replay_row(
                    row, old_keys[key], features, labels, tx_state, rx_state, rx_book, tx_book
                )
                checked += 1
                test_checked += split == "test"
        print(f"Independently verified {condition} seed={seed}: all rounds and splits", flush=True)
    compare(checked, 945, "Replayed row count")
    compare(test_checked, 315, "Replayed full-test point count")
    for seed in SEEDS:
        for side in ("tx", "rx"):
            for round_index in range(5):
                for split in sets:
                    clean = keys[seed, f"{side}_only_clean", round_index, split]
                    blur = keys[seed, f"{side}_only_blur", round_index, split]
                    compare(
                        {k: v for k, v in clean.items() if k != "condition"},
                        {k: v for k, v in blur.items() if k != "condition"},
                        "Paired clean/blur rounds 0 through 4",
                    )
    compare(set(evidence["final_by_split"]), set(sets), "Aggregate split coverage")
    for split, conditions in evidence["final_by_split"].items():
        compare(set(conditions), CONDITIONS, "Aggregate condition coverage")
        for condition, metrics in conditions.items():
            selected = [keys[seed, condition, 20, split] for seed in sorted(SEEDS)]
            for metric, reported in metrics.items():
                values = [r[metric] for r in selected]
                compare(
                    reported,
                    {
                        "mean": statistics.mean(values),
                        "sample_sd": statistics.stdev(values),
                        "by_seed": {str(r["seed"]): r[metric] for r in selected},
                    },
                    f"Round-20 aggregation {split}/{condition}/{metric}",
                )
    compare(source_manifest(source_dir, cfg), before, "Original artifacts unchanged after audit")
    for name, digest in protocol["source_files_sha256"].items():
        compare(file_hash(resolve(name)), digest, f"Post-audit source hash {name}")
    for name, digest in new_files_before.items():
        compare(file_hash(name), digest, f"Direct evidence unchanged {name}")
    audit = {
        "passed": True,
        "independent_verifier": str(Path(__file__).relative_to(ROOT)),
        "independent_verifier_sha256": file_hash(__file__),
        "summary_sha256": file_hash(directory / "summary.json"),
        "metrics_sha256": file_hash(directory / "metrics.json"),
        "metric_rows_checked": len(rows),
        "all_split_rounds_independently_replayed": checked,
        "test_rounds_independently_replayed": test_checked,
        "test_predictions_replayed": test_checked * 10000,
        "all_split_predictions_replayed": 315 * sum(counts.values()),
        "split_sizes": counts,
        "direct_decisions_use_only_tx_projection_and_rx_codebook": True,
        "raw_dot_and_cosine_decisions_identical": True,
        "all_prediction_and_raw_message_hashes_reproduced": True,
        "paired_historical_counts_and_predictions_reproduced": True,
        "paired_gain_loss_counts_and_confusion_matrices_reproduced": True,
        "probe_diagnostics_independently_reproduced": True,
        "full_sample_coverage": True,
        "baseline_test_correct": 8536,
        "paired_clean_blur_rounds_0_through_4_equal": True,
        "source_files_unchanged_pre_post": True,
        "original_checkpoint_codebooks_and_source_audit_unchanged": True,
        "training_evaluation_partitions_disjoint": True,
        "zero_messages_total_across_evaluations": 0,
        "zero_fallback_exercised": False,
        "torch_threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__),
    }
    write_json(directory / "audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)
    return evidence


if __name__ == "__main__":
    verify()
