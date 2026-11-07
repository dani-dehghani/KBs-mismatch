"""Run a staged, validation-first, clean-channel local-drift experiment."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import torch

from semantic_drift.channel_cli import _load_codebook
from semantic_drift.codebook import _tensor_sha256
from semantic_drift.drift_data import (
    endpoint_indices,
    file_hash,
    load_drift_config,
    load_features,
    prepare_features,
    write_json,
)
from semantic_drift.local_drift import (
    evaluate_pair,
    level_for_round,
    load_head,
    local_window,
    representation_metrics,
    snapshot,
    state_hash,
    update_local,
)
from semantic_drift.reproducibility import seed_everything


def save_rows(directory, stem, rows):
    write_json(directory / f"{stem}.json", rows)
    with (directory / f"{stem}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()}
            )


def protocol(cfg, identity):
    book = _load_codebook(Path(cfg["codebook_dir"]) / "transmitter_codebook.pt")
    receiver = _load_codebook(Path(cfg["codebook_dir"]) / "receiver_codebook.pt")
    if not torch.equal(book, receiver):
        raise ValueError("The initial codebooks must be exactly aligned.")
    return {
        "config": cfg,
        "cache_identity": identity,
        "initial_codebook_sha256": _tensor_sha256(book),
        "head_device": "cpu",
        "task_channel": "clean",
        "realignment": "off",
        "transmitted_message": "selected normalized transmitter prototype",
        "decoder": "cosine",
        "source_epoch": torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False).get(
            "epoch"
        ),
        "update": "AdamW projection+classifier; then normalize((1-alpha)*old_prototype + "
        "alpha*normalized_local_class_mean), alpha=prototype_update_weight",
        "stream": "Balanced minibatches without replacement within a round; finite local "
        "pools may be revisited between rounds. Endpoints own disjoint training IDs.",
        "corruption": "Deterministic PIL Gaussian blur on 32x32 training images, not CIFAR-10-C. "
        "Clean evaluation images and clean task-message channel throughout.",
        "selection": "Configuration fixed before training. Complete all validation/probe "
        "trajectories before test feature extraction and test scoring.",
        "caveats": [
            "All runs share one previously selected checkpoint; seeds vary local ownership "
            "and minibatch order, not initial model training.",
            "Probe and unused anchors are reserved from the old validation split, which "
            "previously selected the checkpoint. They receive no local gradients "
            "or prototype updates.",
            "Local training images were used during baseline training; this is controlled "
            "continued learning, not a new-data generalization claim.",
            "The test set was evaluated in earlier phases; it is not a newly untouched holdout.",
            "Prototype messages give a discrete 10-class channel map; growing distances need "
            "not cause a smooth or monotonic accuracy decline.",
            "No online detector, alignment payload or full-synchronization experiment is included.",
        ],
    }


def establish_protocol(cfg):
    directory = Path(cfg["output_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    identity = json.loads((Path(cfg["cache_dir"]) / "identity.json").read_text())
    value = protocol(cfg, identity)
    path = directory / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("Output protocol changed; use a new output_dir.")
    if not path.exists():
        write_json(path, value)
    return directory, value


def run_validation(cfg):
    directory, _ = establish_protocol(cfg)
    if (directory / "validation_complete.json").exists():
        print("Validation stage already complete; preserving saved trajectories.", flush=True)
        return
    cache = [load_features(cfg, f"local_blur_{i}") for i in range(len(cfg["blur_sigmas"]))]
    validation = load_features(cfg, "validation")
    identity = json.loads((Path(cfg["cache_dir"]) / "identity.json").read_text())
    positions = identity["partitions"]["evaluation_positions"]
    evaluation_sets = {
        split: (validation["features"][positions[split]], validation["labels"][positions[split]])
        for split in ("validation", "probe")
    }
    labels = cache[0]["labels"]
    if not all(torch.equal(c["labels"], labels) for c in cache):
        raise ValueError("Corrupted feature caches do not share the same image ordering.")
    original = load_head(cfg["checkpoint"])
    initial_hash = state_hash(original)
    book = _load_codebook(Path(cfg["codebook_dir"]) / "transmitter_codebook.pt")
    all_rows, checks = [], []
    for seed in cfg["seeds"]:
        ownership = endpoint_indices(labels, seed)
        write_json(
            directory / f"ownership_seed_{seed}.json",
            {
                side: [identity["partitions"]["local_training_original_indices"][i] for i in ids]
                for side, ids in ownership.items()
            },
        )
        for condition in cfg["conditions"]:
            trial = directory / f"{condition}_seed_{seed}"
            trial.mkdir(exist_ok=True)
            if (trial / "complete.json").exists():
                all_rows.extend(json.loads((trial / "validation_metrics.json").read_text()))
                checks.append(json.loads((trial / "complete.json").read_text()))
                continue
            seed_everything(seed)
            tx, rx = copy.deepcopy(original), copy.deepcopy(original)
            tx_book, rx_book = book.clone(), book.clone()
            side = "none" if condition == "no_update" else condition.split("_")[0]
            active = tx if side == "tx" else rx
            frozen = rx if side == "tx" else tx
            for parameter in frozen.parameters():
                parameter.requires_grad_(False)
            optimizer = torch.optim.AdamW(
                active.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
            )
            snapshots, rows = [], []
            for round_index in range(cfg["rounds"] + 1):
                level, loss, window = 0, None, None
                if round_index and side != "none":
                    level = level_for_round(round_index, cfg["rounds"], cfg["blur_sigmas"])
                    if condition.endswith("clean"):
                        level = 0
                    window = local_window(
                        labels,
                        ownership[side],
                        cfg["samples_per_class_per_round"],
                        seed,
                        round_index,
                    )
                    current_book = tx_book if side == "tx" else rx_book
                    current_book, loss = update_local(
                        active,
                        current_book,
                        optimizer,
                        cache[level]["features"][window],
                        labels[window],
                        cfg,
                        seed,
                        round_index,
                    )
                    if side == "tx":
                        tx_book = current_book
                    else:
                        rx_book = current_book
                assert state_hash(frozen) == initial_hash
                fixed_book = rx_book if side == "tx" else tx_book
                assert torch.equal(fixed_book, book)
                if side == "none":
                    assert state_hash(active) == initial_hash and torch.equal(rx_book, book)
                probe_stats = representation_metrics(
                    tx, rx, tx_book, rx_book, evaluation_sets["probe"][0]
                )
                metadata = {
                    "seed": seed,
                    "condition": condition,
                    "active_side": side,
                    "round": round_index,
                    "blur_sigma": cfg["blur_sigmas"][level],
                    "local_train_loss": loss,
                    "local_samples": 0 if window is None else len(window),
                    "frozen_head_sha256": state_hash(frozen),
                    "realignment_events": 0,
                    "channel_noise_std": 0.0,
                    "channel_erasure_probability": 0.0,
                    **probe_stats,
                }
                for split, (features, targets) in evaluation_sets.items():
                    result = evaluate_pair(tx, rx, tx_book, rx_book, features, targets)
                    rows.append({**metadata, "split": split, **result})
                active_book = tx_book if side == "tx" else rx_book
                snap = snapshot(active, active_book, round_index)
                snap["metadata"] = metadata
                snap["local_window_positions"] = [] if window is None else window.tolist()
                snapshots.append(snap)
                latest = rows[-2]
                print(
                    f"{condition} seed={seed} round={round_index}: "
                    f"val_rx={latest['receiver_accuracy']:.4f} "
                    f"tx={latest['transmitter_accuracy']:.4f} "
                    f"agreement={latest['tx_rx_agreement']:.4f} "
                    f"drift={latest['prototype_cosine_distance']:.5f}",
                    flush=True,
                )
            trajectory = trial / "trajectory.pt"
            torch.save(
                {
                    "snapshots": snapshots,
                    "active_side": side,
                    "initial_head_sha256": initial_hash,
                    "protocol_sha256": file_hash(directory / "protocol.json"),
                },
                trajectory,
            )
            save_rows(trial, "validation_metrics", rows)
            check = {
                "seed": seed,
                "condition": condition,
                "trajectory_sha256": file_hash(trajectory),
                "frozen_endpoint_unchanged_all_rounds": True,
            }
            write_json(trial / "complete.json", check)
            all_rows.extend(rows)
            checks.append(check)
    save_rows(directory, "validation_metrics", all_rows)
    write_json(
        directory / "validation_complete.json",
        {
            "protocol_sha256": file_hash(directory / "protocol.json"),
            "validation_metrics_sha256": file_hash(directory / "validation_metrics.json"),
            "trials": checks,
            "test_scoring_started": False,
        },
    )


def run_test(cfg, feature_device):
    directory, value = establish_protocol(cfg)
    guard = directory / "validation_complete.json"
    if not guard.exists():
        raise ValueError("Complete the validation stage before any test scoring.")
    locked = json.loads(guard.read_text())
    if locked["protocol_sha256"] != file_hash(directory / "protocol.json"):
        raise ValueError("Protocol changed after validation.")
    if locked["validation_metrics_sha256"] != file_hash(directory / "validation_metrics.json"):
        raise ValueError("Validation rows changed after locking.")
    # Deliberately extract test features only after all training is finished.
    prepare_features(cfg, feature_device, include_test=True)
    test = load_features(cfg, "test")
    initial = load_head(cfg["checkpoint"])
    book = _load_codebook(Path(cfg["codebook_dir"]) / "transmitter_codebook.pt")
    rows = []
    for check in locked["trials"]:
        trial = directory / f"{check['condition']}_seed_{check['seed']}"
        if file_hash(trial / "trajectory.pt") != check["trajectory_sha256"]:
            raise ValueError("A trained trajectory changed after validation.")
        saved = torch.load(trial / "trajectory.pt", map_location="cpu", weights_only=True)
        side = saved["active_side"]
        for snap in saved["snapshots"]:
            active = copy.deepcopy(initial)
            active.load_state_dict(snap["head"])
            if state_hash(active) != snap["head_sha256"]:
                raise ValueError("Snapshot hash mismatch.")
            tx, rx = (active, initial) if side == "tx" else (initial, active)
            tx_book, rx_book = (
                (snap["codebook"], book) if side == "tx" else (book, snap["codebook"])
            )
            result = evaluate_pair(tx, rx, tx_book, rx_book, test["features"], test["labels"])
            rows.append({**snap["metadata"], "split": "test", **result})
        print(f"Test complete: {check['condition']} seed={check['seed']}", flush=True)
    save_rows(directory, "test_metrics", rows)
    write_json(
        directory / "summary.json",
        {
            "protocol": value,
            "validation_lock": locked,
            "test_coverage": {
                "samples": len(test["labels"]),
                "class_counts": torch.bincount(test["labels"]).tolist(),
                "labels_sha256": test["labels_sha256"],
                "features_sha256": test["features_sha256"],
            },
            "results": json.loads((directory / "validation_metrics.json").read_text()) + rows,
        },
    )
    print(f"Completed experiment: {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/drift/cifar10_blur.yaml")
    parser.add_argument("--feature-device", default="auto")
    parser.add_argument("--stage", choices=("prepare", "validation", "test", "all"), default="all")
    args = parser.parse_args()
    cfg = load_drift_config(args.config)
    if args.stage in ("prepare", "all"):
        prepare_features(cfg, args.feature_device)
    if args.stage in ("validation", "all"):
        run_validation(cfg)
    if args.stage in ("test", "all"):
        run_test(cfg, args.feature_device)


if __name__ == "__main__":
    main()
