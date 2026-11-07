"""Retrospectively replay locked local-learning states with direct messages.

Run from the repository root. Source trajectories and feature caches are only
read; no model is retrained and no old artifact is rewritten.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from semantic_drift.channel_cli import _load_codebook
from semantic_drift.codebook import _tensor_sha256
from semantic_drift.direct_embedding import decode_direct_embeddings, paired_prediction_metrics
from semantic_drift.drift_data import file_hash, load_drift_config, load_features, write_json
from semantic_drift.local_drift import linear_cka, load_head, state_hash

DEFAULT_SOURCE = "outputs/cifar10-resnet18-pretrained-baseline/drift_no_realignment_blur_v1"
DEFAULT_OUTPUT = "outputs/cifar10-resnet18-pretrained-baseline/direct_embedding_blur_v1"
ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def verify_sources(source_dir, source_config):
    """Verify every consumed source before any new accuracy is computed."""
    source_dir = Path(source_dir)
    summary = read_json(source_dir / "summary.json")
    source_protocol = read_json(source_dir / "protocol.json")
    lock = read_json(source_dir / "validation_complete.json")
    audit = read_json(source_dir / "audit.json")
    cfg = load_drift_config(source_config)
    require(cfg == source_protocol["config"], "Source config differs from locked protocol.")
    require(summary["protocol"] == source_protocol, "Source summary/protocol mismatch.")
    require(summary["validation_lock"] == lock, "Source summary/validation lock mismatch.")
    require(audit["passed"], "Source audit was not successful.")
    require(
        file_hash(source_dir / "summary.json") == audit["summary_sha256"],
        "Source summary differs from its recorded audit.",
    )
    require(
        file_hash(source_dir / "protocol.json") == lock["protocol_sha256"],
        "Source protocol differs from its validation lock.",
    )
    require(
        file_hash(source_dir / "validation_metrics.json") == lock["validation_metrics_sha256"],
        "Source validation metrics differ from their lock.",
    )
    identity_path = Path(cfg["cache_dir"]) / "identity.json"
    identity = read_json(identity_path)
    require(identity == source_protocol["cache_identity"], "Source cache identity changed.")
    require(
        file_hash(cfg["checkpoint"]) == identity["checkpoint_sha256"],
        "Baseline checkpoint checksum mismatch.",
    )
    base_head = load_head(cfg["checkpoint"])
    initial_head_hash = state_hash(base_head)
    book_dir = Path(cfg["codebook_dir"])
    base_book = _load_codebook(book_dir / "receiver_codebook.pt")
    old_tx_book = _load_codebook(book_dir / "transmitter_codebook.pt")
    require(torch.equal(base_book, old_tx_book), "Source initial codebooks are not identical.")
    require(
        _tensor_sha256(base_book) == source_protocol["initial_codebook_sha256"],
        "Baseline codebook tensor checksum mismatch.",
    )
    tracked = [
        source_dir / "summary.json",
        source_dir / "protocol.json",
        source_dir / "validation_complete.json",
        source_dir / "validation_metrics.json",
        source_dir / "test_metrics.json",
        source_dir / "audit.json",
        Path(source_config),
        identity_path,
        Path(cfg["checkpoint"]),
        book_dir / "receiver_codebook.pt",
        book_dir / "transmitter_codebook.pt",
    ]
    caches = {}
    for name in [
        *(f"local_blur_{i}" for i in range(len(cfg["blur_sigmas"]))),
        "validation",
        "test",
    ]:
        caches[name] = load_features(cfg, name)
        tracked.append(Path(cfg["cache_dir"]) / f"{name}.pt")
    require(
        caches["test"]["features_sha256"] == summary["test_coverage"]["features_sha256"],
        "Test feature hash differs from the source report.",
    )
    require(
        caches["test"]["labels_sha256"] == summary["test_coverage"]["labels_sha256"],
        "Test labels differ from the source report.",
    )
    require(
        len(caches["test"]["labels"]) == summary["test_coverage"]["samples"]
        and torch.bincount(caches["test"]["labels"]).tolist()
        == summary["test_coverage"]["class_counts"],
        "Test sample coverage differs from the source report.",
    )
    partitions = identity["partitions"]
    local_ids = partitions["local_training_original_indices"]
    val_ids = partitions["validation_original_indices"]
    positions = partitions["evaluation_positions"]
    require(not set(local_ids) & set(val_ids), "Training and evaluation IDs overlap.")
    require(
        len(set(sum(positions.values(), []))) == sum(map(len, positions.values())) == len(val_ids),
        "Probe, anchors and remaining validation do not form disjoint complete partitions.",
    )
    expected_trials = {(seed, cond) for seed in cfg["seeds"] for cond in cfg["conditions"]}
    require(
        {(t["seed"], t["condition"]) for t in lock["trials"]} == expected_trials
        and len(lock["trials"]) == len(expected_trials),
        "Source trial coverage is incomplete or duplicated.",
    )
    rows = summary["results"]
    row_map = {(r["seed"], r["condition"], r["round"], r["split"]): r for r in rows}
    require(
        len(row_map) == len(rows) == len(expected_trials) * (cfg["rounds"] + 1) * 3,
        "Source row coverage is incomplete or duplicated.",
    )
    require(
        rows
        == read_json(source_dir / "validation_metrics.json")
        + read_json(source_dir / "test_metrics.json"),
        "Source summary rows differ from stored metric files.",
    )
    source_audit_code_hashes = {}
    for name, expected_hash in audit["implementation_sha256"].items():
        require(file_hash(name) == expected_hash, f"Source implementation changed: {name}")
        tracked.append(Path(name))
        source_audit_code_hashes[name] = expected_hash
    trials = []
    verified_snapshots = 0
    for trial in lock["trials"]:
        seed, condition = trial["seed"], trial["condition"]
        path = source_dir / f"{condition}_seed_{seed}" / "trajectory.pt"
        require(file_hash(path) == trial["trajectory_sha256"], "Source trajectory hash mismatch.")
        tracked.append(path)
        ownership_path = source_dir / f"ownership_seed_{seed}.json"
        ownership = read_json(ownership_path)
        tracked.append(ownership_path)
        require(not set(ownership["tx"]) & set(ownership["rx"]), "Endpoint ownership overlaps.")
        require(
            set(ownership["tx"] + ownership["rx"]) == set(local_ids),
            "Endpoint ownership differs from local training pool.",
        )
        saved = torch.load(path, map_location="cpu", weights_only=True)
        require(saved["protocol_sha256"] == lock["protocol_sha256"], "Snapshot protocol mismatch.")
        require(saved["initial_head_sha256"] == initial_head_hash, "Initial head hash mismatch.")
        side = "none" if condition == "no_update" else condition.split("_")[0]
        require(saved["active_side"] == side, "Source trial active side mismatch.")
        require(
            [s["round"] for s in saved["snapshots"]] == list(range(cfg["rounds"] + 1)),
            "Snapshot rounds are incomplete or duplicated.",
        )
        for snap in saved["snapshots"]:
            head = copy.deepcopy(base_head)
            head.load_state_dict(snap["head"])
            require(state_hash(head) == snap["head_sha256"], "Snapshot head hash mismatch.")
            require(
                _tensor_sha256(snap["codebook"]) == snap["codebook_sha256"],
                "Snapshot codebook hash mismatch.",
            )
            require(
                torch.allclose(snap["codebook"].norm(dim=1), torch.ones(len(base_book)), atol=1e-6),
                "Snapshot contains non-unit prototypes.",
            )
            meta = snap["metadata"]
            require(meta["frozen_head_sha256"] == initial_head_hash, "Frozen head changed.")
            require((meta["seed"], meta["condition"]) == (seed, condition), "Metadata mismatch.")
            require(
                meta["channel_noise_std"]
                == meta["channel_erasure_probability"]
                == meta["realignment_events"]
                == 0,
                "The matched source experiment is not clean and unaligned.",
            )
            if snap["round"] == 0 or side == "none":
                require(snap["head_sha256"] == initial_head_hash, "Initial/control head changed.")
                require(torch.equal(snap["codebook"], base_book), "Initial/control book changed.")
            window = snap["local_window_positions"]
            if window:
                require(len(set(window)) == len(window), "Duplicate local image within round.")
                require(
                    {local_ids[i] for i in window} <= set(ownership[side]),
                    "Local training used images not owned by active endpoint.",
                )
                require(
                    torch.bincount(caches["local_blur_0"]["labels"][window]).tolist()
                    == [cfg["samples_per_class_per_round"]] * len(base_book),
                    "Local update is not class balanced.",
                )
            for split in ("validation", "probe", "test"):
                row = row_map[seed, condition, snap["round"], split]
                require(all(row[k] == v for k, v in meta.items()), "Source row metadata mismatch.")
            verified_snapshots += 1
        trials.append({**trial, "saved": saved})
    tracked = sorted(set(tracked), key=str)
    source_hashes = {str(p): file_hash(p) for p in tracked}
    return {
        "config": cfg,
        "source_protocol": source_protocol,
        "source_hashes": source_hashes,
        "source_code_hashes": source_audit_code_hashes,
        "source_rows": row_map,
        "initial_head": base_head,
        "initial_book": base_book,
        "caches": caches,
        "trials": trials,
        "verified_snapshots": verified_snapshots,
    }


def save_rows(directory, stem, rows):
    write_json(directory / f"{stem}.json", rows)
    with (directory / f"{stem}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()}
            )


def evaluation_sets(source):
    positions = source["source_protocol"]["cache_identity"]["partitions"]["evaluation_positions"]
    val = source["caches"]["validation"]
    result = {
        split: (val["features"][positions[split]], val["labels"][positions[split]])
        for split in ("validation", "probe")
    }
    test = source["caches"]["test"]
    result["test"] = test["features"], test["labels"]
    return result


@torch.inference_mode()
def score_stage(source, splits, fallback_seed):
    """Active raw-message decision first, then historical paired diagnostics."""
    initial, book = source["initial_head"], source["initial_book"]
    sets = evaluation_sets(source)
    result = []
    for trial in source["trials"]:
        seed, condition, saved = trial["seed"], trial["condition"], trial["saved"]
        side = saved["active_side"]
        for snap in saved["snapshots"]:
            active = copy.deepcopy(initial)
            active.load_state_dict(snap["head"])
            tx, rx = (active, initial) if side == "tx" else (initial, active)
            rx_book = book if side == "tx" else snap["codebook"]
            # This book belongs ONLY to the old pathway, not to the direct decoder.
            historical_tx_book = snap["codebook"] if side == "tx" else book
            probe_x = sets["probe"][0]
            probe_tx, probe_rx = tx.encode(probe_x), rx.encode(probe_x)
            cka = linear_cka(probe_tx, probe_rx)
            probe_cos = float(F.cosine_similarity(probe_tx, probe_rx, dim=1).mean())
            require(
                abs(cka - snap["metadata"]["probe_linear_cka_similarity"]) < 1e-12,
                "Replayed probe CKA does not match the original trajectory.",
            )
            for split in splits:
                features, labels = sets[split]
                sent_raw = tx.encode(features)
                # Identity channel: receive raw z unchanged, normalize only in decoder.
                direct_pred = decode_direct_embeddings(sent_raw, rx_book, fallback_seed)
                unit_tx_book = F.normalize(historical_tx_book, dim=1)
                historical_tx_pred = (F.normalize(sent_raw, dim=1) @ unit_tx_book.T).argmax(1)
                historical_rx_pred = (
                    unit_tx_book[historical_tx_pred] @ F.normalize(rx_book, dim=1).T
                ).argmax(1)
                stats = paired_prediction_metrics(
                    direct_pred, historical_rx_pred, labels, len(book)
                )
                old = source["source_rows"][seed, condition, snap["round"], split]
                historical_tx_correct = int((historical_tx_pred == labels).sum())
                require(
                    stats["prototype_receiver_correct"] == old["receiver_correct"]
                    and historical_tx_correct == old["transmitter_correct"],
                    "Historical comparator replay does not match published source counts.",
                )
                require(stats["samples"] == old["samples"], "Source sample coverage changed.")
                if snap["round"] == 0 or condition == "no_update":
                    require(
                        torch.equal(direct_pred, historical_rx_pred),
                        "Aligned/control direct predictions differ from historical mode.",
                    )
                rx_z = rx.encode(features)
                rx_self = decode_direct_embeddings(rx_z, rx_book, fallback_seed)
                norms = torch.linalg.vector_norm(sent_raw, dim=1)
                metadata = snap["metadata"]
                result.append(
                    {
                        "seed": seed,
                        "condition": condition,
                        "active_side": side,
                        "round": snap["round"],
                        "blur_sigma": metadata["blur_sigma"],
                        "local_samples": metadata["local_samples"],
                        "split": split,
                        **stats,
                        "zero_tx_embeddings": int((sent_raw == 0).all(1).sum()),
                        "raw_message_norm_min": float(norms.min()),
                        "raw_message_norm_mean": float(norms.mean()),
                        "raw_message_norm_max": float(norms.max()),
                        "raw_messages_all_finite": bool(torch.isfinite(sent_raw).all()),
                        "raw_message_sha256": _tensor_sha256(sent_raw),
                        "direct_receiver_pred_sha256": _tensor_sha256(direct_pred),
                        "prototype_receiver_pred_sha256": _tensor_sha256(historical_rx_pred),
                        "historical_source_transmitter_correct": historical_tx_correct,
                        "historical_source_transmitter_accuracy": historical_tx_correct
                        / len(labels),
                        "receiver_self_accuracy": float((rx_self == labels).double().mean()),
                        "probe_linear_cka_similarity": cka,
                        "probe_representation_cosine_similarity": probe_cos,
                        "probe_samples": len(probe_x),
                        "historical_source_prototype_cosine_distance": metadata[
                            "prototype_cosine_distance"
                        ],
                        "historical_source_prototype_euclidean_distance": metadata[
                            "prototype_euclidean_distance"
                        ],
                        "tx_head_sha256": state_hash(tx),
                        "rx_head_sha256": state_hash(rx),
                        "receiver_codebook_sha256": _tensor_sha256(rx_book),
                        "channel_noise_std": 0.0,
                        "channel_erasure_probability": 0.0,
                        "realignment_events": 0,
                    }
                )
        print(f"Scored {','.join(splits)}: {condition} seed={seed}", flush=True)
    return result


def final_statistics(rows, cfg):
    metrics = (
        "direct_receiver_accuracy",
        "prototype_receiver_accuracy",
        "paired_net_gain_accuracy",
        "paired_gain_correct",
        "paired_loss_correct",
        "prediction_agreement_with_prototype",
        "historical_source_transmitter_accuracy",
        "receiver_self_accuracy",
        "probe_linear_cka_similarity",
        "raw_message_norm_mean",
    )
    result = {}
    for split in ("validation", "probe", "test"):
        result[split] = {}
        for condition in cfg["conditions"]:
            selected = [
                r
                for r in rows
                if r["split"] == split
                and r["condition"] == condition
                and r["round"] == cfg["rounds"]
            ]
            result[split][condition] = {}
            for metric in metrics:
                values = [r[metric] for r in selected]
                result[split][condition][metric] = {
                    "mean": statistics.mean(values),
                    "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
                    "by_seed": {str(r["seed"]): r[metric] for r in selected},
                }
    return result


def run(
    source_dir=DEFAULT_SOURCE,
    output_dir=DEFAULT_OUTPUT,
    source_config="configs/drift/cifar10_blur.yaml",
    fallback_seed=43,
):
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    require(source_dir.resolve() != output_dir.resolve(), "Output cannot overwrite source run.")
    source = verify_sources(source_dir, source_config)
    cfg = source["config"]
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "experiment_name": "cifar10-direct-embedding-matched-replay-v1",
        "design": "retrospective paired replay of saved local-learning states; no retraining",
        "source_dir": str(source_dir),
        "source_config": cfg,
        "source_files_sha256": source["source_hashes"],
        "verified_source_snapshots": source["verified_snapshots"],
        "source_epoch": source["source_protocol"]["source_epoch"],
        "initial_codebook_sha256": source["source_protocol"]["initial_codebook_sha256"],
        "transmitted_message": "raw 128-dimensional post-projection ReLU image embedding z_T",
        "active_transmitter_codebook": False,
        "active_transmitter_classifier_decision": False,
        "channel": "identity: receive raw z_T unchanged; no noise or erasure",
        "decoder": "receiver-side L2 normalization of z_T and receiver prototypes; cosine argmax",
        "zero_message_policy": "uniform random class from private label-independent CPU generator",
        "fallback_seed": fallback_seed,
        "nonzero_tie_policy": "first argmax class, label-independent",
        "embedding_dimension": int(source["initial_book"].shape[1]),
        "classification_labels_used_only_for_scoring": True,
        "normalization_scope": "Raw messages are NOT replaced by unit prototypes or class indices. "
        "Normalization occurs at the receiver for cosine scoring only.",
        "replay_justification": "Original CE head gradients and local sampling never depend on "
        "Tx prototypes; prototype EMA was performed after head training under no_grad. "
        "Bypassing Tx lookup therefore needs no retraining for these matched states.",
        "diagnostic_scope": "prototype_* and historical_source_* fields describe only the old "
        "prototype-message comparator, never an active Tx book in direct mode. Receiver-self "
        "accuracy uses diagnostic local image input; it is not communication accuracy.",
        "new_evaluation_order": "Write protocol, replay validation/probe, hash-lock results, "
        "then score test. No threshold, model or hyperparameter selection in this replay.",
        "caveats": [
            "Removing Tx prototype quantization removes that decision stage, not errors in the "
            "learned Tx embedding or receiver classifier. It does not isolate all causal errors.",
            "Original model and receiver-book snapshots are reused; no new model is trained.",
            "This is a retrospective paired ablation, not a newly untouched test holdout.",
            "All seeds share one baseline model; three seeds vary original local streams only.",
            "Sample SD is across three streams, not a confidence interval or significance claim.",
            "Both compared simulations send 128 floating-point components. No bandwidth, "
            "power-constrained channel or quantization-rate advantage is measured.",
            "Probe CKA is an offline representation diagnostic "
            "and is unchanged by message routing.",
            "No active Tx codebook, drift detector, realignment or synchronization is implemented.",
        ],
        "implementation_sha256": {
            str(p.relative_to(ROOT)): file_hash(p)
            for p in [Path(__file__), Path(__file__).with_name("direct_embedding.py")]
        },
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "threads": torch.get_num_threads(),
    }
    protocol_path = output_dir / "protocol.json"
    if protocol_path.exists():
        require(
            read_json(protocol_path) == protocol, "Replay protocol changed; use new output_dir."
        )
    else:
        write_json(protocol_path, protocol)
    print(
        f"Verified {source['verified_snapshots']} source snapshots; scoring validation first.",
        flush=True,
    )
    validation = score_stage(source, ["validation", "probe"], fallback_seed)
    save_rows(output_dir, "validation_metrics", validation)
    validation_lock = {
        "protocol_sha256": file_hash(protocol_path),
        "validation_metrics_sha256": file_hash(output_dir / "validation_metrics.json"),
        "test_scoring_started": False,
        "source_test_previously_used": True,
        "model_selection_performed": False,
    }
    write_json(output_dir / "validation_complete.json", validation_lock)
    test = score_stage(source, ["test"], fallback_seed)
    save_rows(output_dir, "test_metrics", test)
    rows = validation + test
    save_rows(output_dir, "metrics", rows)
    require(
        all(file_hash(path) == digest for path, digest in source["source_hashes"].items()),
        "A source artifact changed during the replay.",
    )
    keys = {(r["seed"], r["condition"], r["round"], r["split"]) for r in rows}
    expected_points = len(cfg["seeds"]) * len(cfg["conditions"]) * (cfg["rounds"] + 1)
    require(len(keys) == len(rows) == expected_points * 3, "Replay coverage mismatch.")
    coverage = {}
    for split, (features, labels) in evaluation_sets(source).items():
        coverage[split] = {
            "samples_per_point": len(labels),
            "class_counts": torch.bincount(labels).tolist(),
            "features_sha256": _tensor_sha256(features),
            "labels_sha256": _tensor_sha256(labels),
            "points": expected_points,
            "prediction_evaluations": expected_points * len(labels),
            "all_samples_included": all(
                r["samples"] == len(labels) for r in rows if r["split"] == split
            ),
        }
    summary = {
        "protocol": protocol,
        "validation_lock": validation_lock,
        "coverage": coverage,
        "final_by_split": final_statistics(rows, cfg),
        "results": rows,
    }
    write_json(output_dir / "summary.json", summary)
    audit = {
        "passed": True,
        "source_files_unchanged_pre_post": True,
        "source_snapshots_verified": source["verified_snapshots"],
        "metric_rows": len(rows),
        "paired_historical_rows_reproduced": len(rows),
        "test_rounds_replayed": len(test),
        "test_predictions": sum(r["samples"] for r in test),
        "full_sample_coverage": all(c["all_samples_included"] for c in coverage.values()),
        "all_direct_messages_finite": all(r["raw_messages_all_finite"] for r in rows),
        "zero_messages_total_across_evaluations": sum(r["zero_tx_embeddings"] for r in rows),
        "paired_count_identity_holds": all(
            r["direct_receiver_correct"] - r["prototype_receiver_correct"]
            == r["paired_gain_correct"] - r["paired_loss_correct"]
            for r in rows
        ),
        "summary_sha256": file_hash(output_dir / "summary.json"),
        "metrics_sha256": file_hash(output_dir / "metrics.json"),
    }
    write_json(output_dir / "audit.json", audit)
    print(json.dumps(summary["final_by_split"]["test"], indent=2), flush=True)
    print(f"Completed direct-embedding paired replay: {output_dir}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--source-config", default="configs/drift/cifar10_blur.yaml")
    parser.add_argument("--fallback-seed", type=int, default=43)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    require(args.threads > 0, "Threads must be positive.")
    torch.set_num_threads(args.threads)
    run(args.source_dir, args.output_dir, args.source_config, args.fallback_seed)


if __name__ == "__main__":
    main()
