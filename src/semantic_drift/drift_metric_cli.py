"""Replay saved trajectories, freeze validation choices, then evaluate Experiment 2."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from semantic_drift import direct_embedding_cli as historical
from semantic_drift.codebook import _tensor_sha256
from semantic_drift.drift_data import file_hash
from semantic_drift.drift_metrics import (
    METRICS,
    confusion,
    delay,
    diagnostics,
    evaluate_metric,
    histogram,
    observable_metrics,
    select_threshold,
)

ROOT = Path(__file__).resolve().parents[2]
RECORDED_ROOT = Path("/Users/nafas/Desktop/project semantic/project")
DEFAULT_CONFIG = "configs/detection/experiment2_v1.json"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def relative(path):
    p = Path(path)
    if p.is_absolute():
        p = p.relative_to(RECORDED_ROOT) if p.is_relative_to(RECORDED_ROOT) else p.relative_to(ROOT)
    return str(p)


def verified_source(config):
    original = historical.file_hash
    historical.file_hash = lambda p: original(ROOT / relative(p))
    try:
        result = historical.verify_sources(config["source_dir"], config["source_config"])
    finally:
        historical.file_hash = original
    result["source_hashes"] = {relative(k): v for k, v in result["source_hashes"].items()}
    return result


def csv_rows(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def score(source, split, config, references):
    sets = historical.evaluation_sets(source)
    features, labels = sets[split]
    probes = sets["probe"][0]
    initial, initial_book = source["initial_head"], source["initial_book"]
    initial_z = initial.encode(features)
    initial_probe = initial.encode(probes)
    base_predictions = (F.normalize(initial_z, dim=1) @ F.normalize(initial_book, dim=1).T).argmax(
        1
    )
    base_correct = int((base_predictions == labels).sum())
    rows = []
    for trial in source["trials"]:
        saved, seed, condition = trial["saved"], trial["seed"], trial["condition"]
        for snap in saved["snapshots"]:
            active = copy.deepcopy(initial)
            active.load_state_dict(snap["head"])
            is_tx = saved["active_side"] == "tx"
            tx_z = active.encode(features) if is_tx else initial_z
            active_probe = active.encode(probes)
            tx_probe, rx_probe = (
                (active_probe, initial_probe) if is_tx else (initial_probe, active_probe)
            )
            tx_book, rx_book = (
                (snap["codebook"], initial_book) if is_tx else (initial_book, snap["codebook"])
            )
            diag = diagnostics(
                tx_probe, rx_probe, tx_book, rx_book, config["histogram_pseudocount"]
            )
            tx_unit, rx_unit = F.normalize(tx_book, dim=1), F.normalize(rx_book, dim=1)
            tx_pred = (F.normalize(tx_z, dim=1) @ tx_unit.T).argmax(1)
            for payload in config["payloads"]:
                sent = tx_unit[tx_pred] if payload == "prototype" else F.normalize(tx_z, dim=1)
                scores = sent @ rx_unit.T
                pred = scores.argmax(1)
                correct = int((pred == labels).sum())
                if payload == "prototype":
                    old = source["source_rows"][seed, condition, snap["round"], split]
                    if (
                        correct != old["receiver_correct"]
                        or int((tx_pred == labels).sum()) != old["transmitter_correct"]
                    ):
                        raise ValueError("Historical prototype prediction counts changed")
                row = {
                    "payload": payload,
                    "split": split,
                    "condition": condition,
                    "seed": seed,
                    "round": snap["round"],
                    "samples": len(labels),
                    "correct": correct,
                    "accuracy": correct / len(labels),
                    "baseline_correct": base_correct,
                    "degradation_pp": 100 * (base_correct - correct) / len(labels),
                    "degraded": 100 * (base_correct - correct)
                    >= config["degradation_pp"] * len(labels),
                    "task_error": 1 - correct / len(labels),
                    "cross_entropy": float(
                        F.cross_entropy(scores.double() / config["softmax_temperature"], labels)
                    ),
                    "tx_correct": int((tx_pred == labels).sum()),
                    "tx_accuracy": float((tx_pred == labels).double().mean()),
                    "mismatch_added_errors": int(((tx_pred == labels) & (pred != labels)).sum())
                    if payload == "prototype"
                    else None,
                    "mismatch_rescued_errors": int(((tx_pred != labels) & (pred == labels)).sum())
                    if payload == "prototype"
                    else None,
                    "predictions_sha256": _tensor_sha256(pred),
                    **diag,
                    **observable_metrics(
                        scores,
                        references[payload],
                        config["softmax_temperature"],
                        config["histogram_pseudocount"],
                    ),
                }
                if (tx_z == 0).all(1).any():
                    raise ValueError(
                        "Unexpected zero embedding; requires a new explicit fallback protocol"
                    )
                rows.append(row)
        print(f"{split}: {condition} seed {seed}", flush=True)
    return rows


def calibrate(rows, config):
    result = {}
    for payload in config["payloads"]:
        chosen = [r for r in rows if r["payload"] == payload and r["round"] > 0]
        metrics = {}
        for metric in METRICS:
            calibration = select_threshold(
                chosen, metric, config["validation_max_false_alarm_rate"]
            )
            metrics[metric] = {
                **calibration,
                "evaluation": evaluate_metric(chosen, metric, calibration["threshold"]),
            }
        rankings = {}
        for group in ("diagnostic", "observable"):
            names = [m for m in METRICS if METRICS[m][1] == group]

            def rho(m, metric_results=metrics):
                value = metric_results[m]["evaluation"]["spearman"]
                return -2.0 if value is None else value

            rankings[group] = {
                "best_correlation": max(names, key=rho),
                "best_detector": max(
                    names,
                    key=lambda m: (
                        metrics[m]["true_positive_rate"],
                        -metrics[m]["false_alarm_rate"],
                        rho(m),
                    ),
                ),
            }
        result[payload] = {"metrics": metrics, "rankings": rankings}
    return result


def summarize(rows, selection, config):
    result, curves = {}, []
    for payload in config["payloads"]:
        result[payload] = {}
        for split in ("validation", "test"):
            chosen = [
                r
                for r in rows
                if r["payload"] == payload and r["split"] == split and r["round"] > 0
            ]
            metrics = {}
            for metric in METRICS:
                threshold = selection[payload]["metrics"][metric]["threshold"]
                evaluation = evaluate_metric(chosen, metric, threshold)
                evaluation["per_seed"] = {
                    str(seed): evaluate_metric(
                        [r for r in chosen if r["seed"] == seed], metric, threshold
                    )
                    for seed in config["seeds"]
                }
                evaluation["per_condition"] = {
                    condition: evaluate_metric(
                        [r for r in chosen if r["condition"] == condition], metric, threshold
                    )
                    for condition in sorted({r["condition"] for r in chosen})
                }
                metrics[metric] = evaluation
                for value in selection[payload]["metrics"][metric]["grid"]:
                    delays = delay(chosen, metric, value)
                    curves.append(
                        {
                            "payload": payload,
                            "split": split,
                            "metric": metric,
                            "threshold": value,
                            **confusion(
                                [r[metric] for r in chosen], [r["degraded"] for r in chosen], value
                            ),
                            **{k: v for k, v in delays.items() if k != "episodes"},
                        }
                    )
            result[payload][split] = metrics
    return result, curves


def validate_config(config):
    """This phase is a fixed clean-channel comparison, not a channel sweep."""
    if (
        config["channel_noise_std"] != 0
        or config["channel_erasure_probability"] != 0
        or config["realignment"]
    ):
        raise ValueError("Experiment 2 requires noise, erasure and realignment to be off")
    if config["payloads"] != ["prototype", "direct"]:
        raise ValueError("The recorded comparison requires prototype and direct payloads")
    if config["softmax_temperature"] <= 0 or config["histogram_pseudocount"] <= 0:
        raise ValueError("Temperature and histogram pseudocount must be positive")
    if not 0 <= config["validation_max_false_alarm_rate"] < 1:
        raise ValueError("Invalid validation false-alarm constraint")
    if not 0 < config["degradation_pp"] <= 100:
        raise ValueError("Invalid percentage-point degradation boundary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument(
        "--output", help="New directory only; existing results are never overwritten"
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    config = read(args.config)
    validate_config(config)
    output = Path(args.output or config["output_dir"])
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    start = time.perf_counter()
    source = verified_source(config)
    if (
        source["config"]["seeds"] != config["seeds"]
        or source["config"]["rounds"] != config["rounds"]
    ):
        raise ValueError("Source seed/round configuration changed")
    output.mkdir(parents=True)
    implementation = [
        "src/semantic_drift/drift_metrics.py",
        "src/semantic_drift/drift_metric_cli.py",
        "docs/experiment2_protocol.md",
        args.config,
    ]
    protocol = {
        "created_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "source_sha256": source["source_hashes"],
        "implementation_sha256": {p: file_hash(p) for p in implementation},
        "torch_version": torch.__version__,
        "threads": 4,
        "source_snapshots_verified": source["verified_snapshots"],
    }
    write(output / "protocol.json", protocol)
    val_features = historical.evaluation_sets(source)["validation"][0]
    with torch.inference_mode():
        z = F.normalize(source["initial_head"].encode(val_features), dim=1)
        pred = (z @ F.normalize(source["initial_book"], dim=1).T).argmax(1)
        reference = histogram(pred, config["histogram_pseudocount"])
    references = {payload: reference for payload in config["payloads"]}
    validation = score(source, "validation", config, references)
    write(output / "validation_metrics.json", validation)
    selection = calibrate(validation, config)
    lock = {
        "locked_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": file_hash(output / "protocol.json"),
        "validation_sha256": file_hash(output / "validation_metrics.json"),
        "reference_histogram": reference.tolist(),
        "selection": selection,
    }
    write(output / "validation_selection.json", lock)
    lock_hash = file_hash(output / "validation_selection.json")
    print("Validation thresholds locked. Starting test scoring.", flush=True)
    test = score(source, "test", config, references)
    rows = validation + test
    write(output / "metrics.json", rows)
    csv_rows(output / "metrics.csv", rows)
    results, curves = summarize(rows, selection, config)
    csv_rows(output / "threshold_curves.csv", curves)
    if file_hash(output / "validation_selection.json") != lock_hash:
        raise RuntimeError("Validation selection changed during test scoring")
    summary = {
        "protocol_sha256": file_hash(output / "protocol.json"),
        "validation_lock_sha256": lock_hash,
        "metrics_sha256": file_hash(output / "metrics.json"),
        "rows": len(rows),
        "metric_definitions": METRICS,
        "results": results,
        "rankings": {p: selection[p]["rankings"] for p in config["payloads"]},
        "elapsed_seconds": time.perf_counter() - start,
    }
    write(output / "summary.json", summary)
    print(
        f"Saved {len(rows)} rows to {output}; {summary['elapsed_seconds']:.1f} seconds", flush=True
    )


if __name__ == "__main__":
    main()
