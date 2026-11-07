"""Fixed-grid test evaluation of saved learning trajectories; no additional training."""

from __future__ import annotations

import csv
import itertools
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from semantic_drift.codebook import _tensor_sha256
from semantic_drift.direct_embedding_cli import evaluation_sets, verify_sources
from semantic_drift.direct_noisy import image_embedding
from semantic_drift.drift_data import file_hash, write_json
from semantic_drift.local_drift import update_prototypes
from semantic_drift.realignment import cosine_decode, replace_prototypes, stream_seed
from semantic_drift.realignment_cli import channel

BASE = Path("outputs/cifar10-resnet18-pretrained-baseline")
OUT = BASE / "channel_surface_v1"
METHODS = ("off", "periodic_clean", "periodic_impaired")
SIGMAS = (0.1, 0.01)
ERASURES = tuple(i / 10 for i in range(11))
PAYLOADS = ("prototype", "raw", "unit")


def encode(head, x):
    return image_embedding(x, head["projection.0.weight"], head["projection.0.bias"])


def config(sigma, erasure):
    return dict(
        noise_enabled=True,
        noise_std=sigma,
        erasure_enabled=True,
        erasure_probability=erasure,
        alignment_period=5,
    )


def historical_rows():
    lookup = {}
    for dirname in ("noisy_realignment_v1", "direct_noisy_realignment_v1"):
        for row in json.loads((BASE / dirname / "test_metrics.json").read_text()):
            key = tuple(row[k] for k in ("seed", "condition", "round", "method"))
            lookup[(*key, row.get("payload", "prototype"))] = row
    return lookup


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    source = verify_sources(
        BASE / "drift_no_realignment_blur_v1", "configs/drift/cifar10_blur.yaml"
    )
    x, labels = evaluation_sets(source)["test"]
    assert len(labels) == 10000 and torch.bincount(labels).tolist() == [1000] * 10
    grid = tuple(itertools.product(SIGMAS, ERASURES))
    protocol = {
        "noise_standard_deviations": SIGMAS,
        "pre_erasure_noise_powers": [s * s for s in SIGMAS],
        "erasure_probabilities": ERASURES,
        "rounds": list(range(21)),
        "seeds": [42, 43, 44],
        "methods": METHODS,
        "payloads": PAYLOADS,
        "conditions": sorted({t["condition"] for t in source["trials"]}),
        "samples_per_point_per_seed": 10000,
        "split": "test",
        "class_counts": [1000] * 10,
        "selection": (
            "Descriptive fixed grid, recorded before scoring. No test-based selection. "
            "Previously used test set."
        ),
        "channel": (
            "y = mask * (message + sigma * standard_normal); mask keeps with "
            "probability 1-p. Noise then erasure, no rescaling."
        ),
        "alignment": (
            "After local updates at rounds 5,10,15,20, replace Rx prototypes in known "
            "class order and normalize. State persists. Intact updates clean; impaired "
            "updates use the SAME sigma and p as task channel, independent RNG stream. "
            "Zero update rows retain old Rx row."
        ),
        "task_fallback": (
            "All-zero received task messages use seeded uniform random class; no labels used."
        ),
        "rng": (
            "Previous stream_seed rule; same draws across methods/payloads/grid. Masks "
            "nested as p increases. Seeds vary learning and channel."
        ),
        "training": (
            "Reuse verified saved heads; no retraining. Corrected Rx books propagate "
            "through subsequent local EMA; Tx unchanged by alignment."
        ),
        "normalization": (
            "Prototype and unit-direct messages have unit norm; raw-direct messages "
            "retain embedding norm. Same absolute noise does not imply same SNR."
        ),
        "source_sha256": source["source_hashes"],
        "implementation_sha256": {
            str(p): file_hash(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("realignment.py"),
                Path(__file__).with_name("realignment_cli.py"),
                Path(__file__).with_name("local_drift.py"),
                Path(__file__).with_name("direct_noisy.py"),
            )
        },
        "torch_version": torch.__version__,
    }
    write_json(OUT / "protocol.json", protocol)
    write_json(OUT / "pre_scoring_lock.json", {"protocol_sha256": file_hash(OUT / "protocol.json")})
    old = historical_rows()
    rows, states, events = [], [], []
    anchors = 0
    initial_head = source["initial_head"].state_dict()
    initial_book = source["initial_book"]
    for trial in source["trials"]:
        seed, condition, saved = trial["seed"], trial["condition"], trial["saved"]
        side = saved["active_side"]
        books = {
            (sigma, p, method): initial_book.clone() for sigma, p in grid for method in METHODS
        }
        for snap in saved["snapshots"]:
            r = snap["round"]
            tx_head = snap["head"] if side == "tx" else initial_head
            tx_book = snap["codebook"] if side == "tx" else initial_book
            z = encode(tx_head, x)
            fallback = stream_seed(seed, r, "test", "fallback")
            tx_pred = cosine_decode(z, tx_book, fallback)
            messages = {
                "prototype": F.normalize(tx_book, dim=1)[tx_pred],
                "raw": z,
                "unit": F.normalize(z, dim=1),
            }
            if r and side == "rx":
                level = source["config"]["blur_sigmas"].index(snap["metadata"]["blur_sigma"])
                cache = source["caches"][f"local_blur_{level}"]
                window = snap["local_window_positions"]
                local = encode(snap["head"], cache["features"][window])
                local_labels = cache["labels"][window]
                books = {
                    k: update_prototypes(
                        v, local, local_labels, source["config"]["prototype_update_weight"]
                    )
                    for k, v in books.items()
                }
            for sigma, p in grid:
                cfg = config(sigma, p)
                for method in METHODS:
                    key = sigma, p, method
                    if method == "off":
                        expected = snap["codebook"] if side == "rx" else initial_book
                        assert torch.equal(books[key], expected)
                    if method != "off" and r > 0 and r % 5 == 0:
                        update, _ = channel(
                            F.normalize(tx_book, dim=1),
                            cfg,
                            seed,
                            r,
                            "alignment",
                            clean=method == "periodic_clean",
                        )
                        books[key], rejected = replace_prototypes(books[key], update)
                        events.append(
                            dict(
                                seed=seed,
                                condition=condition,
                                round=r,
                                method=method,
                                noise_std=sigma,
                                erasure=p,
                                rejected_zero_prototypes=rejected,
                            )
                        )
                    states.append(
                        dict(
                            seed=seed,
                            condition=condition,
                            round=r,
                            method=method,
                            noise_std=sigma,
                            erasure=p,
                            rx_book=books[key].clone(),
                        )
                    )
                for payload, sent in messages.items():
                    received, _ = channel(sent, cfg, seed, r, "test")
                    zeros = int((received == 0).all(1).sum())
                    for method in METHODS:
                        pred = cosine_decode(received, books[sigma, p, method], fallback)
                        correct = int((pred == labels).sum())
                        pred_hash = _tensor_sha256(pred)
                        row = dict(
                            seed=seed,
                            condition=condition,
                            round=r,
                            method=method,
                            payload=payload,
                            noise_std=sigma,
                            erasure=p,
                            samples=len(labels),
                            correct=correct,
                            accuracy=correct / len(labels),
                            zero_task_messages=zeros,
                            predictions_sha256=pred_hash,
                            rx_book_sha256=_tensor_sha256(books[sigma, p, method]),
                        )
                        rows.append(row)
                        if sigma == 0.1 and p == 0.7:
                            ref = old[seed, condition, r, method, payload]
                            assert (
                                correct == ref["correct"] and pred_hash == ref["predictions_sha256"]
                            )
                            assert row["rx_book_sha256"] == ref["rx_book_sha256"]
                            anchors += 1
            if r % 5 == 0:
                print(
                    f"{condition} seed={seed} round={r}: {len(rows):,} rows; anchors={anchors}",
                    flush=True,
                )
        with (OUT / "metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    assert len(rows) == 62370 and anchors == 2835
    torch.save(states, OUT / "receiver_books.pt")
    write_json(OUT / "events.json", events)
    groups = {}
    for row in rows:
        key = tuple(
            row[k] for k in ("condition", "round", "method", "payload", "noise_std", "erasure")
        )
        groups.setdefault(key, []).append(row["accuracy"] * 100)
    summary = []
    for key, values in groups.items():
        assert len(values) == 3
        summary.append(
            dict(
                zip(
                    ("condition", "round", "method", "payload", "noise_std", "erasure"),
                    key,
                    strict=True,
                )
            )
            | dict(
                mean_accuracy_percent=statistics.mean(values),
                sample_sd_pp=statistics.stdev(values),
                seeds=3,
            )
        )
    write_json(OUT / "summary.json", summary)
    write_json(
        OUT / "run_complete.json",
        {
            "rows": len(rows),
            "image_evaluations": sum(r["samples"] for r in rows),
            "distinct_test_images": len(labels),
            "previous_anchor_rows_exact": anchors,
            "protocol_sha256": file_hash(OUT / "protocol.json"),
            "metrics_sha256": file_hash(OUT / "metrics.csv"),
            "summary_sha256": file_hash(OUT / "summary.json"),
            "books_sha256": file_hash(OUT / "receiver_books.pt"),
        },
    )
    print(f"COMPLETE: {len(rows):,} rows, {anchors} exact historical matches", flush=True)


if __name__ == "__main__":
    run()
