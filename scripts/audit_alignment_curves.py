"""Targeted audit of endpoint labels, periodic states, and sawtooth recovery.

Read-only with respect to original experiments. The fixed-channel diagnostic
is a separate counterfactual check, never a replacement for reported metrics.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from build_noisy_realignment_report import CONDITIONS, METHODS, draw

from semantic_drift.direct_embedding_cli import evaluation_sets, verify_sources
from semantic_drift.drift_data import file_hash

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/cifar10-resnet18-pretrained-baseline"
OUTPUT = ROOT / "results/alignment_curve_review_2026-11-03.json"


def read(path):
    return json.loads(path.read_text())


def norm(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def predictions(x, book):
    assert (x != 0).any(1).all()
    return (norm(x) @ norm(book).T).argmax(1)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    old_dir, direct_dir = BASE / "noisy_realignment_v1", BASE / "direct_noisy_realignment_v1"
    old, direct = read(old_dir / "summary.json"), read(direct_dir / "summary.json")
    for directory in (old_dir, direct_dir):
        audit = read(directory / "audit.json")
        assert audit["passed"]
        assert file_hash(directory / "summary.json") == audit["summary_sha256"]
    cfg = old["protocol"]["config"]
    states = torch.load(old_dir / "receiver_states.pt", map_location="cpu", weights_only=True)
    indexed = {(s["seed"], s["condition"], s["round"], s["method"]): s for s in states}
    persisted, rx_updates, identical_tx, equal_at_exchange = 0, 0, 0, 0
    for s in states:
        seed, c, r, m = (s[k] for k in ("seed", "condition", "round", "method"))
        side = "none" if c == "no_update" else c.split("_")[0]
        assert s["side"] == side
        if r:
            previous = indexed[seed, c, r - 1, m]
            if side != "rx":
                assert torch.equal(s["rx_book_before"], previous["rx_book"])
                persisted += 1
            else:
                assert not torch.equal(s["rx_book_before"], previous["rx_book"])
                rx_updates += 1
            if side != "tx":
                assert all(torch.equal(v, previous["tx_head"][k]) for k, v in s["tx_head"].items())
                assert torch.equal(s["tx_book"], previous["tx_book"])
                identical_tx += 1
        if m == "periodic_clean" and s["event"]:
            assert torch.allclose(norm(s["tx_book"]), s["rx_book"], atol=1e-6, rtol=0)
            equal_at_exchange += 1
    rows_by_payload = {
        "prototype": [r for r in old["results"] if r["split"] == "test"],
        **{
            p: [r for r in direct["results"] if r["split"] == "test" and r["payload"] == p]
            for p in ("raw", "unit")
        },
    }
    curves, figure_points = [], 0
    for payload, rows in rows_by_payload.items():
        conditions = CONDITIONS[1:] if payload == "prototype" else ("tx_only_blur", "rx_only_blur")
        for condition in conditions:
            fig, ax = plt.subplots()
            draw(ax, rows, condition)
            for line, method in zip(ax.lines[:3], METHODS, strict=True):
                expected = []
                for r in range(21):
                    selected = [
                        v
                        for v in rows
                        if v["condition"] == condition and v["round"] == r and v["method"] == method
                    ]
                    assert sorted(v["seed"] for v in selected) == [42, 43, 44]
                    assert all(v["samples"] == 10000 for v in selected)
                    mean = statistics.mean(100 * v["correct"] / v["samples"] for v in selected)
                    expected.append(mean)
                    curves.append(
                        {
                            "payload": payload,
                            "condition": condition,
                            "method": method,
                            "round": r,
                            "mean_accuracy": mean,
                            "pre_alignment_mean_accuracy": statistics.mean(
                                v["pre_alignment_correct"] / 100 for v in selected
                            ),
                            "instant_change_pp": statistics.mean(
                                v["instant_alignment_change_pp"] for v in selected
                            ),
                            "per_seed": {v["seed"]: v["accuracy"] * 100 for v in selected},
                        }
                    )
                assert list(line.get_xdata()) == list(range(21))
                assert (
                    max(abs(float(a) - b) for a, b in zip(line.get_ydata(), expected, strict=True))
                    < 1e-10
                )
                figure_points += 21
            plt.close(fig)
    # Fix the *whole received task batch*, so only the decoder codebook changes.
    source = verify_sources(cfg["source_dir"], cfg["source_config"])
    features, labels = evaluation_sets(source)["test"]
    fixed_rows = []
    for seed in (42, 43, 44):
        reference = indexed[seed, "rx_only_blur", 5, "periodic_impaired"]
        head = reference["tx_head"]
        z = F.relu(F.linear(features, head["projection.0.weight"], head["projection.0.bias"]))
        tx_book = reference["tx_book"]
        payloads = {"prototype": norm(tx_book)[predictions(z, tx_book)], "raw": z, "unit": norm(z)}
        for payload, sent in payloads.items():
            base_seed = seed * 1_000_000 + 5 * 100 + 10
            noise = torch.randn(sent.shape, generator=torch.Generator().manual_seed(base_seed))
            keep = (
                torch.rand(sent.shape, generator=torch.Generator().manual_seed(base_seed + 1))
                >= 0.7
            )
            received = (sent + 0.1 * noise) * keep
            for condition in ("tx_only_blur", "rx_only_blur", "rx_only_clean"):
                for r in range(5, 11):
                    s = indexed[seed, condition, r, "periodic_impaired"]
                    # For Tx-only this intentionally freezes task inputs too: it tests
                    # whether the receiver book itself recovers between exchanges.
                    accuracy = (
                        100
                        * int((predictions(received, s["rx_book"]) == labels).sum())
                        / len(labels)
                    )
                    fixed_rows.append(
                        {
                            "payload": payload,
                            "condition": condition,
                            "seed": seed,
                            "round": r,
                            "accuracy": accuracy,
                        }
                    )
    fixed_means = []
    for payload in payloads:
        for condition in ("tx_only_blur", "rx_only_blur", "rx_only_clean"):
            values = []
            for r in range(5, 11):
                values.append(
                    statistics.mean(
                        v["accuracy"]
                        for v in fixed_rows
                        if v["payload"] == payload
                        and v["condition"] == condition
                        and v["round"] == r
                    )
                )
            if condition == "tx_only_blur":
                assert len(set(values[:5])) == 1
            else:
                assert all(b > a for a, b in zip(values[:4], values[1:5], strict=True))
            fixed_means.append(
                {
                    "payload": payload,
                    "condition": condition,
                    "rounds": list(range(5, 11)),
                    "accuracy": values,
                }
            )
    result = {
        "scope": (
            "Two named page-3 figures; raw result replay is separately recorded in original audits."
        ),
        "endpoint_labels_match_saved_active_side": True,
        "figure_panels": 8,
        "plotted_mean_points_checked": figure_points,
        "no_local_rx_update_checks": persisted,
        "local_rx_update_checks": rx_updates,
        "fixed_tx_checks": identical_tx,
        "intact_alignment_book_equality_checks": equal_at_exchange,
        "recorded_curves": curves,
        "fixed_task_batch_diagnostic": {
            "purpose": "Hold received task tensors constant; change receiver codebook only.",
            "not_original_report_results": True,
            "rows": fixed_rows,
            "means": fixed_means,
        },
        "sources": {
            str(d / "summary.json"): file_hash(d / "summary.json") for d in (old_dir, direct_dir)
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("recorded_curves", "fixed_task_batch_diagnostic", "sources")
            },
            indent=2,
        )
    )
    print(json.dumps(fixed_means, indent=2))


if __name__ == "__main__":
    main()
