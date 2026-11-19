"""Independent numerical replay of Experiment 2; never modifies older experiments."""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "outputs/cifar10-resnet18-pretrained-baseline/drift_metric_comparison_v1"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def encode(state, features):
    return F.linear(features, state["projection.0.weight"], state["projection.0.bias"]).clamp_min(0)


def hist(pred):
    a = np.bincount(pred, minlength=10).astype(float) + 1
    return a / a.sum()


def divergence(p, q):
    return max(0.0, float(np.sum(p * np.log(p / q))))


def close(a, b, atol=2e-8):
    if a is None or b is None:
        assert a is b, (a, b)
    else:
        assert math.isclose(float(a), float(b), abs_tol=atol, rel_tol=atol), (a, b)


def ranks(a):
    a = np.asarray(a)
    return 1 + (a[:, None] > a[None, :]).sum(1) + ((a[:, None] == a[None, :]).sum(1) - 1) / 2


def corr(x, y, ranked=False):
    if np.ptp(x) < 1e-14 or np.ptp(y) < 1e-14:
        return None
    x, y = (ranks(x), ranks(y)) if ranked else (np.array(x), np.array(y))
    a, b = x - np.mean(x), y - np.mean(y)
    return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))


def counts(rows, m, t):
    truth = np.array([r["degraded"] for r in rows])
    alarm = np.array([r[m] > t for r in rows])
    tp, fp = int(np.sum(truth & alarm)), int(np.sum(~truth & alarm))
    fn, tn = int(np.sum(truth & ~alarm)), int(np.sum(~truth & ~alarm))
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        false_alarm_rate=fp / (fp + tn) if fp + tn else None,
        missed_detection_rate=fn / (fn + tp) if fn + tp else None,
        true_positive_rate=tp / (tp + fn) if tp + fn else None,
    )


def delays(rows, m, t):
    episodes = []
    for cond, seed in sorted({(r["condition"], r["seed"]) for r in rows}):
        selected = sorted(
            [r for r in rows if r["condition"] == cond and r["seed"] == seed],
            key=lambda r: r["round"],
        )
        positive = [r for r in selected if r["degraded"]]
        if not positive:
            continue
        onset = positive[0]["round"]
        alarms = [r["round"] for r in positive if r[m] > t]
        first = min(alarms) if alarms else None
        episodes.append(
            dict(
                condition=cond,
                seed=seed,
                onset=onset,
                detection=first,
                delay=first - onset if first is not None else None,
                pre_onset_alarm_rounds=sum(r["round"] < onset and r[m] > t for r in selected),
            )
        )
    finite = [e["delay"] for e in episodes if e["delay"] is not None]
    return dict(
        eligible_episodes=len(episodes),
        detected_episodes=len(finite),
        mean_detected_delay=float(np.mean(finite)) if finite else None,
        episodes=episodes,
    )


def check_evaluation(rows, metric, threshold, result):
    assert len(rows) == result["observations"]
    x, y = [r[metric] for r in rows], [r["task_error"] for r in rows]
    close(corr(x, y), result["pearson"])
    close(corr(x, y, True), result["spearman"])
    positives = [r[metric] for r in rows if r["degraded"]]
    negatives = [r[metric] for r in rows if not r["degraded"]]
    auc = None
    if positives and negatives:
        difference = np.array(positives)[:, None] - np.array(negatives)[None, :]
        auc = float(np.mean(difference > 0) + 0.5 * np.mean(difference == 0))
    close(auc, result["auroc"])
    for name, value in counts(rows, metric, threshold).items():
        close(value, result[name])
    assert delays(rows, metric, threshold) == result["delay"]


@torch.inference_mode()
def replay(output, protocol, rows):
    cfg = protocol["config"]
    old_cfg = read(Path(cfg["source_dir"]) / "protocol.json")["config"]
    source = Path(cfg["source_dir"])
    identity = read(Path(old_cfg["cache_dir"]) / "identity.json")
    cache = {
        s: torch.load(Path(old_cfg["cache_dir"]) / f"{s}.pt", weights_only=True)
        for s in ("validation", "test")
    }
    positions = identity["partitions"]["evaluation_positions"]
    sets = {
        "validation": (
            cache["validation"]["features"][positions["validation"]],
            cache["validation"]["labels"][positions["validation"]],
        ),
        "test": (cache["test"]["features"], cache["test"]["labels"]),
    }
    probes = cache["validation"]["features"][positions["probe"]]
    initial = torch.load(old_cfg["checkpoint"], map_location="cpu", weights_only=False)[
        "model_state"
    ]
    first = torch.load(source / "no_update_seed_42/trajectory.pt", weights_only=True)
    book = first["snapshots"][0]["codebook"]
    lookup = {(r["condition"], r["seed"], r["round"], r["split"], r["payload"]): r for r in rows}
    assert len(lookup) == len(rows) == 1260
    reference_pred = (unit(encode(initial, sets["validation"][0])) @ unit(book).T).argmax(1)
    reference = hist(reference_pred.numpy())
    np.testing.assert_allclose(
        reference, read(output / "validation_selection.json")["reference_histogram"], atol=1e-15
    )
    direct_rows = read(
        "outputs/cifar10-resnet18-pretrained-baseline/direct_embedding_blur_v1/metrics.json"
    )
    old_direct = {(r["condition"], r["seed"], r["round"], r["split"]): r for r in direct_rows}
    old_rows = read(source / "summary.json")["results"]
    old_map = {(r["condition"], r["seed"], r["round"], r["split"]): r for r in old_rows}
    for condition in old_cfg["conditions"]:
        for seed in cfg["seeds"]:
            trial = torch.load(source / f"{condition}_seed_{seed}/trajectory.pt", weights_only=True)
            for snap in trial["snapshots"]:
                tx_active = condition.startswith("tx_")
                tx, rx = (snap["head"], initial) if tx_active else (initial, snap["head"])
                tb, rb = (snap["codebook"], book) if tx_active else (book, snap["codebook"])
                px, py = encode(tx, probes), encode(rx, probes)
                x, y = px.numpy().astype(float), py.numpy().astype(float)
                a, b = unit(tb.double()).numpy(), unit(rb.double()).numpy()
                xc, yc = x - x.mean(0), y - y.mean(0)
                cka = np.square(xc.T @ yc).sum() / (
                    np.linalg.norm(xc.T @ xc) * np.linalg.norm(yc.T @ yc)
                )
                u, _, v = np.linalg.svd(x.T @ y)
                procrustes = np.linalg.norm(x @ (u @ v) - y) / np.sqrt(len(x))
                ptx, prx = (unit(px) @ unit(tb).T).argmax(1), (unit(py) @ unit(rb).T).argmax(1)
                diagnostics = dict(
                    prototype_cosine=float(np.mean(1 - np.sum(a * b, 1))),
                    prototype_l2=float(np.linalg.norm(a - b, axis=1).mean()),
                    procrustes=procrustes,
                    cka_distance=1 - cka,
                    probe_kl=divergence(hist(ptx.numpy()), hist(prx.numpy())),
                    probe_disagreement=float((ptx != prx).double().mean()),
                )
                for split, (features, labels) in sets.items():
                    z = encode(tx, features)
                    tx_prediction = (unit(z) @ unit(tb).T).argmax(1)
                    baseline = (unit(encode(initial, features)) @ unit(book).T).argmax(1)
                    for payload in cfg["payloads"]:
                        r = lookup[condition, seed, snap["round"], split, payload]
                        message = unit(tb)[tx_prediction] if payload == "prototype" else unit(z)
                        scores = message @ unit(rb).T
                        prediction = scores.argmax(1)
                        assert (
                            hashlib.sha256(prediction.numpy().tobytes()).hexdigest()
                            == r["predictions_sha256"]
                        )
                        correct = int((prediction == labels).sum())
                        assert r["correct"] == correct
                        assert r["baseline_correct"] == int((baseline == labels).sum())
                        assert (
                            r["samples"]
                            == len(labels)
                            == (3500 if split == "validation" else 10000)
                        )
                        assert r["degraded"] == (
                            (r["baseline_correct"] - correct) * 100
                            >= len(labels) * cfg["degradation_pp"]
                        )
                        close(r["accuracy"], correct / len(labels))
                        close(r["task_error"], 1 - correct / len(labels))
                        close(
                            r["degradation_pp"],
                            100 * (r["baseline_correct"] - correct) / len(labels),
                        )
                        assert r["tx_correct"] == int((tx_prediction == labels).sum())
                        close(r["tx_accuracy"], r["tx_correct"] / len(labels))
                        old_key = condition, seed, snap["round"], split
                        if payload == "direct":
                            assert correct == old_direct[old_key]["direct_receiver_correct"]
                        else:
                            assert correct == old_map[old_key]["receiver_correct"]
                            assert r["mismatch_added_errors"] == int(
                                ((tx_prediction == labels) & (prediction != labels)).sum()
                            )
                            assert r["mismatch_rescued_errors"] == int(
                                ((tx_prediction != labels) & (prediction == labels)).sum()
                            )
                        for name, value in diagnostics.items():
                            close(value, r[name], atol=2e-7)
                        s = scores.numpy().astype(float)
                        exp = np.exp(s - s.max(1, keepdims=True))
                        probs = exp / exp.sum(1, keepdims=True)
                        best = np.sort(s, axis=1)[:, -2:]
                        close(1 - probs.max(1).mean(), r["confidence_risk"])
                        close(1 - (best[:, 1] - best[:, 0]).mean(), r["margin_risk"])
                        close(1 - best[:, 1].mean(), r["reconstruction_risk"])
                        close(divergence(hist(prediction.numpy()), reference), r["usage_kl"])
                        close(
                            float(-np.log(probs[np.arange(len(labels)), labels.numpy()]).mean()),
                            r["cross_entropy"],
                        )
            print(f"Independent replay: {condition} seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT)
    args = parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(4)
    output = Path(args.output)
    protocol, lock, summary = (
        read(output / f"{n}.json") for n in ("protocol", "validation_selection", "summary")
    )
    for p, expected in {**protocol["source_sha256"], **protocol["implementation_sha256"]}.items():
        assert sha(p) == expected, p
    assert sha(output / "protocol.json") == lock["protocol_sha256"] == summary["protocol_sha256"]
    assert sha(output / "validation_selection.json") == summary["validation_lock_sha256"]
    assert sha(output / "validation_metrics.json") == lock["validation_sha256"]
    assert sha(output / "metrics.json") == summary["metrics_sha256"]
    rows = read(output / "metrics.json")
    assert [r for r in rows if r["split"] == "validation"] == read(
        output / "validation_metrics.json"
    )
    replay(output, protocol, rows)
    definitions = summary["metric_definitions"]
    cfg = protocol["config"]
    for payload in cfg["payloads"]:
        val = [
            r
            for r in rows
            if r["payload"] == payload and r["split"] == "validation" and r["round"] > 0
        ]
        for metric in definitions:
            selected = lock["selection"][payload]["metrics"][metric]
            grid = [-1e30, *sorted({r[metric] for r in val}), 1e30]
            assert grid == selected["grid"]
            candidates = [{"threshold": t, **counts(val, metric, t)} for t in grid]
            allowed = [
                c
                for c in candidates
                if c["false_alarm_rate"] <= cfg["validation_max_false_alarm_rate"]
            ]
            best = sorted(
                allowed,
                key=lambda c: (-c["true_positive_rate"], c["false_alarm_rate"], -c["threshold"]),
            )[0]
            for k, v in best.items():
                close(v, selected[k])
            assert selected["delay"] == delays(val, metric, best["threshold"])
            check_evaluation(val, metric, best["threshold"], selected["evaluation"])
            for split in ("validation", "test"):
                chosen = [
                    r
                    for r in rows
                    if r["payload"] == payload and r["split"] == split and r["round"] > 0
                ]
                result = summary["results"][payload][split][metric]
                check_evaluation(chosen, metric, best["threshold"], result)
                for seed, value in result["per_seed"].items():
                    check_evaluation(
                        [r for r in chosen if r["seed"] == int(seed)],
                        metric,
                        best["threshold"],
                        value,
                    )
                for cond, value in result["per_condition"].items():
                    check_evaluation(
                        [r for r in chosen if r["condition"] == cond],
                        metric,
                        best["threshold"],
                        value,
                    )
        for group in ("diagnostic", "observable"):
            names = [m for m in definitions if definitions[m][1] == group]
            values = lock["selection"][payload]["metrics"]
            ranked = sorted(
                names,
                key=lambda m: (
                    -(
                        values[m]["evaluation"]["spearman"]
                        if values[m]["evaluation"]["spearman"] is not None
                        else -2
                    )
                ),
            )
            det = sorted(
                names,
                key=lambda m: (
                    -values[m]["true_positive_rate"],
                    values[m]["false_alarm_rate"],
                    -(
                        values[m]["evaluation"]["spearman"]
                        if values[m]["evaluation"]["spearman"] is not None
                        else -2
                    ),
                ),
            )
            assert summary["rankings"][payload][group] == {
                "best_correlation": ranked[0],
                "best_detector": det[0],
            }
    curves = list(csv.DictReader((output / "threshold_curves.csv").open()))
    for c in curves:
        chosen = [
            r
            for r in rows
            if r["payload"] == c["payload"] and r["split"] == c["split"] and r["round"] > 0
        ]
        t = float(c["threshold"])
        assert t in lock["selection"][c["payload"]]["metrics"][c["metric"]]["grid"]
        expected = {**counts(chosen, c["metric"], t), **delays(chosen, c["metric"], t)}
        for k, v in expected.items():
            if k != "episodes":
                close(None if c[k] == "" else float(c[k]), v)
    csv_data = list(csv.DictReader((output / "metrics.csv").open()))
    assert len(csv_data) == len(rows)
    for a, b in zip(csv_data, rows, strict=True):
        for k, v in b.items():
            assert a[k] == ("" if v is None else str(v)), (k, a[k], v)
    audit = {
        "passed": True,
        "independently_replayed_rows": len(rows),
        "threshold_curve_rows": len(curves),
        "all_thresholds_selected_from_validation_only": True,
        "historical_prototype_and_direct_accuracy_counts_match": True,
        "summary_sha256": sha(output / "summary.json"),
        "metrics_sha256": sha(output / "metrics.json"),
        "verifier_sha256": sha(__file__),
        "checks": "All source hashes, all 1260 accuracy/metric rows, all validation threshold choices, pooled/per-seed/per-condition statistics, AUROC via pairwise ranking, all delay episodes, all threshold-curve rows, CSV/JSON agreement",
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
