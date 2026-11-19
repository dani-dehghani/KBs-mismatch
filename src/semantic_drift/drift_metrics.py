"""Experiment 2 math: diagnostic distances and validation-calibrated alarms."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

METRICS = {
    "prototype_cosine": ("Prototype cosine", "diagnostic"),
    "prototype_l2": ("Prototype L2", "diagnostic"),
    "procrustes": ("Procrustes RMS", "diagnostic"),
    "cka_distance": ("1 - CKA", "diagnostic"),
    "probe_kl": ("Probe class KL", "diagnostic"),
    "probe_disagreement": ("Probe disagreement", "diagnostic"),
    "confidence_risk": ("1 - confidence", "observable"),
    "margin_risk": ("1 - cosine margin", "observable"),
    "reconstruction_risk": ("1 - best cosine", "observable"),
    "usage_kl": ("Rx usage KL", "observable"),
}


def histogram(predictions, pseudocount=1.0, classes=10):
    counts = torch.bincount(predictions, minlength=classes).double() + pseudocount
    return counts / counts.sum()


def kl(p, q):
    return float((p * (p.log() - q.log())).sum().clamp_min(0))


@torch.inference_mode()
def diagnostics(tx_z, rx_z, tx_book, rx_book, pseudocount=1.0):
    a, b = F.normalize(tx_book.double(), dim=1), F.normalize(rx_book.double(), dim=1)
    x, y = tx_z.double(), rx_z.double()
    u, _, vh = torch.linalg.svd(x.T @ y)
    residual = float(torch.linalg.vector_norm(x @ (u @ vh) - y) / math.sqrt(len(x)))
    xc, yc = x - x.mean(0), y - y.mean(0)
    denom = torch.linalg.vector_norm(xc.T @ xc) * torch.linalg.vector_norm(yc.T @ yc)
    if denom == 0:
        raise ValueError("CKA is undefined for constant probe embeddings")
    cka = float(((xc.T @ yc).square().sum() / denom).clamp(0, 1))
    # Use historical float32 decoding, double precision only for diagnostic geometry.
    tx_pred = (F.normalize(tx_z, dim=1) @ F.normalize(tx_book, dim=1).T).argmax(1)
    rx_pred = (F.normalize(rx_z, dim=1) @ F.normalize(rx_book, dim=1).T).argmax(1)
    same_books, same_z = torch.equal(tx_book, rx_book), torch.equal(tx_z, rx_z)
    return {
        "prototype_cosine": 0.0 if same_books else float((1 - (a * b).sum(1)).mean()),
        "prototype_l2": float(torch.linalg.vector_norm(a - b, dim=1).mean()),
        "procrustes": 0.0 if same_z else residual,
        "cka_distance": 0.0 if same_z else 1 - cka,
        "probe_kl": kl(histogram(tx_pred, pseudocount), histogram(rx_pred, pseudocount)),
        "probe_disagreement": float((tx_pred != rx_pred).double().mean()),
    }


@torch.inference_mode()
def observable_metrics(scores, reference_histogram, temperature=1.0, pseudocount=1.0):
    top = scores.double().topk(2, dim=1).values
    probabilities = (scores.double() / temperature).softmax(1)
    return {
        "confidence_risk": float((1 - probabilities.max(1).values).mean()),
        "margin_risk": float((1 - (top[:, 0] - top[:, 1])).mean()),
        "reconstruction_risk": float((1 - top[:, 0]).mean()),
        "usage_kl": kl(histogram(scores.argmax(1), pseudocount), reference_histogram),
    }


def rank(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        result[order[i:j]] = (i + j - 1) / 2 + 1
        i = j
    return result


def correlation(x, y, ranked=False):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or np.ptp(x) < 1e-14 or np.ptp(y) < 1e-14:
        return None
    if ranked:
        x, y = rank(x), rank(y)
    return float(np.corrcoef(x, y)[0, 1])


def auroc(scores, truth):
    truth = np.asarray(truth, dtype=bool)
    positive, negative = int(truth.sum()), int((~truth).sum())
    if not positive or not negative:
        return None
    ranks = rank(scores)
    return float((ranks[truth].sum() - positive * (positive + 1) / 2) / (positive * negative))


def confusion(scores, truth, threshold):
    predicted = np.asarray(scores) > threshold
    truth = np.asarray(truth, dtype=bool)
    tp, fp = int((predicted & truth).sum()), int((predicted & ~truth).sum())
    fn, tn = int((~predicted & truth).sum()), int((~predicted & ~truth).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else None,
        "missed_detection_rate": fn / (tp + fn) if tp + fn else None,
        "true_positive_rate": tp / (tp + fn) if tp + fn else None,
    }


def delay(rows, metric, threshold):
    trials = sorted({(r["condition"], r["seed"]) for r in rows})
    episodes = []
    for condition, seed in trials:
        trial = sorted(
            (r for r in rows if (r["condition"], r["seed"]) == (condition, seed)),
            key=lambda r: r["round"],
        )
        onset = next((r["round"] for r in trial if r["degraded"]), None)
        if onset is None:
            continue
        detection = next(
            (r["round"] for r in trial if r["degraded"] and r[metric] > threshold), None
        )
        episodes.append(
            {
                "condition": condition,
                "seed": seed,
                "onset": onset,
                "detection": detection,
                "delay": None if detection is None else detection - onset,
                "pre_onset_alarm_rounds": sum(
                    r["round"] < onset and r[metric] > threshold for r in trial
                ),
            }
        )
    delays = [e["delay"] for e in episodes if e["delay"] is not None]
    return {
        "eligible_episodes": len(episodes),
        "detected_episodes": len(delays),
        "mean_detected_delay": float(np.mean(delays)) if delays else None,
        "episodes": episodes,
    }


def select_threshold(rows, metric, max_fpr):
    scores = [r[metric] for r in rows]
    truth = [r["degraded"] for r in rows]
    if not any(truth) or all(truth):
        raise ValueError("Threshold calibration needs both positive and negative validation rounds")
    grid = [-1e30, *sorted(set(scores)), 1e30]
    candidates = [{"threshold": t, **confusion(scores, truth, t)} for t in grid]
    allowed = [c for c in candidates if c["false_alarm_rate"] <= max_fpr]
    selected = max(
        allowed, key=lambda c: (c["true_positive_rate"], -c["false_alarm_rate"], c["threshold"])
    )
    return {**selected, "grid": grid, "delay": delay(rows, metric, selected["threshold"])}


def evaluate_metric(rows, metric, threshold):
    scores = [r[metric] for r in rows]
    return {
        "observations": len(rows),
        "pearson": correlation(scores, [r["task_error"] for r in rows]),
        "spearman": correlation(scores, [r["task_error"] for r in rows], ranked=True),
        "auroc": auroc(scores, [r["degraded"] for r in rows]),
        **confusion(scores, [r["degraded"] for r in rows], threshold),
        "delay": delay(rows, metric, threshold),
    }
