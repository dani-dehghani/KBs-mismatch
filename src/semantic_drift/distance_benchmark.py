"""Compare fixed prototype metrics; choose using validation before evaluating test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from semantic_drift.channel import apply_channel
from semantic_drift.channel_cli import _load_codebook, channel_specs
from semantic_drift.channel_cli import build_parser as channel_parser
from semantic_drift.codebook import _encode, _tensor_sha256
from semantic_drift.config import load_config
from semantic_drift.data import build_dataloaders
from semantic_drift.distances import METRICS, nearest_prototype
from semantic_drift.models import build_model
from semantic_drift.reproducibility import seed_everything
from semantic_drift.training import resolve_device

EXPERIMENTS = ("receiver_only", "matched_endpoints")


@torch.inference_mode()
def collect_embeddings(model, loader, device, split):
    embeddings, targets = [], []
    for i, (inputs, labels) in enumerate(loader):
        z = _encode(model, inputs.to(device)).detach().cpu()
        if not torch.isfinite(z).all():
            raise RuntimeError("Non-finite embeddings.")
        embeddings.append(z)
        targets.append(labels.cpu())
        if (i + 1) % 10 == 0 or i + 1 == len(loader):
            print(f"{split}: encoded batch {i + 1}/{len(loader)}", flush=True)
    return torch.cat(embeddings), torch.cat(targets)


def condition_key(spec):
    if spec.mode == "clean":
        return "clean"
    value = spec.erasure_probability if spec.mode == "erasure" else spec.noise_std**2
    return f"{spec.mode}:{value:.8g}"


@torch.inference_mode()
def compare_split(embeddings, labels, transmitter, receiver, specs, experiments, split):
    rows = []
    normalized_codebook = F.normalize(transmitter, dim=1)
    tx_indices = {
        m: nearest_prototype(embeddings, transmitter, m, seed=specs[0].seed) for m in METRICS
    }
    for experiment in experiments:
        for spec in specs:
            # Receiver-only shares exactly the same message and corruption for all metrics.
            baseline = None
            for metric in METRICS:
                tx_metric = "cosine" if experiment == "receiver_only" else metric
                tx = tx_indices[tx_metric]
                sent = normalized_codebook[tx]
                received, mask_fraction, _ = apply_channel(sent, spec)
                predictions = nearest_prototype(received, receiver, metric, seed=spec.seed)
                if metric == "cosine":
                    baseline = predictions
                correct = predictions == labels
                base_correct = baseline == labels
                zero = (received == 0).all(dim=1)
                rows.append(
                    {
                        "experiment": experiment,
                        "split": split,
                        "metric": metric,
                        "transmitter_metric": tx_metric,
                        "condition": condition_key(spec),
                        "mode": spec.mode,
                        "erasure_probability": spec.erasure_probability
                        if spec.mode == "erasure"
                        else 0.0,
                        "noise_power_per_dimension": spec.noise_std**2
                        if spec.mode == "gaussian"
                        else 0.0,
                        "noise_std": spec.noise_std if spec.mode == "gaussian" else 0.0,
                        "samples": len(labels),
                        "receiver_correct": int(correct.sum()),
                        "receiver_accuracy": correct.float().mean().item(),
                        "transmitter_correct": int((tx == labels).sum()),
                        "agreement_count": int((tx == predictions).sum()),
                        "all_zero_messages": int(zero.sum()),
                        "observed_erasure_fraction": mask_fraction,
                        "disagreements_with_cosine": int((predictions != baseline).sum()),
                        "corrected_cosine_errors": int((correct & ~base_correct).sum()),
                        "lost_cosine_correct": int((~correct & base_correct).sum()),
                    }
                )
                # Integer numerator / denominator gives exact reporting consistency.
                rows[-1]["receiver_accuracy"] = rows[-1]["receiver_correct"] / len(labels)
            print(f"{split}: {experiment} {condition_key(spec)} complete", flush=True)
    return rows


def select_on_validation(rows):
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("Selection requires validation rows only.")
    reference = ("clean", "gaussian:0.01", "erasure:0.7")
    selection = {}
    for experiment in dict.fromkeys(r["experiment"] for r in rows):
        scores = {}
        winners = {}
        for condition in reference:
            candidates = [
                r for r in rows if r["experiment"] == experiment and r["condition"] == condition
            ]
            if len(candidates) != len(METRICS):
                raise ValueError("Each reference condition must have all candidate metrics.")
            best = max(r["receiver_correct"] for r in candidates)
            winners[condition] = [r["metric"] for r in candidates if r["receiver_correct"] == best]
        for metric in METRICS:
            selected = [
                r
                for r in rows
                if r["experiment"] == experiment
                and r["metric"] == metric
                and r["condition"] in reference
            ]
            scores[metric] = sum(r["receiver_correct"] for r in selected) / sum(
                r["samples"] for r in selected
            )
        best_score = max(scores.values())
        ties = [m for m in METRICS if math.isclose(scores[m], best_score, abs_tol=1e-12)]
        selection[experiment] = {
            "selected_metric": ties[0],
            "tied_best": ties,
            "validation_mean_accuracy": scores,
            "per_condition_winners": winners,
        }
    return selection


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline/cifar10.yaml"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/cifar10-resnet18-pretrained-baseline/best.pt"),
    )
    parser.add_argument(
        "--codebook-dir",
        type=Path,
        default=Path("outputs/cifar10-resnet18-pretrained-baseline/aligned_codebook"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/cifar10-resnet18-pretrained-baseline/distance_comparison"),
    )
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = load_config(args.config)
    if config.training.limit_eval_batches is not None:
        raise ValueError("Distance comparison requires complete validation and test sets.")
    seed_everything(args.seed, config.training.deterministic)
    device = resolve_device(args.device)
    bundle = build_dataloaders(replace(config.data, num_workers=0), config.seed)
    model = build_model(replace(config.model, pretrained=False), bundle.num_classes)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device).eval()
    transmitter = _load_codebook(args.codebook_dir / "transmitter_codebook.pt")
    receiver = _load_codebook(args.codebook_dir / "receiver_codebook.pt")
    if not torch.equal(transmitter, receiver):
        raise ValueError("This controlled comparison requires aligned codebooks.")
    grid_args = channel_parser().parse_args(
        [
            "--config",
            str(args.config),
            "--checkpoint",
            str(args.checkpoint),
            "--codebook-dir",
            str(args.codebook_dir),
            "--sweep",
        ]
    )
    specs = channel_specs(grid_args, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "metrics": list(METRICS),
        "experiments": args.experiments,
        "seed": args.seed,
        "fallback_seed": args.seed + 1,
        "normalization": "L2 for every metric; per-vector centering for correlation",
        "selection_rule": "Mean validation accuracy with equal weight on clean, "
        "gaussian power 0.01, erasure p=0.7",
        "selection_ties": "Report all ties, select first in declared metric order",
        "conditions": [asdict(s) for s in specs],
        "randomness": "Common CPU draws reset to the same seed for all methods and conditions",
        "device": str(device),
        "torch_version": str(torch.__version__),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "transmitter_sha256": _tensor_sha256(transmitter),
        "receiver_sha256": _tensor_sha256(receiver),
        "data_split_seed": config.seed,
        "source_epoch": checkpoint.get("epoch"),
        "dataset_sizes": {
            "train": len(bundle.train.dataset),
            "validation": len(bundle.validation.dataset),
            "test": len(bundle.test.dataset),
        },
        "caveat": "Test set was used in earlier channel reports; results here are a "
        "fixed-model comparison, not a new untouched holdout.",
    }
    write_json(args.output_dir / "protocol.json", protocol)
    all_rows, coverage = [], {}
    selection = None
    for split, loader in [("validation", bundle.validation), ("test", bundle.test)]:
        embeddings, labels = collect_embeddings(model, loader, device, split)
        if len(labels) != len(loader.dataset):
            raise RuntimeError("Incomplete evaluation coverage.")
        coverage[split] = {
            "samples": len(labels),
            "class_counts": torch.bincount(labels).tolist(),
            "targets_sha256": _tensor_sha256(labels),
            "embeddings_sha256": _tensor_sha256(embeddings),
        }
        rows = compare_split(
            embeddings, labels, transmitter, receiver, specs, args.experiments, split
        )
        all_rows.extend(rows)
        if split == "validation":
            selection = select_on_validation(rows)
            write_json(args.output_dir / "validation_selection.json", selection)
            print("Validation selection locked before test encoding:", selection, flush=True)
    with (args.output_dir / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    write_json(
        args.output_dir / "summary.json",
        {"protocol": protocol, "coverage": coverage, "selection": selection, "results": all_rows},
    )
    print(f"Saved {len(all_rows)} complete evaluations to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
