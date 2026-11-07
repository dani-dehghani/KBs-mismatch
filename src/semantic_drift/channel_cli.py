from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import torch

from semantic_drift.channel import (
    CHANNEL_MODES,
    ChannelSpec,
    collect_semantic_messages,
    evaluate_channel,
    save_channel_results,
)
from semantic_drift.codebook import _tensor_sha256, measure_codebook_drift
from semantic_drift.config import load_config
from semantic_drift.data import build_dataloaders
from semantic_drift.distances import METRICS
from semantic_drift.models import build_model
from semantic_drift.reproducibility import seed_everything
from semantic_drift.training import resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simulate semantic-message channel impairments.")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML config.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained model checkpoint.")
    parser.add_argument(
        "--codebook-dir", type=Path, required=True, help="Aligned codebook directory."
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=CHANNEL_MODES,
        default=list(CHANNEL_MODES),
        help="Channel modes to run; use 'clean' to turn impairments off.",
    )
    parser.add_argument("--noise-std", type=float, default=0.1)
    parser.add_argument(
        "--receiver-metric",
        choices=METRICS,
        default="cosine",
        help="Receiver decision rule; transmitter remains cosine.",
    )
    parser.add_argument("--erasure-probability", type=float, default=0.7)
    parser.add_argument("--seed", type=int, help="Channel RNG seed; defaults to experiment seed.")
    parser.add_argument("--device", help="Override configured device (auto/cpu/cuda/mps).")
    parser.add_argument("--output-dir", type=Path, help="Directory for JSON and CSV results.")
    parser.add_argument("--sweep", action="store_true", help="Evaluate full-test channel curves.")
    parser.add_argument(
        "--erasure-rates",
        nargs="+",
        type=float,
        default=sorted([i / 20 for i in range(21)] + [0.97, 0.99]),
    )
    parser.add_argument(
        "--noise-powers",
        nargs="+",
        type=float,
        default=[
            0,
            0.0001,
            0.0004,
            0.001,
            0.0025,
            0.005,
            0.01,
            0.02,
            0.04,
            0.08,
            0.16,
            0.32,
            0.64,
            1,
            2,
            4,
            10,
            100,
        ],
        help="Gaussian noise variance per dimension (std squared), in linear units.",
    )
    return parser


def channel_specs(args: argparse.Namespace, seed: int) -> list[ChannelSpec]:
    if not args.sweep:
        return [
            ChannelSpec(mode, args.noise_std, args.erasure_probability, seed) for mode in args.modes
        ]
    if any(not math.isfinite(power) or power < 0 for power in args.noise_powers):
        raise ValueError("Noise powers must be finite and non-negative.")
    return (
        [ChannelSpec("clean", seed=seed)]
        + [
            ChannelSpec("erasure", erasure_probability=p, seed=seed)
            for p in sorted(set(args.erasure_rates))
        ]
        + [
            ChannelSpec("gaussian", noise_std=math.sqrt(power), seed=seed)
            for power in sorted(set(args.noise_powers))
        ]
    )


def _load_codebook(path: Path) -> torch.Tensor:
    if not path.exists():
        raise FileNotFoundError(f"Codebook not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    codebook = payload.get("codebook")
    if not isinstance(codebook, torch.Tensor):
        raise ValueError(f"Invalid codebook payload: {path}")
    return codebook


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.device is not None:
        config.training.device = args.device
    seed = config.seed if args.seed is None else args.seed
    specs = channel_specs(args, seed)
    if args.sweep and config.training.limit_eval_batches is not None:
        raise ValueError("Sweeps require the complete test set: remove limit_eval_batches.")
    seed_everything(seed, config.training.deterministic)
    device = resolve_device(config.training.device)

    data_config = replace(config.data, num_workers=0)
    bundle = build_dataloaders(data_config, config.seed)
    model = build_model(replace(config.model, pretrained=False), bundle.num_classes)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device).eval()

    transmitter = _load_codebook(args.codebook_dir / "transmitter_codebook.pt")
    receiver = _load_codebook(args.codebook_dir / "receiver_codebook.pt")
    print(
        f"Extracting messages from {len(bundle.test.dataset)} test images on {device}...",
        flush=True,
    )
    messages, transmitter_indices, targets = collect_semantic_messages(
        model,
        bundle.test,
        transmitter,
        device,
        limit_batches=config.training.limit_eval_batches,
    )
    if args.sweep and len(targets) != len(bundle.test.dataset):
        raise RuntimeError("The channel sweep did not cover the full test set.")

    evaluations = [
        evaluate_channel(
            messages,
            transmitter_indices,
            targets,
            receiver,
            spec,
            metric=args.receiver_metric,
        )
        for spec in specs
    ]
    output_directory = args.output_dir
    if output_directory is None:
        name = "channel_sweep" if args.sweep else "channel_simulation"
        if args.receiver_metric != "cosine":
            name += f"_{args.receiver_metric}"
        output_directory = Path(config.output_dir) / config.experiment_name / name
    result = save_channel_results(
        output_directory,
        evaluations,
        metadata={
            "format_version": 2,
            "experiment_name": config.experiment_name,
            "split": "test",
            "embedding_dim": messages.shape[1],
            "device": str(device),
            "seed": seed,
            "source_checkpoint": str(args.checkpoint),
            "source_epoch": checkpoint.get("epoch"),
            "transmitter_codebook": str(args.codebook_dir / "transmitter_codebook.pt"),
            "receiver_codebook": str(args.codebook_dir / "receiver_codebook.pt"),
            "decoder": "cosine_similarity"
            if args.receiver_metric == "cosine"
            else args.receiver_metric,
            "receiver_metric": args.receiver_metric,
            "transmitter_metric": "cosine",
            "zero_message_policy": "uniform_random_prototype",
            "fallback_seed": seed + 1,
            "full_test_set": len(targets) == len(bundle.test.dataset),
            "dataset_sizes": {
                "train": len(bundle.train.dataset),
                "validation": len(bundle.validation.dataset),
                "test": len(bundle.test.dataset),
            },
            "test_class_counts": torch.bincount(targets, minlength=bundle.num_classes).tolist(),
            "test_targets_sha256": _tensor_sha256(targets),
            "messages_sha256": _tensor_sha256(messages),
            "transmitter_tensor_sha256": _tensor_sha256(transmitter),
            "receiver_tensor_sha256": _tensor_sha256(receiver),
            "codebooks_exactly_equal": torch.equal(transmitter, receiver),
            "mean_cosine_codebook_distance": measure_codebook_drift(
                transmitter, receiver
            ).mean_cosine_distance,
            "channel_randomness": "CPU generator reset to seed for every condition; common draws",
            "noise_power_definition": "E[n_j^2] = sigma^2; total E[||n||^2] = D*sigma^2",
            "torch_version": str(torch.__version__),
            "resolved_config": config.to_dict(),
        },
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
