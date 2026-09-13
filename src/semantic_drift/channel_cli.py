from __future__ import annotations

import argparse
import json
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
from semantic_drift.config import load_config
from semantic_drift.data import build_dataloaders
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
    parser.add_argument("--erasure-probability", type=float, default=0.7)
    parser.add_argument("--seed", type=int, help="Channel RNG seed; defaults to experiment seed.")
    parser.add_argument("--device", help="Override configured device (auto/cpu/cuda/mps).")
    parser.add_argument("--output-dir", type=Path, help="Directory for JSON and CSV results.")
    return parser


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
    messages, transmitter_indices, targets = collect_semantic_messages(
        model,
        bundle.test,
        transmitter,
        device,
        limit_batches=config.training.limit_eval_batches,
    )

    evaluations = [
        evaluate_channel(
            messages,
            transmitter_indices,
            targets,
            receiver,
            ChannelSpec(
                mode=mode,
                noise_std=args.noise_std,
                erasure_probability=args.erasure_probability,
                seed=seed,
            ),
        )
        for mode in args.modes
    ]
    output_directory = args.output_dir
    if output_directory is None:
        output_directory = Path(config.output_dir) / config.experiment_name / "channel_simulation"
    result = save_channel_results(
        output_directory,
        evaluations,
        metadata={
            "format_version": 1,
            "experiment_name": config.experiment_name,
            "split": "test",
            "embedding_dim": messages.shape[1],
            "device": str(device),
            "seed": seed,
            "source_checkpoint": str(args.checkpoint),
            "source_epoch": checkpoint.get("epoch"),
            "transmitter_codebook": str(args.codebook_dir / "transmitter_codebook.pt"),
            "receiver_codebook": str(args.codebook_dir / "receiver_codebook.pt"),
            "decoder": "cosine_similarity",
        },
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
