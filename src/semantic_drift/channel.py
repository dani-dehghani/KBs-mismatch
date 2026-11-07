from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from semantic_drift.codebook import _encode
from semantic_drift.distances import nearest_prototype

CHANNEL_MODES = ("clean", "gaussian", "erasure")


@dataclass(frozen=True)
class ChannelSpec:
    """Configuration for one memoryless semantic-channel simulation."""

    mode: str
    noise_std: float = 0.1
    erasure_probability: float = 0.7
    seed: int = 42

    def __post_init__(self) -> None:
        if self.mode not in CHANNEL_MODES:
            raise ValueError(f"Unsupported channel mode: {self.mode}")
        if not math.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("noise_std must be finite and non-negative.")
        if not 0 <= self.erasure_probability <= 1:
            raise ValueError("erasure_probability must be in [0, 1].")


@dataclass(frozen=True)
class ChannelEvaluation:
    mode: str
    samples: int
    transmitter_accuracy: float
    receiver_accuracy: float
    transmitter_receiver_agreement: float
    prediction_change_rate: float
    erased_dimension_fraction: float
    all_zero_message_fraction: float
    noise_std: float
    erasure_probability: float
    noise_power_per_dimension: float
    receiver_correct: int
    all_zero_messages: int


@torch.inference_mode()
def decode_messages(
    received: torch.Tensor,
    receiver_codebook: torch.Tensor,
    *,
    seed: int,
    metric: str = "cosine",
) -> torch.Tensor:
    """Decode with the selected distance; uniformly guess a class for exact zeros.

    The fallback uses its own CPU generator (master seed + 1) and one draw per
    sample, keeping guesses stable across sweep settings for the same sample.
    Labels and transmitter predictions are never available to this function.
    """
    if metric != "cosine":
        return nearest_prototype(received, receiver_codebook, metric, seed=seed)
    received = received.detach().cpu()
    receiver = receiver_codebook.detach().cpu()
    if received.ndim != 2 or receiver.ndim != 2 or received.shape[1] != receiver.shape[1]:
        raise ValueError("Messages and codebook must be matrices with matching dimensions.")
    if not torch.isfinite(received).all() or not torch.isfinite(receiver).all():
        raise ValueError("Messages and codebook must be finite.")
    if len(receiver) == 0 or (receiver == 0).all(dim=1).any():
        raise ValueError("Receiver codebook must contain nonzero prototypes.")
    zero_mask = (received == 0).all(dim=1)
    scores = F.normalize(received, p=2, dim=1) @ F.normalize(receiver, p=2, dim=1).T
    predictions = scores.argmax(dim=1)
    if zero_mask.any():
        generator = torch.Generator(device="cpu").manual_seed(seed + 1)
        guesses = torch.randint(len(receiver), (len(received),), generator=generator)
        predictions[zero_mask] = guesses[zero_mask]
    return predictions


@torch.inference_mode()
def collect_semantic_messages(
    model: nn.Module,
    loader: DataLoader,
    transmitter_codebook: torch.Tensor,
    device: torch.device,
    *,
    limit_batches: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode images and quantize them to transmitter-codebook messages."""
    model.eval()
    transmitter = F.normalize(transmitter_codebook.to(device), p=2, dim=1)
    messages: list[torch.Tensor] = []
    indices: list[torch.Tensor] = []
    targets_all: list[torch.Tensor] = []

    for batch_index, (inputs, targets) in enumerate(loader):
        if limit_batches is not None and batch_index >= limit_batches:
            break
        embeddings = F.normalize(_encode(model, inputs.to(device)), p=2, dim=1)
        transmitter_indices = (embeddings @ transmitter.T).argmax(dim=1)
        messages.append(transmitter[transmitter_indices].detach().cpu())
        indices.append(transmitter_indices.detach().cpu())
        targets_all.append(targets.detach().cpu())

    if not messages:
        raise RuntimeError("No batches were processed while collecting semantic messages.")
    return torch.cat(messages), torch.cat(indices), torch.cat(targets_all)


def apply_channel(
    messages: torch.Tensor,
    spec: ChannelSpec,
) -> tuple[torch.Tensor, float, float]:
    """Apply clean transmission, additive Gaussian noise, or dimension erasure."""
    if messages.ndim != 2:
        raise ValueError("Semantic messages must have shape [samples, embedding_dim].")
    generator = torch.Generator(device="cpu").manual_seed(spec.seed)
    received = messages.detach().to(device="cpu").clone()
    erased_fraction = 0.0

    if spec.mode == "gaussian":
        noise = torch.randn(received.shape, generator=generator, dtype=received.dtype)
        received.add_(noise, alpha=spec.noise_std)
    elif spec.mode == "erasure":
        keep = torch.rand(received.shape, generator=generator) >= spec.erasure_probability
        received.mul_(keep.to(received.dtype))
        erased_fraction = (~keep).to(torch.float32).mean().item()

    all_zero = (torch.linalg.vector_norm(received, dim=1) == 0).to(torch.float32).mean().item()
    return received, erased_fraction, all_zero


@torch.inference_mode()
def evaluate_channel(
    messages: torch.Tensor,
    transmitter_indices: torch.Tensor,
    targets: torch.Tensor,
    receiver_codebook: torch.Tensor,
    spec: ChannelSpec,
    *,
    metric: str = "cosine",
) -> ChannelEvaluation:
    """Decode channel output using a selectable receiver distance (default cosine)."""
    if not (len(messages) == len(transmitter_indices) == len(targets)):
        raise ValueError("Messages, transmitter indices, and targets must have equal lengths.")
    if len(messages) == 0:
        raise ValueError("Channel evaluation requires at least one message.")

    received, erased_fraction, all_zero_fraction = apply_channel(messages, spec)
    receiver_indices = decode_messages(received, receiver_codebook, seed=spec.seed, metric=metric)
    targets = targets.detach().cpu()
    transmitter_indices = transmitter_indices.detach().cpu()

    samples = len(targets)
    return ChannelEvaluation(
        mode=spec.mode,
        samples=samples,
        transmitter_accuracy=(transmitter_indices == targets).sum().item() / samples,
        receiver_accuracy=(receiver_indices == targets).sum().item() / samples,
        transmitter_receiver_agreement=(receiver_indices == transmitter_indices).sum().item()
        / samples,
        prediction_change_rate=(receiver_indices != transmitter_indices).sum().item() / samples,
        erased_dimension_fraction=erased_fraction,
        all_zero_message_fraction=all_zero_fraction,
        noise_std=spec.noise_std if spec.mode == "gaussian" else 0.0,
        erasure_probability=spec.erasure_probability if spec.mode == "erasure" else 0.0,
        noise_power_per_dimension=spec.noise_std**2 if spec.mode == "gaussian" else 0.0,
        receiver_correct=int((receiver_indices == targets).sum().item()),
        all_zero_messages=int((received == 0).all(dim=1).sum().item()),
    )


def save_channel_results(
    output_directory: str | Path,
    evaluations: Iterable[ChannelEvaluation],
    *,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Write machine-readable JSON and CSV channel results."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    rows = [asdict(evaluation) for evaluation in evaluations]
    payload = {**metadata, "results": rows}

    (output_directory / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output_directory / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return payload
