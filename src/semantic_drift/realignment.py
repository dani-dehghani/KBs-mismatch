"""Combined task/alignment channel and receiver-only prototype replacement."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def stream_seed(seed, round_index, split, stream):
    """Stable independent streams; conditions/methods intentionally share draws."""
    splits = {"validation": 0, "test": 1, "alignment": 2}
    streams = {"noise": 0, "mask": 1, "fallback": 2}
    return seed * 1_000_000 + round_index * 100 + splits[split] * 10 + streams[stream]


def combined_channel(messages, *, noise_std, erasure_probability, noise_seed, mask_seed):
    """Add noise, then erase; no retained-energy rescaling or reconstruction."""
    if messages.ndim != 2 or not messages.is_floating_point():
        raise ValueError("Messages must be a floating-point matrix.")
    if not torch.isfinite(messages).all():
        raise ValueError("Messages must be finite.")
    if not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("Noise standard deviation must be finite and non-negative.")
    if not 0 <= erasure_probability <= 1:
        raise ValueError("Erasure probability must be in [0, 1].")
    x = messages.detach().cpu().clone()
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(noise_seed), dtype=x.dtype)
    keep = (
        torch.rand(x.shape, generator=torch.Generator().manual_seed(mask_seed))
        >= erasure_probability
    )
    received = (x + noise_std * noise) * keep
    return received, keep


def replace_prototypes(receiver_book, payload):
    """Fixed class order is shared. A zero payload row leaves that prototype unchanged."""
    if payload.shape != receiver_book.shape or payload.ndim != 2:
        raise ValueError("Payload and receiver book must have identical matrix shapes.")
    if not torch.isfinite(payload).all() or not torch.isfinite(receiver_book).all():
        raise ValueError("Prototype tensors must be finite.")
    if (receiver_book == 0).all(1).any():
        raise ValueError("Receiver prototypes must be nonzero.")
    valid = (payload != 0).any(1)
    result = receiver_book.clone()
    result[valid] = F.normalize(payload[valid], dim=1)
    return result, int((~valid).sum())


def cosine_decode(messages, receiver_book, fallback_seed):
    """No labels or transmitter indices are available to the receiver."""
    if messages.ndim != 2 or receiver_book.ndim != 2:
        raise ValueError("Messages and codebook must be matrices.")
    if messages.shape[1] != receiver_book.shape[1] or not len(receiver_book):
        raise ValueError("Incompatible receiver dimensions.")
    if not torch.isfinite(messages).all() or not torch.isfinite(receiver_book).all():
        raise ValueError("Receiver input must be finite.")
    if (receiver_book == 0).all(1).any():
        raise ValueError("Receiver prototypes must be nonzero.")
    pred = (F.normalize(messages, dim=1) @ F.normalize(receiver_book, dim=1).T).argmax(1)
    zero = (messages == 0).all(1)
    guesses = torch.randint(
        len(receiver_book), (len(messages),), generator=torch.Generator().manual_seed(fallback_seed)
    )
    pred[zero] = guesses[zero]
    return pred
