"""No transmitter class decision: image projection goes directly to the task channel."""

import torch
import torch.nn.functional as F

from semantic_drift.realignment import combined_channel, cosine_decode, stream_seed


@torch.inference_mode()
def image_embedding(features, weight, bias):
    if features.ndim != 2 or weight.ndim != 2 or bias.ndim != 1:
        raise ValueError("Features/weight must be matrices and bias a vector.")
    if features.shape[1] != weight.shape[1] or bias.shape[0] != weight.shape[0]:
        raise ValueError("Incompatible projection shapes.")
    if not all(torch.isfinite(t).all() for t in (features, weight, bias)):
        raise ValueError("Projection input must be finite.")
    return F.relu(F.linear(features, weight, bias))


@torch.inference_mode()
def direct_task(embedding, receiver_book, *, payload, channel_config, seed, round_index, split):
    """Tx codebook, auxiliary classifier and labels are deliberately absent from this API."""
    if payload not in ("raw", "unit"):
        raise ValueError("Payload must be raw or unit.")
    sent = embedding.clone() if payload == "raw" else F.normalize(embedding, dim=1)
    cfg = channel_config
    received, keep = combined_channel(
        sent,
        noise_std=cfg["noise_std"] if cfg["noise_enabled"] else 0.0,
        erasure_probability=cfg["erasure_probability"] if cfg["erasure_enabled"] else 0.0,
        noise_seed=stream_seed(seed, round_index, split, "noise"),
        mask_seed=stream_seed(seed, round_index, split, "mask"),
    )
    pred = cosine_decode(received, receiver_book, stream_seed(seed, round_index, split, "fallback"))
    return pred, sent, received, keep
