"""Direct image-embedding messages: the active decoder has no transmitter book."""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.inference_mode()
def decode_direct_embeddings(embeddings, receiver_codebook, fallback_seed=43):
    """Decode raw post-projection embeddings by receiver-side cosine similarity.

    Neither labels, a transmitter classifier, nor a transmitter codebook are
    accepted. Inputs are not mutated. Exactly zero messages have no cosine
    direction, so their predictions are uniform label-independent random draws
    using a private, reproducible generator. Nonzero ties use first argmax.
    """
    if embeddings.ndim != 2 or receiver_codebook.ndim != 2:
        raise ValueError("Embeddings and receiver codebook must be matrices.")
    if embeddings.shape[1] != receiver_codebook.shape[1] or not len(receiver_codebook):
        raise ValueError("Incompatible embedding and receiver codebook dimensions.")
    if not embeddings.is_floating_point() or not receiver_codebook.is_floating_point():
        raise ValueError("Embeddings and codebook must be floating-point tensors.")
    if not torch.isfinite(embeddings).all() or not torch.isfinite(receiver_codebook).all():
        raise ValueError("Messages and receiver codebook must be finite.")
    if (receiver_codebook == 0).all(1).any():
        raise ValueError("Receiver prototypes must be nonzero.")
    unit_messages = F.normalize(embeddings, dim=1)
    unit_book = F.normalize(receiver_codebook, dim=1)
    predictions = (unit_messages @ unit_book.T).argmax(1)
    zero = (embeddings == 0).all(1)
    if zero.any():
        generator = torch.Generator(device="cpu").manual_seed(fallback_seed)
        predictions[zero] = torch.randint(
            len(receiver_codebook), (int(zero.sum()),), generator=generator
        ).to(predictions.device)
    return predictions


def _confusion(predictions, labels, classes):
    """Rows are true classes; columns are predicted classes."""
    return torch.bincount(classes * labels + predictions, minlength=classes * classes).reshape(
        classes, classes
    )


@torch.inference_mode()
def paired_prediction_metrics(direct_predictions, prototype_predictions, labels, classes):
    """Score already-made decisions; labels never enter either decoding path."""
    if labels.ndim != 1 or labels.numel() == 0:
        raise ValueError("Scoring requires a nonempty vector of labels.")
    if direct_predictions.shape != labels.shape or prototype_predictions.shape != labels.shape:
        raise ValueError("Predictions and labels must cover the same ordered examples.")
    for tensor in (direct_predictions, prototype_predictions, labels):
        if tensor.dtype != torch.long or ((tensor < 0) | (tensor >= classes)).any():
            raise ValueError("Labels and predictions must be valid integer class indices.")
    n = len(labels)
    direct_ok, prototype_ok = direct_predictions == labels, prototype_predictions == labels
    direct_correct, prototype_correct = int(direct_ok.sum()), int(prototype_ok.sum())
    gains = int((direct_ok & ~prototype_ok).sum())
    losses = int((~direct_ok & prototype_ok).sum())
    direct_cm = _confusion(direct_predictions, labels, classes)
    prototype_cm = _confusion(prototype_predictions, labels, classes)
    return {
        "samples": n,
        "direct_receiver_correct": direct_correct,
        "direct_receiver_accuracy": direct_correct / n,
        "prototype_receiver_correct": prototype_correct,
        "prototype_receiver_accuracy": prototype_correct / n,
        "paired_gain_correct": gains,
        "paired_loss_correct": losses,
        "paired_net_gain_accuracy": (gains - losses) / n,
        "prediction_agreement_with_prototype": float(
            (direct_predictions == prototype_predictions).double().mean()
        ),
        "direct_confusion_matrix": direct_cm.tolist(),
        "prototype_confusion_matrix": prototype_cm.tolist(),
        "direct_correct_by_class": direct_cm.diag().tolist(),
        "prototype_correct_by_class": prototype_cm.diag().tolist(),
        "class_counts": torch.bincount(labels, minlength=classes).tolist(),
    }
