"""Independent head/prototype updates on cached, frozen-backbone features."""

from __future__ import annotations

import copy
import hashlib

import torch
import torch.nn.functional as F
from torch import nn

from semantic_drift.codebook import _tensor_sha256, measure_codebook_drift


class CachedHead(nn.Module):
    def __init__(self, feature_dim, embedding_dim, classes):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(feature_dim, embedding_dim), nn.ReLU())
        self.classifier = nn.Linear(embedding_dim, classes)

    def encode(self, features):
        return self.projection(features)

    def forward(self, features):
        return self.classifier(self.encode(features))


def load_head(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state"]
    embedding_dim, feature_dim = state["projection.0.weight"].shape
    head = CachedHead(feature_dim, embedding_dim, state["classifier.weight"].shape[0])
    head.load_state_dict(
        {k: v for k, v in state.items() if k.startswith(("projection.", "classifier."))}
    )
    return head.eval()


def state_hash(head):
    digest = hashlib.sha256()
    for name, tensor in sorted(head.state_dict().items()):
        digest.update(name.encode())
        digest.update(_tensor_sha256(tensor).encode())
    return digest.hexdigest()


def snapshot(head, codebook, round_index):
    return {
        "round": round_index,
        "head": copy.deepcopy(head.state_dict()),
        "codebook": codebook.detach().clone(),
        "head_sha256": state_hash(head),
        "codebook_sha256": _tensor_sha256(codebook),
    }


def level_for_round(round_index, rounds, levels):
    if not 1 <= round_index <= rounds:
        raise ValueError("Update round must be between 1 and rounds.")
    return min(len(levels) - 1, (round_index - 1) * len(levels) // rounds)


def local_window(labels, owned_indices, per_class, seed, round_index):
    generator = torch.Generator().manual_seed(seed + 10000 + round_index)
    owned = torch.as_tensor(owned_indices, dtype=torch.long)
    indices = []
    for label in sorted(labels.unique().tolist()):
        candidates = owned[labels[owned] == label]
        if len(candidates) < per_class:
            raise ValueError("Insufficient local examples for a balanced round.")
        indices.append(candidates[torch.randperm(len(candidates), generator=generator)[:per_class]])
    selected = torch.cat(indices)
    return selected[torch.randperm(len(selected), generator=generator)]


@torch.no_grad()
def update_prototypes(codebook, embeddings, labels, weight):
    if not 0 < weight <= 1:
        raise ValueError("Prototype update weight must be in (0, 1].")
    classes = len(codebook)
    counts = torch.bincount(labels, minlength=classes)
    if (counts == 0).any():
        raise ValueError("Every class must be present in the local prototype update.")
    sums = torch.zeros(codebook.shape, dtype=torch.float64)
    sums.index_add_(0, labels, embeddings.double())
    means = (sums / counts[:, None]).float()
    if (means == 0).all(1).any() or not torch.isfinite(means).all():
        raise ValueError("Invalid local class prototype.")
    local = F.normalize(means, dim=1)
    return F.normalize((1 - weight) * codebook + weight * local, dim=1)


def update_local(head, codebook, optimizer, features, labels, cfg, seed, round_index):
    head.train()
    generator = torch.Generator().manual_seed(seed + 20000 + round_index)
    loss_total, examples = 0.0, 0
    for _ in range(cfg["local_epochs"]):
        order = torch.randperm(len(labels), generator=generator)
        for indices in order.split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            logits = head(features[indices])
            loss = F.cross_entropy(logits, labels[indices], label_smoothing=cfg["label_smoothing"])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite local training loss.")
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(indices)
            examples += len(indices)
    head.eval()
    with torch.no_grad():
        embeddings = head.encode(features)
        codebook = update_prototypes(codebook, embeddings, labels, cfg["prototype_update_weight"])
    return codebook, loss_total / examples


@torch.inference_mode()
def linear_cka(x, y):
    x = x.double() - x.double().mean(0, keepdim=True)
    y = y.double() - y.double().mean(0, keepdim=True)
    denominator = torch.linalg.matrix_norm(x.T @ x) * torch.linalg.matrix_norm(y.T @ y)
    if denominator == 0:
        return None
    return float(((x.T @ y).square().sum() / denominator).clamp(0, 1))


@torch.inference_mode()
def representation_metrics(tx_head, rx_head, tx_book, rx_book, probe_features):
    tx_z, rx_z = tx_head.encode(probe_features), rx_head.encode(probe_features)
    drift = measure_codebook_drift(tx_book, rx_book)
    tx_pred = (F.normalize(tx_z, dim=1) @ tx_book.T).argmax(1)
    rx_pred = (F.normalize(rx_z, dim=1) @ rx_book.T).argmax(1)
    prototype_distances = (1 - F.cosine_similarity(tx_book, rx_book, dim=1)).clamp_min(0)
    if torch.equal(tx_book, rx_book):
        prototype_distances.zero_()
    return {
        "prototype_cosine_distance": drift.mean_cosine_distance,
        "prototype_euclidean_distance": drift.mean_euclidean_distance,
        "prototype_max_absolute_difference": drift.max_absolute_difference,
        "probe_representation_cosine_similarity": F.cosine_similarity(tx_z, rx_z, dim=1)
        .mean()
        .item(),
        "probe_linear_cka_similarity": linear_cka(tx_z, rx_z),
        "probe_local_prediction_disagreement": (tx_pred != rx_pred).double().mean().item(),
        "probe_samples": len(probe_features),
        "probe_zero_tx_embeddings": int((tx_z == 0).all(1).sum()),
        "probe_zero_rx_embeddings": int((rx_z == 0).all(1).sum()),
        "prototype_distances_by_class": prototype_distances.tolist(),
    }


@torch.inference_mode()
def evaluate_pair(tx_head, rx_head, tx_book, rx_book, features, labels):
    """Clean prototype-message channel; no test label enters the decoder."""
    tx_z, rx_z = tx_head.encode(features), rx_head.encode(features)
    tx_pred = (F.normalize(tx_z, dim=1) @ F.normalize(tx_book, dim=1).T).argmax(1)
    # Exactly the earlier channel semantics: send the selected prototype, not z.
    sent = F.normalize(tx_book, dim=1)[tx_pred]
    received_pred = (sent @ F.normalize(rx_book, dim=1).T).argmax(1)
    rx_self_pred = (F.normalize(rx_z, dim=1) @ F.normalize(rx_book, dim=1).T).argmax(1)
    tx_correct, rx_correct = tx_pred == labels, received_pred == labels
    n = len(labels)
    if n == 0:
        raise ValueError("Empty evaluation split.")
    return {
        "samples": n,
        "transmitter_correct": int(tx_correct.sum()),
        "receiver_correct": int(rx_correct.sum()),
        "transmitter_accuracy": float(tx_correct.sum()) / n,
        "receiver_accuracy": float(rx_correct.sum()) / n,
        "receiver_self_accuracy": float((rx_self_pred == labels).sum()) / n,
        "tx_rx_agreement": float((tx_pred == received_pred).sum()) / n,
        "mismatch_added_errors": int((tx_correct & ~rx_correct).sum()),
        "mismatch_rescued_errors": int((~tx_correct & rx_correct).sum()),
        "tx_classifier_accuracy": float((tx_head.classifier(tx_z).argmax(1) == labels).sum()) / n,
        "rx_classifier_accuracy": float((rx_head.classifier(rx_z).argmax(1) == labels).sum()) / n,
        "semantic_decoder_class_map": (F.normalize(tx_book, dim=1) @ F.normalize(rx_book, dim=1).T)
        .argmax(1)
        .tolist(),
    }
