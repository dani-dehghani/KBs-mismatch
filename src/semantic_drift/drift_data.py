"""Training-only local streams and reusable features from a frozen backbone."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch
import yaml
from PIL import ImageFilter
from torch.utils.data import DataLoader, Dataset

from semantic_drift.codebook import _tensor_sha256
from semantic_drift.config import load_config
from semantic_drift.data import build_dataloaders
from semantic_drift.models import build_model
from semantic_drift.reproducibility import seed_everything
from semantic_drift.training import resolve_device


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_drift_config(path):
    with Path(path).open() as stream:
        cfg = yaml.safe_load(stream)
    required = {
        "experiment_name",
        "baseline_config",
        "checkpoint",
        "codebook_dir",
        "output_dir",
        "cache_dir",
        "partition_seed",
        "seeds",
        "rounds",
        "local_pool_per_class",
        "probe_per_class",
        "anchor_per_class",
        "samples_per_class_per_round",
        "batch_size",
        "local_epochs",
        "learning_rate",
        "weight_decay",
        "label_smoothing",
        "prototype_update_weight",
        "blur_sigmas",
        "conditions",
    }
    if not isinstance(cfg, dict) or set(cfg) != required:
        raise ValueError(f"Drift config must contain exactly these keys: {sorted(required)}")
    for key in (
        "rounds",
        "local_pool_per_class",
        "probe_per_class",
        "anchor_per_class",
        "samples_per_class_per_round",
        "batch_size",
        "local_epochs",
    ):
        if not isinstance(cfg[key], int) or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if cfg["local_pool_per_class"] % 2:
        raise ValueError("The local pool must split equally between endpoints.")
    if cfg["samples_per_class_per_round"] > cfg["local_pool_per_class"] // 2:
        raise ValueError("A round cannot sample more unique items than one endpoint owns.")
    if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Seeds must be nonempty and unique.")
    if not 0 < cfg["prototype_update_weight"] <= 1 or cfg["learning_rate"] <= 0:
        raise ValueError("Invalid prototype update weight or learning rate.")
    if cfg["weight_decay"] < 0 or not 0 <= cfg["label_smoothing"] < 1:
        raise ValueError("Invalid weight decay or label smoothing.")
    levels = cfg["blur_sigmas"]
    if not levels or levels[0] != 0 or any(s < 0 for s in levels) or levels != sorted(set(levels)):
        raise ValueError("Blur levels must be distinct, increasing and start at zero.")
    choices = {"no_update", "tx_only_clean", "tx_only_blur", "rx_only_clean", "rx_only_blur"}
    if not cfg["conditions"] or not set(cfg["conditions"]) <= choices:
        raise ValueError("Unsupported drift condition.")
    if len(cfg["conditions"]) != len(set(cfg["conditions"])):
        raise ValueError("Duplicate conditions.")
    return cfg


def stratified_take(labels, per_class, seed):
    labels = torch.as_tensor(labels)
    generator = torch.Generator().manual_seed(seed)
    selected = []
    for label in sorted(labels.unique().tolist()):
        candidates = torch.where(labels == label)[0]
        if len(candidates) < per_class:
            raise ValueError(f"Class {label} has insufficient samples.")
        selected.extend(
            candidates[torch.randperm(len(candidates), generator=generator)[:per_class]].tolist()
        )
    return selected


def split_probe_anchor(labels, probe_per_class, anchor_per_class, seed):
    chosen = stratified_take(labels, probe_per_class + anchor_per_class, seed)
    labels = torch.as_tensor(labels)
    probe, anchor = [], []
    for label in sorted(labels.unique().tolist()):
        group = [i for i in chosen if labels[i] == label]
        probe.extend(group[:probe_per_class])
        anchor.extend(group[probe_per_class:])
    reserved = set(probe + anchor)
    validation = [i for i in range(len(labels)) if i not in reserved]
    return {"validation": validation, "probe": probe, "anchor": anchor}


def endpoint_indices(labels, seed):
    labels = torch.as_tensor(labels)
    generator = torch.Generator().manual_seed(seed)
    tx, rx = [], []
    for label in sorted(labels.unique().tolist()):
        candidates = torch.where(labels == label)[0]
        candidates = candidates[torch.randperm(len(candidates), generator=generator)].tolist()
        half = len(candidates) // 2
        tx.extend(candidates[:half])
        rx.extend(candidates[half:])
    assert not set(tx) & set(rx)
    return {"tx": tx, "rx": rx}


class BlurView(Dataset):
    """Deterministic blur at original 32x32 resolution, before baseline transforms."""

    def __init__(self, dataset, indices, sigma=0.0):
        self.dataset = dataset
        self.indices = list(indices)
        self.sigma = sigma

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        from PIL import Image

        i = self.indices[position]
        image = Image.fromarray(self.dataset.data[i])
        if self.sigma:
            image = image.filter(ImageFilter.GaussianBlur(radius=self.sigma))
        return self.dataset.transform(image), self.dataset.targets[i]


def build_context(cfg):
    baseline = load_config(cfg["baseline_config"])
    if baseline.data.name != "cifar10" or not baseline.model.freeze_backbone:
        raise ValueError("This experiment requires CIFAR-10 and a frozen ResNet-18 backbone.")
    bundle = build_dataloaders(replace(baseline.data, num_workers=0), baseline.seed)
    source = bundle.codebook.dataset.dataset
    train_ids = bundle.codebook.dataset.indices
    val_ids = bundle.validation.dataset.indices
    train_labels = [source.targets[i] for i in train_ids]
    local_positions = stratified_take(
        train_labels, cfg["local_pool_per_class"], cfg["partition_seed"]
    )
    local_ids = [train_ids[i] for i in local_positions]
    validation_labels = [source.targets[i] for i in val_ids]
    evaluation_splits = split_probe_anchor(
        validation_labels,
        cfg["probe_per_class"],
        cfg["anchor_per_class"],
        cfg["partition_seed"] + 1,
    )
    assert not set(local_ids) & set(val_ids)
    return (
        baseline,
        bundle,
        {
            "local_training_original_indices": local_ids,
            "validation_original_indices": list(val_ids),
            "evaluation_positions": evaluation_splits,
            "local_class_counts": [cfg["local_pool_per_class"]] * bundle.num_classes,
            "original_sizes": {
                "train": len(train_ids),
                "validation": len(val_ids),
                "test": len(bundle.test.dataset),
            },
        },
    )


@torch.inference_mode()
def extract_features(backbone, dataset, batch_size, device, label):
    features, labels = [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for i, (images, targets) in enumerate(loader):
        values = backbone(images.to(device)).detach().cpu()
        if not torch.isfinite(values).all():
            raise RuntimeError("Non-finite cached backbone features.")
        features.append(values)
        labels.append(targets)
        if (i + 1) % 10 == 0 or i + 1 == len(loader):
            print(f"{label}: {i + 1}/{len(loader)} batches", flush=True)
    return {"features": torch.cat(features), "labels": torch.cat(labels)}


def prepare_features(cfg, device_name="auto", include_test=False):
    baseline, bundle, partitions = build_context(cfg)
    device = resolve_device(device_name)
    source = bundle.codebook.dataset.dataset
    directory = Path(cfg["cache_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        "version": 1,
        "checkpoint_sha256": file_hash(cfg["checkpoint"]),
        "partitions": partitions,
        "blur_sigmas": cfg["blur_sigmas"],
        "image_size": baseline.data.image_size,
        "normalization": baseline.data.normalization,
        "corruption": "PIL.ImageFilter.GaussianBlur on original 32x32 training images",
        "torch_version": str(torch.__version__),
        "feature_device": str(device),
        "feature_batch_size": cfg["batch_size"],
    }
    identity_path = directory / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Feature cache configuration changed; use a new cache_dir.")
    write_json(identity_path, identity)
    views = [
        (f"local_blur_{i}", BlurView(source, partitions["local_training_original_indices"], s))
        for i, s in enumerate(cfg["blur_sigmas"])
    ]
    views.append(("validation", bundle.validation.dataset))
    if include_test:
        views = [("test", bundle.test.dataset)]
    missing = [(name, view) for name, view in views if not (directory / f"{name}.pt").exists()]
    if missing:
        seed_everything(baseline.seed, baseline.training.deterministic)
        model = build_model(replace(baseline.model, pretrained=False), bundle.num_classes)
        checkpoint = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        backbone = model.backbone.to(device).eval()
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        for name, view in missing:
            payload = extract_features(backbone, view, cfg["batch_size"], device, name)
            payload["features_sha256"] = _tensor_sha256(payload["features"])
            payload["labels_sha256"] = _tensor_sha256(payload["labels"])
            payload["identity_sha256"] = file_hash(identity_path)
            temporary = directory / f"{name}.pt.partial"
            torch.save(payload, temporary)
            temporary.replace(directory / f"{name}.pt")
            print(f"Saved cache {name}: {len(view)} images", flush=True)
    return identity


def load_features(cfg, name):
    directory = Path(cfg["cache_dir"])
    payload = torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)
    if payload["identity_sha256"] != file_hash(directory / "identity.json"):
        raise ValueError("Feature cache identity mismatch.")
    if payload["features_sha256"] != _tensor_sha256(payload["features"]):
        raise ValueError("Cached feature checksum mismatch.")
    if payload["labels_sha256"] != _tensor_sha256(payload["labels"]):
        raise ValueError("Cached label checksum mismatch.")
    return payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/drift/cifar10_blur.yaml")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    prepare_features(load_drift_config(args.config), args.device)
