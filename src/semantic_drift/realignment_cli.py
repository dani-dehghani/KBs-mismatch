"""Paired prototype-channel experiment; replay heads, propagate corrected Rx books."""

from __future__ import annotations

import argparse
import copy
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from semantic_drift.codebook import _tensor_sha256
from semantic_drift.direct_embedding_cli import evaluation_sets, require, save_rows, verify_sources
from semantic_drift.drift_data import file_hash, write_json
from semantic_drift.local_drift import state_hash, update_prototypes
from semantic_drift.realignment import (
    combined_channel,
    cosine_decode,
    replace_prototypes,
    stream_seed,
)

DEFAULT_CONFIG = "configs/drift/noisy_realignment.yaml"
METHODS = ("off", "periodic_clean", "periodic_impaired")


def channel(messages, cfg, seed, round_index, split, clean=False):
    return combined_channel(
        messages,
        noise_std=cfg["noise_std"] if cfg["noise_enabled"] and not clean else 0.0,
        erasure_probability=cfg["erasure_probability"]
        if cfg["erasure_enabled"] and not clean
        else 0.0,
        noise_seed=stream_seed(seed, round_index, split, "noise"),
        mask_seed=stream_seed(seed, round_index, split, "mask"),
    )


@torch.inference_mode()
def build_states(source, cfg, directory):
    """Head learning is book-independent; Rx EMA resumes from its corrected book."""
    states, events, checks = [], [], []
    initial, initial_book = source["initial_head"], source["initial_book"]
    source_cfg = source["config"]
    for trial in source["trials"]:
        seed, condition, saved = trial["seed"], trial["condition"], trial["saved"]
        side = saved["active_side"]
        books = {method: initial_book.clone() for method in cfg["methods"]}
        clean_reconstruction = initial_book.clone()
        for snap in saved["snapshots"]:
            r = snap["round"]
            active = copy.deepcopy(initial)
            active.load_state_dict(snap["head"])
            tx = active if side == "tx" else initial
            tx_book = snap["codebook"] if side == "tx" else initial_book
            if r and side != "none":
                window = snap["local_window_positions"]
                level = source_cfg["blur_sigmas"].index(snap["metadata"]["blur_sigma"])
                cache = source["caches"][f"local_blur_{level}"]
                z = active.encode(cache["features"][window])
                labels = cache["labels"][window]
                clean_reconstruction = update_prototypes(
                    clean_reconstruction, z, labels, source_cfg["prototype_update_weight"]
                )
                require(
                    torch.equal(clean_reconstruction, snap["codebook"]),
                    "Source local prototype replay is not bitwise identical.",
                )
                if side == "rx":
                    books = {
                        method: update_prototypes(
                            book, z, labels, source_cfg["prototype_update_weight"]
                        )
                        for method, book in books.items()
                    }
            expected_off = snap["codebook"] if side == "rx" else initial_book
            if "off" in books:
                require(torch.equal(books["off"], expected_off), "Unaligned book changed.")
            for method in cfg["methods"]:
                before = books[method].clone()
                event = method != "off" and r > 0 and r % cfg["alignment_period"] == 0
                if event:
                    payload, keep = channel(
                        F.normalize(tx_book, dim=1),
                        cfg,
                        seed,
                        r,
                        "alignment",
                        clean=method == "periodic_clean",
                    )
                    books[method], rejected = replace_prototypes(before, payload)
                    events.append(
                        {
                            "seed": seed,
                            "condition": condition,
                            "method": method,
                            "round": r,
                            "prototype_count": len(tx_book),
                            "payload_bits": tx_book.numel() * 32,
                            "erased_coordinates": int((~keep).sum()),
                            "coordinates": keep.numel(),
                            "rejected_zero_prototypes": rejected,
                            "payload_sha256": _tensor_sha256(payload),
                            "rx_before_sha256": _tensor_sha256(before),
                            "rx_after_sha256": _tensor_sha256(books[method]),
                        }
                    )
                states.append(
                    {
                        "seed": seed,
                        "condition": condition,
                        "side": side,
                        "round": r,
                        "method": method,
                        "event": event,
                        "tx_head": copy.deepcopy(tx.state_dict()),
                        "tx_head_sha256": state_hash(tx),
                        "tx_book": tx_book.clone(),
                        "rx_book_before": before,
                        "rx_book": books[method].clone(),
                        "blur_radius": snap["metadata"]["blur_sigma"],
                        "events_so_far": r // cfg["alignment_period"] if method != "off" else 0,
                    }
                )
        checks.append({"seed": seed, "condition": condition, "source_book_replay_exact": True})
        print(f"Built persistent receiver states: {condition}, seed {seed}", flush=True)
    torch.save(states, directory / "receiver_states.pt")
    write_json(directory / "events.json", events)
    return states, events, checks


def prediction_stats(pred, labels, classes=10):
    matrix = torch.bincount(labels * classes + pred, minlength=classes**2).reshape(classes, classes)
    return {
        "correct": int((pred == labels).sum()),
        "accuracy": float((pred == labels).double().mean()),
        "confusion_matrix": matrix.tolist(),
        "predictions_sha256": _tensor_sha256(pred),
    }


@torch.inference_mode()
def score(source, cfg, states, split):
    x, labels = evaluation_sets(source)[split]
    rows, group_cache = [], {}
    off_predictions = {}
    for s in states:
        seed, condition, r = s["seed"], s["condition"], s["round"]
        key = seed, condition, r
        if key not in group_cache:
            # Only the current group is retained. All methods see bitwise identical messages.
            tx = copy.deepcopy(source["initial_head"])
            tx.load_state_dict(s["tx_head"])
            tx_pred = cosine_decode(
                tx.encode(x), s["tx_book"], stream_seed(seed, r, split, "fallback")
            )
            sent = F.normalize(s["tx_book"], dim=1)[tx_pred]
            received, keep = channel(sent, cfg, seed, r, split)
            group_cache = {key: (tx_pred, sent, received, keep)}
        tx_pred, sent, received, keep = group_cache[key]
        fallback = stream_seed(seed, r, split, "fallback")
        pred = cosine_decode(received, s["rx_book"], fallback)
        before = cosine_decode(received, s["rx_book_before"], fallback)
        clean_pred = cosine_decode(sent, s["rx_book"], fallback)
        if s["method"] == "off":
            off_predictions = {key: pred}
            historical = source["source_rows"][seed, condition, r, split]
            require(
                int((clean_pred == labels).sum()) == historical["receiver_correct"],
                "Clean no-alignment replay differs from the previous experiment.",
            )
            require(
                int((tx_pred == labels).sum()) == historical["transmitter_correct"],
                "Transmitter decisions differ from previous experiment.",
            )
        reference = off_predictions[key]
        stats = prediction_stats(pred, labels)
        delta = (pred == labels).int() - (reference == labels).int()
        count_events = s["events_so_far"]
        rows.append(
            {
                **{
                    k: s[k]
                    for k in (
                        "seed",
                        "condition",
                        "side",
                        "round",
                        "method",
                        "event",
                        "blur_radius",
                    )
                },
                "split": split,
                "samples": len(labels),
                "class_counts": torch.bincount(labels).tolist(),
                **stats,
                "transmitter_correct": int((tx_pred == labels).sum()),
                "transmitter_accuracy": float((tx_pred == labels).double().mean()),
                "tx_rx_agreement": float((tx_pred == pred).double().mean()),
                "clean_task_correct": int((clean_pred == labels).sum()),
                "pre_alignment_correct": int((before == labels).sum()),
                "instant_alignment_change_pp": 100
                * float(((pred == labels).int() - (before == labels).int()).double().mean()),
                "gain_vs_off": int((delta == 1).sum()),
                "loss_vs_off": int((delta == -1).sum()),
                "change_vs_off_pp": float(delta.double().mean()) * 100,
                "zero_task_messages": int((received == 0).all(1).sum()),
                "erased_coordinates": int((~keep).sum()),
                "coordinates": keep.numel(),
                "prototype_cosine_distance": float(
                    (1 - F.cosine_similarity(s["tx_book"], s["rx_book"], dim=1)).clamp_min(0).mean()
                ),
                "alignment_events": count_events,
                "alignment_payload_bits": count_events * s["tx_book"].numel() * 32,
                "received_sha256": _tensor_sha256(received),
                "transmitter_predictions_sha256": _tensor_sha256(tx_pred),
                "tx_head_sha256": s["tx_head_sha256"],
                "tx_book_sha256": _tensor_sha256(s["tx_book"]),
                "rx_book_sha256": _tensor_sha256(s["rx_book"]),
            }
        )
    return rows


def aggregate(rows):
    result = {}
    for condition in sorted({r["condition"] for r in rows}):
        result[condition] = {}
        for method in METHODS:
            selected = sorted(
                [r for r in rows if r["condition"] == condition and r["method"] == method],
                key=lambda r: (r["seed"], r["round"]),
            )
            if not selected:
                continue
            seeds = sorted({r["seed"] for r in selected})
            values = {}
            last = max(r["round"] for r in selected)
            for metric in ("accuracy", "change_vs_off_pp", "alignment_payload_bits"):
                values[metric] = [
                    next(r[metric] for r in selected if r["seed"] == seed and r["round"] == last)
                    for seed in seeds
                ]
            # Update-round average excludes the pre-update round zero.
            values["mean_update_round_accuracy"] = [
                statistics.mean(
                    r["accuracy"] for r in selected if r["seed"] == seed and r["round"] > 0
                )
                for seed in seeds
            ]
            result[condition][method] = {
                metric: {
                    "mean": statistics.mean(v),
                    "sample_sd": statistics.stdev(v),
                    "by_seed": dict(zip(seeds, v, strict=True)),
                }
                for metric, v in values.items()
            }
    return result


def run(config_path):
    cfg = yaml.safe_load(Path(config_path).read_text())
    require(
        cfg["methods"][0] == "off" and set(cfg["methods"]) <= set(METHODS),
        "Methods must begin with off.",
    )
    require(
        isinstance(cfg["alignment_period"], int) and cfg["alignment_period"] > 0,
        "Invalid alignment period.",
    )
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    output = Path(cfg["output_dir"])
    require(
        not output.exists(), "Output already exists; choose a new output_dir to preserve results."
    )
    source = verify_sources(cfg["source_dir"], cfg["source_config"])
    output.mkdir(parents=True)
    implementation = [
        Path(__file__),
        Path(__file__).with_name("realignment.py"),
        Path(__file__).with_name("direct_embedding_cli.py"),
        Path(config_path),
    ]
    protocol = {
        "config": cfg,
        "source_files_sha256": source["source_hashes"],
        "implementation_sha256": {str(p): file_hash(p) for p in implementation},
        "source_config": source["config"],
        "torch_version": torch.__version__,
        "message": "Normalized transmitter-selected class prototype, 128 float32 coordinates.",
        "channel": (
            "received = Bernoulli(1-p) * (message + sigma * Normal(0,1)); "
            "noise before erasure; no rescale"
        ),
        "rng": (
            "seed*1000000 + round*100 + split_id*10 + stream_id; "
            "split ids validation=0,test=1,alignment=2; stream ids noise=0,mask=1,fallback=2; "
            "shared across conditions and methods"
        ),
        "alignment": (
            f"All 10 prototypes in fixed known class order, period {cfg['alignment_period']}, "
            "after local update and before evaluation; receiver-only overwrite followed by "
            "unit normalization; zero received prototype retains previous receiver row."
        ),
        "persistence": (
            "Corrected receiver book persists into subsequent rounds and local EMA updates; "
            "saved head learning is replayed exactly because its loss does not depend on codebooks."
        ),
        "payload_accounting": (
            "10*128*32=40960 bits per event, excludes headers, coding, acknowledgments, "
            "retransmissions; no such link layer is simulated."
        ),
        "selection": (
            "All parameters fixed before scoring; validation descriptive, not a selection/tuning "
            "stage; old test set reused."
        ),
        "scope": (
            "Periodic full-codebook exchange baseline, not full-model synchronization, "
            "event-triggered detection, partial exchange, or a budget/noise sweep."
        ),
    }
    write_json(output / "protocol.json", protocol)
    states, events, checks = build_states(source, cfg, output)
    validation = score(source, cfg, states, "validation")
    save_rows(output, "validation_metrics", validation)
    lock = {
        "protocol_sha256": file_hash(output / "protocol.json"),
        "states_sha256": file_hash(output / "receiver_states.pt"),
        "events_sha256": file_hash(output / "events.json"),
        "validation_sha256": file_hash(output / "validation_metrics.json"),
        "parameters_selected_using_test": False,
    }
    write_json(output / "validation_complete.json", lock)
    print(
        "Validation complete; protocol and receiver states locked before test scoring.", flush=True
    )
    test = score(source, cfg, states, "test")
    save_rows(output, "test_metrics", test)
    all_rows = validation + test
    save_rows(output, "metrics", all_rows)
    require(
        all(file_hash(p) == h for p, h in source["source_hashes"].items()),
        "A source artifact changed.",
    )
    result = {
        "protocol": protocol,
        "validation_lock": lock,
        "source_replay_checks": checks,
        "results": all_rows,
        "final_test": aggregate(test),
        "event_count_all_trials_methods": len(events),
        "source_files_unchanged": True,
    }
    write_json(output / "summary.json", result)
    print(json.dumps(result["final_test"], indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
