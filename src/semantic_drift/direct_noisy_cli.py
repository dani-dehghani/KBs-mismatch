"""Matched direct-message ablation; Tx codebook is retained ONLY for alignment."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
import yaml

from semantic_drift.codebook import _tensor_sha256
from semantic_drift.direct_embedding_cli import evaluation_sets, require, save_rows, verify_sources
from semantic_drift.direct_noisy import direct_task, image_embedding
from semantic_drift.drift_data import file_hash, write_json
from semantic_drift.realignment import cosine_decode, stream_seed
from semantic_drift.realignment_cli import aggregate, prediction_stats

DEFAULT_CONFIG = "configs/drift/direct_noisy_realignment.yaml"


def read(path):
    return json.loads(Path(path).read_text())


def locked_source(cfg):
    root = Path(cfg["source_dir"])
    old = read(root / "summary.json")
    protocol, lock, audit = (
        read(root / "protocol.json"),
        read(root / "validation_complete.json"),
        read(root / "audit.json"),
    )
    require(
        old["protocol"] == protocol and old["validation_lock"] == lock, "Old metadata mismatch."
    )
    require(audit["passed"], "Old noisy realignment audit failed.")
    require(file_hash(root / "summary.json") == audit["summary_sha256"], "Old summary changed.")
    require(file_hash(root / "metrics.json") == audit["metrics_sha256"], "Old metrics changed.")
    for key, name in (
        ("protocol_sha256", "protocol.json"),
        ("states_sha256", "receiver_states.pt"),
        ("events_sha256", "events.json"),
        ("validation_sha256", "validation_metrics.json"),
    ):
        require(file_hash(root / name) == lock[key], f"Old locked file changed: {name}")
    for p, h in {**protocol["source_files_sha256"], **protocol["implementation_sha256"]}.items():
        require(file_hash(p) == h, f"Source changed: {p}")
    source = verify_sources(protocol["config"]["source_dir"], protocol["config"]["source_config"])
    states = torch.load(root / "receiver_states.pt", map_location="cpu", weights_only=True)
    require(len(states) == 945, "Expected 945 locked receiver states.")
    old_rows = {
        (r["seed"], r["condition"], r["round"], r["method"], r["split"]): r for r in old["results"]
    }
    require(len(old_rows) == len(old["results"]) == 1890, "Old metric coverage differs.")
    for s in states:
        row = old_rows[s["seed"], s["condition"], s["round"], s["method"], "test"]
        require(_tensor_sha256(s["rx_book"]) == row["rx_book_sha256"], "Receiver hash mismatch.")
        require(s["tx_head_sha256"] == row["tx_head_sha256"], "Head hash mismatch.")
    clean_root = Path(cfg["clean_direct_dir"])
    clean, clean_audit = read(clean_root / "summary.json"), read(clean_root / "audit.json")
    require(
        clean_audit["passed"]
        and file_hash(clean_root / "summary.json") == clean_audit["summary_sha256"],
        "Clean direct evidence mismatch.",
    )
    clean_rows = {(r["seed"], r["condition"], r["round"], r["split"]): r for r in clean["results"]}
    tracked = dict(source["source_hashes"])
    for p in sorted(root.iterdir()):
        if p.is_file():
            tracked[str(p)] = file_hash(p)
    for p in (clean_root / "summary.json", clean_root / "audit.json"):
        tracked[str(p)] = file_hash(p)
    return source, states, old, old_rows, clean_rows, tracked


@torch.inference_mode()
def score(source, states, old_rows, clean_rows, cfg, split, payloads):
    features, labels = evaluation_sets(source)[split]
    rows, previous_key, embedding = [], None, None
    references = {}
    for state in states:
        seed, cond, r, method = (state[k] for k in ("seed", "condition", "round", "method"))
        key = seed, cond, r
        if key != previous_key:
            head = state["tx_head"]
            embedding = image_embedding(
                features, head["projection.0.weight"], head["projection.0.bias"]
            )
            previous_key, references = key, {}
        old = old_rows[seed, cond, r, method, split]
        for payload in payloads:
            pred, sent, received, keep = direct_task(
                embedding,
                state["rx_book"],
                payload=payload,
                channel_config=cfg,
                seed=seed,
                round_index=r,
                split=split,
            )
            # Decision is complete before scoring labels are consulted.
            fallback = stream_seed(seed, r, split, "fallback")
            clean_pred = cosine_decode(sent, state["rx_book"], fallback)
            before = cosine_decode(received, state["rx_book_before"], fallback)
            if method == "off":
                references[payload] = pred
                require(
                    int((clean_pred == labels).sum())
                    == clean_rows[seed, cond, r, split]["direct_receiver_correct"],
                    "Clean direct replay differs from earlier report.",
                )
            ref = references[payload]
            stats = prediction_stats(pred, labels)
            correct, reference = pred == labels, ref == labels
            norm = sent.norm(dim=1)
            rows.append(
                {
                    **{
                        k: state[k]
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
                    "payload": payload,
                    "split": split,
                    "samples": len(labels),
                    "class_counts": torch.bincount(labels, minlength=10).tolist(),
                    **stats,
                    "clean_task_correct": int((clean_pred == labels).sum()),
                    "pre_alignment_correct": int((before == labels).sum()),
                    "instant_alignment_change_pp": 100
                    * (int(correct.sum()) - int((before == labels).sum()))
                    / len(labels),
                    "gain_vs_off": int((correct & ~reference).sum()),
                    "loss_vs_off": int((~correct & reference).sum()),
                    "change_vs_off_pp": 100
                    * (int(correct.sum()) - int(reference.sum()))
                    / len(labels),
                    "prototype_reference_correct": old["correct"],
                    "change_vs_prototype_pp": 100
                    * (int(correct.sum()) - old["correct"])
                    / len(labels),
                    "message_norm_min": float(norm.min()),
                    "message_norm_mean": float(norm.mean()),
                    "message_norm_max": float(norm.max()),
                    "mean_message_energy": float(sent.double().square().sum(1).mean()),
                    "zero_source_embeddings": int((embedding == 0).all(1).sum()),
                    "zero_task_messages": int((received == 0).all(1).sum()),
                    "erased_coordinates": int((~keep).sum()),
                    "coordinates": keep.numel(),
                    "alignment_events": old["alignment_events"],
                    "alignment_payload_bits": old["alignment_payload_bits"],
                    "sent_sha256": _tensor_sha256(sent),
                    "received_sha256": _tensor_sha256(received),
                    "tx_head_sha256": state["tx_head_sha256"],
                    "rx_book_sha256": _tensor_sha256(state["rx_book"]),
                    "rx_book_before_sha256": _tensor_sha256(state["rx_book_before"]),
                }
            )
    return rows


def summaries(rows, payloads):
    result = {}
    for payload in payloads:
        subset = [r for r in rows if r["payload"] == payload]
        result[payload] = aggregate(subset)
        for cond, methods in result[payload].items():
            for method, stats in methods.items():
                group = sorted(
                    [
                        r
                        for r in subset
                        if r["condition"] == cond and r["method"] == method and r["round"] == 20
                    ],
                    key=lambda r: r["seed"],
                )
                for metric in (
                    "change_vs_prototype_pp",
                    "mean_message_energy",
                    "message_norm_mean",
                ):
                    values = [r[metric] for r in group]
                    stats[metric] = {
                        "mean": statistics.mean(values),
                        "sample_sd": statistics.stdev(values),
                        "by_seed": {r["seed"]: r[metric] for r in group},
                    }
    return result


def run(config_path):
    cfg = yaml.safe_load(Path(config_path).read_text())
    require(cfg["payloads"] == ["raw", "unit"], "Canonical run requires raw and unit payloads.")
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    output = Path(cfg["output_dir"])
    require(not output.exists(), "Refusing to overwrite an existing output directory.")
    source, states, old, old_rows, clean_rows, tracked = locked_source(cfg)
    channel_cfg = old["protocol"]["config"]
    output.mkdir(parents=True)
    implementation = [
        Path(__file__),
        Path(__file__).with_name("direct_noisy.py"),
        Path(__file__).with_name("realignment.py"),
        Path(__file__).with_name("realignment_cli.py"),
        Path(__file__).with_name("direct_embedding_cli.py"),
        Path(config_path),
    ]
    protocol = {
        "config": cfg,
        "source_files_sha256": tracked,
        "implementation_sha256": {str(p): file_hash(p) for p in implementation},
        "channel_and_alignment_config": channel_cfg,
        "torch_version": torch.__version__,
        "scope": (
            "Option 1: transmitter codebook removed ONLY from the task-message path; "
            "retained for exactly the previous periodic alignment payloads."
        ),
        "payloads": {
            "raw": "Raw 128-D ReLU projection of each image, without Tx class/prototype selection.",
            "unit": (
                "Same image embedding normalized to unit length BEFORE channel; "
                "equal-energy control against the old unit prototype messages."
            ),
        },
        "channel": old["protocol"]["channel"],
        "rng": old["protocol"]["rng"],
        "alignment": old["protocol"]["alignment"],
        "persistence": old["protocol"]["persistence"],
        "selection": (
            "Same frozen protocol and trajectories. No new training, tuning, anchor fitting, "
            "event detection or test-driven selection."
        ),
        "comparison_limit": (
            "Raw message energy is not matched to the previous prototype design; receiver "
            "normalization after noise does not remove this SNR difference. The unit-payload "
            "control fixes transmitted norm to one."
        ),
    }
    write_json(output / "protocol.json", protocol)
    validation = score(
        source, states, old_rows, clean_rows, channel_cfg, "validation", cfg["payloads"]
    )
    save_rows(output, "validation_metrics", validation)
    lock = {
        "protocol_sha256": file_hash(output / "protocol.json"),
        "validation_sha256": file_hash(output / "validation_metrics.json"),
        "source_states_sha256": file_hash(Path(cfg["source_dir"]) / "receiver_states.pt"),
        "test_used_for_selection": False,
    }
    write_json(output / "validation_complete.json", lock)
    print("Validation complete; protocol locked before new test scoring.", flush=True)
    test = score(source, states, old_rows, clean_rows, channel_cfg, "test", cfg["payloads"])
    save_rows(output, "test_metrics", test)
    rows = validation + test
    save_rows(output, "metrics", rows)
    require(all(file_hash(p) == h for p, h in tracked.items()), "Source artifact changed.")
    result = {
        "protocol": protocol,
        "validation_lock": lock,
        "results": rows,
        "final_test": summaries(test, cfg["payloads"]),
        "source_files_unchanged": True,
    }
    write_json(output / "summary.json", result)
    for payload, conditions in result["final_test"].items():
        print(
            payload,
            json.dumps(
                {
                    c: {m: round(100 * v["accuracy"]["mean"], 4) for m, v in methods.items()}
                    for c, methods in conditions.items()
                }
            ),
            flush=True,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    run(parser.parse_args().config)


if __name__ == "__main__":
    main()
