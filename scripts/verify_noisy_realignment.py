"""Independent replay: no imports from realignment or realignment_cli."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from semantic_drift.codebook import _tensor_sha256
from semantic_drift.direct_embedding_cli import evaluation_sets, verify_sources
from semantic_drift.drift_data import file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/noisy_realignment_v1"


def unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def embed(head, x):
    return F.relu(F.linear(x, head["projection.0.weight"], head["projection.0.bias"]))


def rng(seed, round_index, split, stream):
    value = seed * 1_000_000 + round_index * 100 + split * 10 + stream
    return torch.Generator().manual_seed(value)


def impaired(x, cfg, seed, round_index, split, clean=False):
    sigma = cfg["noise_std"] if cfg["noise_enabled"] and not clean else 0
    probability = cfg["erasure_probability"] if cfg["erasure_enabled"] and not clean else 0
    noise = torch.randn(x.shape, generator=rng(seed, round_index, split, 0), dtype=x.dtype)
    keep = torch.rand(x.shape, generator=rng(seed, round_index, split, 1)) >= probability
    return (x + sigma * noise) * keep, keep


def decode(x, book, seed, r, split):
    pred = (unit(x) @ unit(book).T).argmax(1)
    zeros = (x == 0).all(1)
    fallback = torch.randint(len(book), (len(x),), generator=rng(seed, r, split, 2))
    pred[zeros] = fallback[zeros]
    return pred


def same(a, b):
    assert math.isclose(a, b, rel_tol=0, abs_tol=1e-11), (a, b)


@torch.inference_mode()
def verify():
    torch.set_num_threads(2)
    result = json.loads((OUT / "summary.json").read_text())
    protocol, lock = result["protocol"], result["validation_lock"]
    cfg = protocol["config"]
    assert protocol == json.loads((OUT / "protocol.json").read_text())
    assert lock == json.loads((OUT / "validation_complete.json").read_text())
    for key, name in (
        ("protocol_sha256", "protocol.json"),
        ("states_sha256", "receiver_states.pt"),
        ("events_sha256", "events.json"),
        ("validation_sha256", "validation_metrics.json"),
    ):
        assert file_hash(OUT / name) == lock[key]
    for p, h in protocol["implementation_sha256"].items():
        assert file_hash(p) == h, p
    for p, h in protocol["source_files_sha256"].items():
        assert file_hash(p) == h, p
    source = verify_sources(cfg["source_dir"], cfg["source_config"])
    sets = evaluation_sets(source)
    rows = result["results"]
    assert rows == json.loads((OUT / "metrics.json").read_text())
    assert rows == json.loads((OUT / "validation_metrics.json").read_text()) + json.loads(
        (OUT / "test_metrics.json").read_text()
    )
    keyed = {(r["seed"], r["condition"], r["round"], r["method"], r["split"]): r for r in rows}
    states = torch.load(OUT / "receiver_states.pt", map_location="cpu", weights_only=True)
    state_map = {(s["seed"], s["condition"], s["round"], s["method"]): s for s in states}
    event_rows = json.loads((OUT / "events.json").read_text())
    event_map = {(e["seed"], e["condition"], e["round"], e["method"]): e for e in event_rows}
    assert len(keyed) == len(rows) == 1890
    assert len(state_map) == len(states) == 945
    assert len(event_map) == len(event_rows) == 120
    initial = source["initial_head"].state_dict()
    initial_book = source["initial_book"]
    checked, evaluated, zero_tasks, zero_alignment = 0, 0, 0, 0
    for trial in source["trials"]:
        seed, condition = trial["seed"], trial["condition"]
        side = trial["saved"]["active_side"]
        books = {m: initial_book.clone() for m in cfg["methods"]}
        for snap in trial["saved"]["snapshots"]:
            r = snap["round"]
            head = snap["head"] if side == "tx" else initial
            tx_book = snap["codebook"] if side == "tx" else initial_book
            if r and side == "rx":
                idx = snap["local_window_positions"]
                level = source["config"]["blur_sigmas"].index(snap["metadata"]["blur_sigma"])
                cache = source["caches"][f"local_blur_{level}"]
                z, y = embed(snap["head"], cache["features"][idx]), cache["labels"][idx]
                sums = torch.zeros_like(initial_book, dtype=torch.float64)
                sums.index_add_(0, y, z.double())
                means = unit((sums / torch.bincount(y, minlength=10)[:, None]).float())
                w = source["config"]["prototype_update_weight"]
                books = {m: unit((1 - w) * book + w * means) for m, book in books.items()}
            before = {m: b.clone() for m, b in books.items()}
            for method in cfg["methods"]:
                state_key = seed, condition, r, method
                event = method != "off" and r > 0 and r % cfg["alignment_period"] == 0
                if event:
                    payload, keep = impaired(
                        unit(tx_book), cfg, seed, r, 2, clean=method == "periodic_clean"
                    )
                    valid = (payload != 0).any(1)
                    books[method][valid] = unit(payload[valid])
                    zero_alignment += int((~valid).sum())
                    e = event_map[state_key]
                    assert e["payload_sha256"] == _tensor_sha256(payload)
                    assert e["rx_before_sha256"] == _tensor_sha256(before[method])
                    assert e["rx_after_sha256"] == _tensor_sha256(books[method])
                    assert e["erased_coordinates"] == int((~keep).sum())
                    assert e["payload_bits"] == 40960 and e["prototype_count"] == 10
                    assert e["rejected_zero_prototypes"] == int((~valid).sum())
                s = state_map[state_key]
                assert s["event"] == event
                assert torch.equal(s["tx_book"], tx_book)
                assert torch.equal(s["rx_book_before"], before[method])
                assert torch.equal(s["rx_book"], books[method])
                assert all(torch.equal(v, s["tx_head"][k]) for k, v in head.items())
            for split_id, split in enumerate(("validation", "test")):
                x, labels = sets[split]
                tx_pred = decode(embed(head, x), tx_book, seed, r, split_id)
                sent = unit(tx_book)[tx_pred]
                received, keep = impaired(sent, cfg, seed, r, split_id)
                off = decode(received, books["off"], seed, r, split_id)
                for method in cfg["methods"]:
                    row = keyed[seed, condition, r, method, split]
                    pred = decode(received, books[method], seed, r, split_id)
                    pre_pred = decode(received, before[method], seed, r, split_id)
                    clean_pred = decode(sent, books[method], seed, r, split_id)
                    correct, reference = pred == labels, off == labels
                    assert row["samples"] == len(labels)
                    assert row["class_counts"] == torch.bincount(labels).tolist()
                    assert row["correct"] == int(correct.sum())
                    same(row["accuracy"], int(correct.sum()) / len(labels))
                    assert row["predictions_sha256"] == _tensor_sha256(pred)
                    assert row["received_sha256"] == _tensor_sha256(received)
                    assert row["transmitter_predictions_sha256"] == _tensor_sha256(tx_pred)
                    assert row["transmitter_correct"] == int((tx_pred == labels).sum())
                    same(row["transmitter_accuracy"], int((tx_pred == labels).sum()) / len(labels))
                    same(row["tx_rx_agreement"], int((pred == tx_pred).sum()) / len(labels))
                    assert row["rx_book_sha256"] == _tensor_sha256(books[method])
                    assert row["tx_book_sha256"] == _tensor_sha256(tx_book)
                    assert row["clean_task_correct"] == int((clean_pred == labels).sum())
                    assert row["pre_alignment_correct"] == int((pre_pred == labels).sum())
                    same(
                        row["instant_alignment_change_pp"],
                        100 * (int(correct.sum()) - int((pre_pred == labels).sum())) / len(labels),
                    )
                    assert row["gain_vs_off"] == int((correct & ~reference).sum())
                    assert row["loss_vs_off"] == int((~correct & reference).sum())
                    same(
                        row["change_vs_off_pp"],
                        100 * (int(correct.sum()) - int(reference.sum())) / len(labels),
                    )
                    matrix = torch.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
                    assert row["confusion_matrix"] == matrix.tolist()
                    assert row["zero_task_messages"] == int((received == 0).all(1).sum())
                    assert row["erased_coordinates"] == int((~keep).sum())
                    events = r // cfg["alignment_period"] if method != "off" else 0
                    assert row["alignment_events"] == events
                    assert row["alignment_payload_bits"] == events * 40960
                    distance = (
                        (1 - F.cosine_similarity(tx_book, books[method], dim=1)).clamp_min(0).mean()
                    )
                    same(row["prototype_cosine_distance"], float(distance))
                    if r < cfg["alignment_period"]:
                        assert torch.equal(pred, off)
                    if method == "off":
                        old = source["source_rows"][seed, condition, r, split]
                        assert old["receiver_correct"] == int((clean_pred == labels).sum())
                    if method == "periodic_clean" and row["event"]:
                        assert torch.equal(clean_pred, tx_pred)
                    checked += 1
                    evaluated += len(labels)
                    zero_tasks += row["zero_task_messages"]
        print(f"Independent replay passed: {condition}, seed {seed}", flush=True)
    for condition, methods in result["final_test"].items():
        for method, metrics in methods.items():
            selected = [
                r
                for r in rows
                if r["split"] == "test" and r["condition"] == condition and r["method"] == method
            ]
            for metric, recorded in metrics.items():
                values = []
                for seed in (42, 43, 44):
                    if metric == "mean_update_round_accuracy":
                        v = statistics.mean(
                            r["accuracy"] for r in selected if r["seed"] == seed and r["round"] > 0
                        )
                    else:
                        v = next(
                            r[metric] for r in selected if r["seed"] == seed and r["round"] == 20
                        )
                    same(v, recorded["by_seed"][str(seed)])
                    values.append(v)
                same(statistics.mean(values), recorded["mean"])
                same(statistics.stdev(values), recorded["sample_sd"])
    for p, h in protocol["source_files_sha256"].items():
        assert file_hash(p) == h
    audit = {
        "passed": True,
        "rows_independently_replayed": checked,
        "image_evaluations_replayed": evaluated,
        "full_test_points": 945,
        "test_samples_per_point": 10000,
        "validation_samples_per_point": 3500,
        "source_integrity_verified": True,
        "receiver_state_persistence_verified": True,
        "common_task_channel_draws_verified": True,
        "confusions_and_paired_changes_verified": True,
        "zero_task_messages_across_rows": zero_tasks,
        "zero_alignment_payload_rows": zero_alignment,
        "summary_sha256": file_hash(OUT / "summary.json"),
        "metrics_sha256": file_hash(OUT / "metrics.json"),
        "verifier_sha256": file_hash(Path(__file__)),
    }
    write_json(OUT / "audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)
    return result


if __name__ == "__main__":
    verify()
