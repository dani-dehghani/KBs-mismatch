"""Independent direct-message replay, using no new runner or direct-task code."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch
from verify_noisy_realignment import decode, embed, impaired, same, unit

from semantic_drift.codebook import _tensor_sha256
from semantic_drift.direct_embedding_cli import evaluation_sets, verify_sources
from semantic_drift.drift_data import file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/cifar10-resnet18-pretrained-baseline/direct_noisy_realignment_v1"


def read(path):
    return json.loads(Path(path).read_text())


@torch.inference_mode()
def verify():
    torch.set_num_threads(2)
    result = read(OUT / "summary.json")
    protocol, lock = result["protocol"], result["validation_lock"]
    cfg = protocol["config"]
    old_root = Path(cfg["source_dir"])
    old = read(old_root / "summary.json")
    old_audit = read(old_root / "audit.json")
    assert (
        old_audit["passed"] and file_hash(old_root / "summary.json") == old_audit["summary_sha256"]
    )
    helper_path = ROOT / "scripts/verify_noisy_realignment.py"
    assert file_hash(helper_path) == old_audit["verifier_sha256"]
    assert protocol == read(OUT / "protocol.json") and lock == read(
        OUT / "validation_complete.json"
    )
    assert file_hash(OUT / "protocol.json") == lock["protocol_sha256"]
    assert file_hash(OUT / "validation_metrics.json") == lock["validation_sha256"]
    assert file_hash(old_root / "receiver_states.pt") == lock["source_states_sha256"]
    for path, expected in {
        **protocol["source_files_sha256"],
        **protocol["implementation_sha256"],
    }.items():
        assert file_hash(path) == expected, path
    source_cfg = old["protocol"]["config"]
    assert source_cfg == protocol["channel_and_alignment_config"]
    source = verify_sources(source_cfg["source_dir"], source_cfg["source_config"])
    sets = evaluation_sets(source)
    states = torch.load(old_root / "receiver_states.pt", map_location="cpu", weights_only=True)
    old_rows = {
        (r["seed"], r["condition"], r["round"], r["method"], r["split"]): r for r in old["results"]
    }
    rows = result["results"]
    assert rows == read(OUT / "metrics.json")
    assert rows == read(OUT / "validation_metrics.json") + read(OUT / "test_metrics.json")
    keyed = {
        (r["seed"], r["condition"], r["round"], r["method"], r["split"], r["payload"]): r
        for r in rows
    }
    assert len(keyed) == len(rows) == 3780 and len(states) == 945
    evaluated, checked, task_zeros, embedding_zeros = 0, 0, 0, 0
    clean_disagreements = []
    for split_id, split in enumerate(("validation", "test")):
        x, labels = sets[split]
        n = len(labels)
        assert n == (3500 if split == "validation" else 10000)
        last_key, off_predictions = None, {}
        for state in states:
            seed, cond, r, method = (state[k] for k in ("seed", "condition", "round", "method"))
            group = seed, cond, r
            if group != last_key:
                off_predictions, last_key = {}, group
            z = embed(state["tx_head"], x)
            old_row = old_rows[seed, cond, r, method, split]
            # Historical comparator only; never used to choose a direct message.
            tx_indices = decode(z, state["tx_book"], seed, r, split_id)
            old_sent = unit(state["tx_book"])[tx_indices]
            old_received, old_mask = impaired(old_sent, source_cfg, seed, r, split_id)
            old_pred = decode(old_received, state["rx_book"], seed, r, split_id)
            assert int((old_pred == labels).sum()) == old_row["correct"]
            assert _tensor_sha256(old_pred) == old_row["predictions_sha256"]
            clean_predictions = []
            for payload in ("raw", "unit"):
                sent = z.clone() if payload == "raw" else unit(z)
                received, keep = impaired(sent, source_cfg, seed, r, split_id)
                pred = decode(received, state["rx_book"], seed, r, split_id)
                before = decode(received, state["rx_book_before"], seed, r, split_id)
                clean = decode(sent, state["rx_book"], seed, r, split_id)
                clean_predictions.append(clean)
                assert torch.equal(keep, old_mask)
                if method == "off":
                    off_predictions[payload] = pred
                ref = off_predictions[payload]
                row = keyed[seed, cond, r, method, split, payload]
                correct, ref_ok = pred == labels, ref == labels
                assert row["samples"] == n
                assert row["class_counts"] == torch.bincount(labels, minlength=10).tolist()
                assert row["correct"] == int(correct.sum())
                same(row["accuracy"], int(correct.sum()) / n)
                assert row["clean_task_correct"] == int((clean == labels).sum())
                assert row["pre_alignment_correct"] == int((before == labels).sum())
                same(
                    row["instant_alignment_change_pp"],
                    100 * (int(correct.sum()) - int((before == labels).sum())) / n,
                )
                assert row["gain_vs_off"] == int((correct & ~ref_ok).sum())
                assert row["loss_vs_off"] == int((~correct & ref_ok).sum())
                same(row["change_vs_off_pp"], 100 * (int(correct.sum()) - int(ref_ok.sum())) / n)
                assert row["prototype_reference_correct"] == int((old_pred == labels).sum())
                same(
                    row["change_vs_prototype_pp"],
                    100 * (int(correct.sum()) - int((old_pred == labels).sum())) / n,
                )
                matrix = torch.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
                assert row["confusion_matrix"] == matrix.tolist()
                for name, tensor in (
                    ("sent", sent),
                    ("received", received),
                    ("rx_book", state["rx_book"]),
                    ("rx_book_before", state["rx_book_before"]),
                ):
                    assert row[name + "_sha256"] == _tensor_sha256(tensor)
                assert row["predictions_sha256"] == _tensor_sha256(pred)
                assert row["tx_head_sha256"] == state["tx_head_sha256"]
                for stat in ("min", "mean", "max"):
                    same(row["message_norm_" + stat], float(getattr(sent.norm(dim=1), stat)()))
                same(row["mean_message_energy"], float(sent.double().square().sum(1).mean()))
                if payload == "unit":
                    assert torch.allclose(sent.norm(dim=1), torch.ones(n), atol=1e-6)
                assert row["zero_task_messages"] == int((received == 0).all(1).sum())
                assert row["zero_source_embeddings"] == int((z == 0).all(1).sum())
                assert row["erased_coordinates"] == int((~keep).sum())
                assert row["alignment_events"] == old_row["alignment_events"]
                assert row["alignment_payload_bits"] == old_row["alignment_payload_bits"]
                checked += 1
                evaluated += n
                task_zeros += row["zero_task_messages"]
                embedding_zeros += row["zero_source_embeddings"]
            different = clean_predictions[0] != clean_predictions[1]
            if different.any():
                scores = unit(z) @ unit(state["rx_book"]).T
                margins = scores.topk(2, dim=1).values.diff(dim=1).abs().flatten()
                assert float(margins[different].max()) <= 1e-6
                clean_disagreements.append(
                    {
                        "split": split,
                        "seed": seed,
                        "condition": cond,
                        "round": r,
                        "method": method,
                        "count": int(different.sum()),
                        "max_margin": float(margins[different].max()),
                    }
                )
            if r == 20 and method == "periodic_impaired":
                print(f"Independent {split} replay: {cond}, seed {seed}", flush=True)
    for payload, conditions in result["final_test"].items():
        for cond, methods in conditions.items():
            for method, metrics in methods.items():
                selected = [
                    r
                    for r in rows
                    if r["payload"] == payload
                    and r["split"] == "test"
                    and r["condition"] == cond
                    and r["method"] == method
                ]
                for metric, recorded in metrics.items():
                    values = []
                    for seed in (42, 43, 44):
                        if metric == "mean_update_round_accuracy":
                            v = statistics.mean(
                                r["accuracy"]
                                for r in selected
                                if r["seed"] == seed and r["round"] > 0
                            )
                        else:
                            v = next(
                                r[metric]
                                for r in selected
                                if r["seed"] == seed and r["round"] == 20
                            )
                        same(v, recorded["by_seed"][str(seed)])
                        values.append(v)
                    same(statistics.mean(values), recorded["mean"])
                    same(statistics.stdev(values), recorded["sample_sd"])
    assert all(file_hash(p) == h for p, h in protocol["source_files_sha256"].items())
    audit = {
        "passed": True,
        "rows_independently_replayed": checked,
        "image_evaluations_replayed": evaluated,
        "full_test_points": 1890,
        "test_samples_per_point": 10000,
        "validation_samples_per_point": 3500,
        "alignment_states_and_budgets_identical_to_prior_run": True,
        "historical_prototype_predictions_independently_reproduced": True,
        "direct_predictions_confusions_deltas_and_hashes_verified": True,
        "unit_payload_norms_verified": True,
        "clean_raw_unit_near_tie_disagreements": clean_disagreements,
        "clean_raw_unit_disagreements_bounded_by_1e_6_score_margin": True,
        "source_files_unchanged": True,
        "zero_task_messages_across_rows": task_zeros,
        "zero_source_embeddings_across_rows": embedding_zeros,
        "summary_sha256": file_hash(OUT / "summary.json"),
        "metrics_sha256": file_hash(OUT / "metrics.json"),
        "verifier_sha256": file_hash(Path(__file__)),
        "independent_helper_sha256": file_hash(helper_path),
    }
    write_json(OUT / "audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)
    return result


if __name__ == "__main__":
    verify()
